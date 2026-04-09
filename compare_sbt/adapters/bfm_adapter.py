"""基于 UnifiedMujocoPlant 的 BFM 适配器。

这个文件刻意写成“高密度对照注释版”。

对每个主要代码段，注释都会说明两件事：
1. 这段代码在 `compare_SBT` 里现在在做什么
2. 它对应原版 `bfm-deploy` 的哪一部分逻辑

当前范围：
- 支持 tracking 与 goal 任务路径
- policy 输出 canonical 顺序下的 `q_des`
- adapter 在内部施加固定 PD：
    tau = kp * (q_des - q) + kd * (0 - dq)

与原版代码的总体对应关系：
- 配置和模型加载：
  - `bfm/bfm-deploy/rl_policy/bfm_zero.py::__init__`
- 正则配置映射到 joint 向量：
  - `bfm/bfm-deploy/utils/strings.py::resolve_matching_names_values`
- 四元数数学工具：
  - `bfm/bfm-deploy/utils/math.py`
- 观测构造：
  - `bfm/bfm-deploy/rl_policy/observations/base.py`
  - `bfm/bfm-deploy/rl_policy/observations/bfm_zero.py`
  - `bfm/bfm-deploy/rl_policy/bfm_zero.py::setup_observations`
  - `bfm/bfm-deploy/rl_policy/bfm_zero.py::prepare_obs_for_rl`
- ONNX 推理 / action scaling / q_target 生成：
  - `bfm/bfm-deploy/rl_policy/bfm_zero.py::setup_policy`
  - `bfm/bfm-deploy/rl_policy/bfm_zero.py::_rl_step_scheduled`
- 初始化插值：
  - `bfm/bfm-deploy/rl_policy/bfm_zero.py::get_init_target`
- PD 力矩执行：
  - 语义上对应下面两部分合起来的效果：
    - `bfm/bfm-deploy/rl_policy/utils/command_sender.py`
    - `bfm/bfm-deploy/sim_env/utils/simulation_bridge.py::compute_torques`
"""

# future-annotations 让类型标注在运行时更轻量。
from __future__ import annotations

# dataclass 用来定义每一步调试/返回结果结构。
# 原版 BFM 没有这个 dataclass；这是 compare_SBT 为了验证和调试新增的。
from dataclasses import dataclass

# 正则模块用来复刻原版“regex 配置项 -> joint 向量”的展开逻辑。
# 对应原版：
# `bfm/bfm-deploy/utils/strings.py::resolve_matching_names_values`
import re

# Path 用来处理 ONNX / YAML / latent 文件路径。
# 对应原版 `bfm_zero.py` 里通过 `Path(model_path).parent / ...` 解析路径的方式。
from pathlib import Path

# `Any` 用来描述 YAML 的异构字典结构。
from typing import Any

# `joblib` 用来读取 tracking / goal latent 的 `.pkl` 文件。
# 对应原版：
# `bfm/bfm-deploy/rl_policy/bfm_zero.py::__init__`
import joblib

# NumPy 是这里最核心的数组和数学计算后端。
# 原版 BFM deploy 也是以 NumPy 为主。
import numpy as np

# ONNX Runtime 用来执行导出的 BFM policy。
# 对应原版 `setup_policy()`。
import onnxruntime

# PyYAML 用来读取 robot / policy / task 配置文件。
# 对应原版 `bfm_zero.py` 最下面 `__main__` 里的 YAML 加载逻辑。
import yaml

# 冻结的 canonical joint 顺序和三方绝对路径来自 compare_SBT baseline。
from ..baseline import CANONICAL_29_JOINT_NAMES, FrameworkPaths

# 统一 MuJoCo plant 是 compare_SBT 的底层运行后端。
# 它取代了原版 BFM 的 `sim_env/base_sim.py + simulation_bridge.py`。
from ..mujoco_plant import UnifiedMujocoPlant


def _load_yaml(path: str) -> dict[str, Any]:
    """读取 YAML，并强制要求返回值是字典。

    在 compare_SBT 里的作用：
    - 集中处理 policy / robot / task 三类 YAML 配置文件的读取

    对应原版：
    - `bfm/bfm-deploy/rl_policy/bfm_zero.py` 最下面 `__main__`
      里对 `yaml.load(..., Loader=yaml.FullLoader)` 的调用
    """
    # 用文本模式打开 YAML 文件。
    with open(path, "r", encoding="utf-8") as f:
        # 按照原版相同方式解析 YAML。
        data = yaml.load(f, Loader=yaml.FullLoader)

    # 强制保证配置结构是 dict，便于后续字段访问。
    if not isinstance(data, dict):
        raise TypeError(f"Expected dict YAML at {path}, got {type(data)}")

    # 返回解析后的配置字典。
    return data


def _ensure_exists(path: str) -> None:
    """在使用文件之前先确认它确实存在。

    在 compare_SBT 里的作用：
    - 尽早把路径错误暴露出来，而不是等到真正加载时才失败

    对应原版：
    - 原版通常默认这些文件存在，出错会更晚一点才报
    """
    # 若路径不存在，直接抛异常。
    if not Path(path).exists():
        raise FileNotFoundError(path)


def _resolve_regex_to_vector(
    pattern_to_value: dict[str, float],
    target_names: list[str] | tuple[str, ...],
    *,
    default: float = 0.0,
    strict_targets: bool = False,
    strict_patterns: bool = False,
) -> np.ndarray:
    """把“regex -> value”字典解析成与 target_names 对齐的向量。

    在 compare_SBT 里的作用：
    - 复刻原版 BFM “正则配置字典 -> joint 对齐向量”的行为
    - 不直接依赖原版 helper，以保持 compare_SBT 代码自洽

    对应原版：
    - `bfm/bfm-deploy/utils/strings.py::resolve_matching_names_values`
    """
    # 先用 Python list 收集中间结果，最后再转 NumPy。
    out: list[float] = []

    # 记录哪些 regex key 至少命中过一次。
    matched_patterns: set[str] = set()

    # 按目标 joint 顺序遍历。
    for name in target_names:
        # 命中的 regex key。
        hit_key = None

        # 若没有命中任何 regex，就用默认值。
        hit_val = default

        # 遍历所有正则规则。
        for key, value in pattern_to_value.items():
            # 和原版一样，使用 fullmatch。
            if re.fullmatch(key, name):
                # 原版也要求一个目标字符串不能同时命中多个 regex。
                if hit_key is not None:
                    raise ValueError(
                        f"Multiple regex matches for target '{name}': '{hit_key}' and '{key}'"
                    )

                # 记录命中的 key。
                hit_key = key

                # 记录命中的值。
                hit_val = float(value)

        # 如果要求每个 target 都必须有匹配项，那么这里严格报错。
        if hit_key is None and strict_targets:
            raise ValueError(f"No regex match for target '{name}'")

        # 如果有命中，就标记这个 pattern 已被使用。
        if hit_key is not None:
            matched_patterns.add(hit_key)

        # 把当前 joint 对应的值写入输出向量。
        out.append(hit_val)

    # 如果要求每个 regex pattern 至少被命中一次，就检查未使用项。
    if strict_patterns:
        unmatched = [k for k in pattern_to_value.keys() if k not in matched_patterns]
        if unmatched:
            raise ValueError(f"Unmatched regex keys: {unmatched}")

    # 返回与 target_names 完全对齐的 NumPy 向量。
    return np.asarray(out, dtype=np.float64)


def _normalize(quat: np.ndarray) -> np.ndarray:
    """对四元数做归一化。

    在 compare_SBT 里的作用：
    - 作为 `_yaw_quat()` 的工具函数

    对应原版：
    - 概念上对应 `bfm/bfm-deploy/utils/math.py::normalize`
    """
    # 计算范数，保留 batch 维。
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)

    # 避免分母过小导致数值问题。
    norm = np.clip(norm, 1e-12, None)

    # 返回归一化结果。
    return quat / norm


def _yaw_quat(quat_wxyz: np.ndarray) -> np.ndarray:
    """从 (w, x, y, z) 四元数中提取纯 yaw 四元数。

    在 compare_SBT 里的作用：
    - 复刻 BFM low_state 里对 root 姿态的“去 heading yaw”处理

    对应原版：
    - `bfm/bfm-deploy/utils/math.py::yaw_quat`
    """
    # 拉平到 [N, 4] 形式，兼容单个和 batch 四元数。
    quat = quat_wxyz.reshape(-1, 4).copy()

    # 取出四元数分量。
    qw = quat[:, 0]
    qx = quat[:, 1]
    qy = quat[:, 2]
    qz = quat[:, 3]

    # 从四元数中恢复 yaw 角。
    yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))

    # 新建输出缓冲区。
    out = np.zeros_like(quat)

    # 填充纯 yaw 四元数的实部。
    out[:, 0] = np.cos(yaw / 2.0)

    # 填充 z 轴虚部。
    out[:, 3] = np.sin(yaw / 2.0)

    # 归一化并恢复原始形状。
    return _normalize(out).reshape(quat_wxyz.shape)


def _quat_conjugate(q_wxyz: np.ndarray) -> np.ndarray:
    """计算 (w, x, y, z) 四元数的共轭。

    在 compare_SBT 里的作用：
    - 用于把 root 世界姿态转换到 heading 对齐的 body frame

    对应原版：
    - `bfm/bfm-deploy/utils/math.py::quat_conjugate`
    """
    # 拉平到 [N, 4]。
    q = q_wxyz.reshape(-1, 4)

    # 共轭：实部不变，虚部取负。
    out = np.concatenate([q[:, 0:1], -q[:, 1:]], axis=-1)

    # 恢复原始输入形状。
    return out.reshape(q_wxyz.shape)


def _quat_mul(q1_wxyz: np.ndarray, q2_wxyz: np.ndarray) -> np.ndarray:
    """计算两个 (w, x, y, z) 四元数的乘积。

    在 compare_SBT 里的作用：
    - 复刻原版 heading-frame 姿态计算过程中的四元数乘法

    对应原版：
    - `bfm/bfm-deploy/utils/math.py::quat_mul`
    """
    # 和原版 helper 一样，先检查形状完全一致。
    if q1_wxyz.shape != q2_wxyz.shape:
        raise ValueError(f"Quaternion shape mismatch: {q1_wxyz.shape} vs {q2_wxyz.shape}")

    # 拉平输入。
    q1 = q1_wxyz.reshape(-1, 4)
    q2 = q2_wxyz.reshape(-1, 4)

    # 解包第一个四元数。
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]

    # 解包第二个四元数。
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]

    # 下面这套乘法公式与原版实现保持一致。
    ww = (z1 + x1) * (x2 + y2)
    yy = (w1 - y1) * (w2 + z2)
    zz = (w1 + y1) * (w2 - z2)
    xx = ww + yy + zz
    qq = 0.5 * (xx + (z1 - x1) * (x2 - y2))
    w = qq - ww + (z1 - y1) * (y2 - z2)
    x = qq - xx + (x1 + w1) * (x2 + w2)
    y = qq - yy + (w1 - x1) * (y2 + z2)
    z = qq - zz + (z1 + y1) * (w2 - x2)

    # 重新打包并恢复输入形状。
    return np.stack([w, x, y, z], axis=-1).reshape(q1_wxyz.shape)


def _quat_rotate_inverse_numpy(q_wxyz: np.ndarray, v_xyz: np.ndarray) -> np.ndarray:
    """用逆四元数旋转向量。

    在 compare_SBT 里的作用：
    - 计算 `projected_gravity`

    对应原版：
    - `bfm/bfm-deploy/utils/math.py::quat_rotate_inverse_numpy`
    """
    # 拉平成 batch 形式。
    q = q_wxyz.reshape(-1, 4)
    v = v_xyz.reshape(-1, 3)

    # 取四元数实部。
    q_w = q[:, 0]

    # 取四元数虚部。
    q_vec = q[:, 1:]

    # 下面分解与原版 helper 一致。
    a = v * (2.0 * q_w**2 - 1.0)[:, None]
    b = np.cross(q_vec, v) * q_w[:, None] * 2.0
    c = q_vec * np.sum(q_vec * v, axis=1, keepdims=True) * 2.0

    # 恢复向量原始形状。
    return (a - b + c).reshape(v_xyz.shape)


@dataclass
class BFMTrackingStepResult:
    """单步运行结果与调试信息。

    在 compare_SBT 里的作用：
    - 给 smoke test / benchmark / 调试日志提供结构化的中间量

    对应原版：
    - 原版没有直接对应物，这属于 compare_SBT 新增的辅助结构
    """

    # 当前 policy 观测向量的维度。
    obs_dim: int

    # 真正喂给 ONNX 的输入维度，也就是 `obs + z` 的维度。
    policy_input_dim: int

    # `clip + action_rescale` 之后的 action。
    action_scaled: np.ndarray  # (num_actions,)

    # 最终得到的 canonical 顺序 `q_des`。
    q_des: np.ndarray  # (29,)

    # 最终的 PD + clip 后的 torque。
    tau: np.ndarray  # (29,)

    # 这一帧有多少关节触发了 q-limit clip。
    num_q_clipped: int

    # 这一帧有多少关节触发了 torque-limit clip。
    num_tau_clipped: int

    # adapter 的全局步数计数。
    step_index: int

    # 当前使用的 tracking latent 时间游标。
    tracking_t: int


@dataclass
class BFMGoalStepResult:
    """单步 goal reaching 运行结果与调试信息。"""

    obs_dim: int
    policy_input_dim: int
    action_scaled: np.ndarray  # (num_actions,)
    q_des: np.ndarray  # (29,)
    tau: np.ndarray  # (29,)
    num_q_clipped: int
    num_tau_clipped: int
    step_index: int
    goal_index: int
    goal_name: str
    goal_latent_norm: float


class BFMTrackingAdapter:
    """驱动 UnifiedMujocoPlant 的 BFM tracking 适配器。

    在 compare_SBT 里的高层作用：
    - 它把原版 BFM 的“策略进程”以及“仿真进程里做 PD 的那一步”
      合并成一个直接作用于 `UnifiedMujocoPlant` 的 adapter

    原版被折叠进来的几块：
    - 策略侧：
      - `bfm/bfm-deploy/rl_policy/bfm_zero.py`
      - `bfm/bfm-deploy/rl_policy/observations/*.py`
      - `bfm/bfm-deploy/rl_policy/utils/state_processor.py`
      - `bfm/bfm-deploy/rl_policy/utils/command_sender.py`
    - 仿真侧的 PD 力矩执行：
      - `bfm/bfm-deploy/sim_env/utils/simulation_bridge.py::compute_torques`
    """

    def __init__(
        self,
        plant: UnifiedMujocoPlant,
        *,
        policy_yaml: str | None = None,
        robot_yaml: str | None = None,
        task_yaml: str | None = None,
        ctx_file: str | None = None,
        model_onnx: str | None = None,
        control_rate_hz: float = 50.0,
        init_interp_steps: int = 500,
        tracking_window_size_override: int | None = None,
        tracking_gamma_override: float | None = None,
    ) -> None:
        # 读取 compare_SBT baseline 里冻结的绝对路径集合。
        # 对应原版：shell 脚本或 CLI 参数决定这些路径。
        self.paths = FrameworkPaths()

        # 保存统一 benchmark plant。
        # 它取代了原版 BFM 的 `sim_env/base_sim.py`。
        self.plant = plant

        # 解析 policy YAML 路径，默认使用 baseline 里冻结的绝对路径。
        self.policy_yaml = policy_yaml or self.paths.bfm_policy_yaml

        # 解析 robot YAML 路径。
        self.robot_yaml = robot_yaml or self.paths.bfm_robot_yaml

        # 解析 task YAML 路径。
        self.task_yaml = task_yaml or self.paths.bfm_tracking_yaml
        self.ctx_file = ctx_file
        self.tracking_window_size_override = tracking_window_size_override
        self.tracking_gamma_override = tracking_gamma_override

        # 解析 ONNX 模型路径。
        self.model_onnx = model_onnx or self.paths.bfm_onnx_model

        # 在真正加载前先检查所有必需文件是否存在。
        # 原版通常在真正打开文件时才失败。
        for p in [self.policy_yaml, self.robot_yaml, self.task_yaml, self.model_onnx]:
            _ensure_exists(p)

        # 加载 policy 配置。
        # 对应原版 `bfm_zero.py` 最后 `__main__` 里的 config 加载。
        self.policy_config = _load_yaml(self.policy_yaml)

        # 加载 robot 配置。
        self.robot_config = _load_yaml(self.robot_yaml)

        # 加载 task 配置。
        self.task_config = _load_yaml(self.task_yaml)

        # 当前 compare_SBT 先支持 tracking / goal 两条任务路径。
        # reward 之后再补。
        self.task_type = str(self.task_config.get("type"))
        if self.task_type not in {"tracking", "goal"}:
            raise ValueError(f"Only tracking/goal tasks are supported for now, got '{self.task_type}'")

        # 读出 BFM policy config 里的 joint 顺序。
        # 对应原版：
        # `self.isaac_joint_names = policy_config["isaac_joint_names"]`
        self.isaac_joint_names = list(self.policy_config["isaac_joint_names"])

        # 强制验证：BFM 的 joint 顺序必须和 compare_SBT 的 canonical_29 完全一致。
        # 这是“BFM = identity mapping”这个结论的代码化体现。
        if tuple(self.isaac_joint_names) != tuple(CANONICAL_29_JOINT_NAMES):
            raise ValueError(
                "BFM isaac_joint_names is expected to match canonical_29 exactly."
            )

        # 同时检查 plant 本身的 canonical 顺序也一致。
        if tuple(self.plant.canonical_joint_names) != tuple(CANONICAL_29_JOINT_NAMES):
            raise ValueError("Plant canonical joints do not match frozen canonical_29.")

        # BFM 观测/动作逻辑里的 DoF 数。
        # 对应原版：
        # `self.num_dofs = len(self.isaac_joint_names)`
        self.num_dofs = len(self.isaac_joint_names)

        # 读出 policy 实际输出的关节子集。
        # 对应原版：
        # `self.policy_joint_names = policy_config["policy_joint_names"]`
        self.policy_joint_names = list(self.policy_config["policy_joint_names"])

        # 记录 policy 输出维度。
        # 对应原版：
        # `self.num_actions = len(self.policy_joint_names)`
        self.num_actions = len(self.policy_joint_names)

        # 建立 “policy 输出位置 -> canonical joint index” 映射。
        # 对应原版：
        # `self.controlled_joint_indices = [...]`
        self.controlled_joint_indices = [
            self.isaac_joint_names.index(name) for name in self.policy_joint_names
        ]

        # 读取全局 `action_rescale`。
        # 对应原版：
        # `self.action_rescale = policy_config["action_rescale"]`
        self.action_rescale = float(self.policy_config["action_rescale"])

        # 读取 `action_scale` 配置。
        # 对应原版：
        # `action_scale_cfg = policy_config["action_scale"]`
        action_scale_cfg = self.policy_config["action_scale"]

        # 若 `action_scale` 是标量，就扩成全向量。
        # 对应原版 scalar 分支。
        if isinstance(action_scale_cfg, (int, float)):
            self.action_scale = np.ones(self.num_dofs, dtype=np.float64) * float(action_scale_cfg)

        # 若 `action_scale` 是 regex dict，就按 joint 名字展开。
        # 对应原版 dict 分支里调用 `resolve_matching_names_values(...)`
        elif isinstance(action_scale_cfg, dict):
            self.action_scale = _resolve_regex_to_vector(
                action_scale_cfg, self.isaac_joint_names, default=1.0, strict_targets=False
            )

        # 其它类型不支持。
        else:
            raise TypeError(f"Unsupported action_scale type: {type(action_scale_cfg)}")

        # 生成 canonical 顺序下的默认关节角向量。
        # 对应原版：
        # - `default_joint_pos_dict = policy_config["default_joint_pos"]`
        # - `self.default_dof_angles[...] = ...`
        self.default_dof_angles = _resolve_regex_to_vector(
            self.policy_config["default_joint_pos"],
            self.isaac_joint_names,
            default=0.0,
            strict_targets=False,
        )

        # 生成 canonical 顺序下的固定 KP。
        # 对应原版：
        # `CommandSender.__init__` 里解析 `joint_kp`
        self.kp = _resolve_regex_to_vector(
            self.policy_config["joint_kp"],
            self.isaac_joint_names,
            strict_targets=False,
        )

        # 生成 canonical 顺序下的固定 KD。
        # 对应原版：
        # `CommandSender.__init__` 里解析 `joint_kd`
        self.kd = _resolve_regex_to_vector(
            self.policy_config["joint_kd"],
            self.isaac_joint_names,
            strict_targets=False,
        )

        # 生成关节下界。
        # 对应原版：
        # `bfm_zero.py::__init__` 里从 robot config 提取下限
        self.q_lower = _resolve_regex_to_vector(
            self.robot_config["joint_pos_lower_limit"],
            self.isaac_joint_names,
            strict_targets=True,
            strict_patterns=True,
        )

        # 生成关节上界。
        # 对应原版：
        # `bfm_zero.py::__init__` 里从 robot config 提取上限
        self.q_upper = _resolve_regex_to_vector(
            self.robot_config["joint_pos_upper_limit"],
            self.isaac_joint_names,
            strict_targets=True,
            strict_patterns=True,
        )

        # 生成力度/力矩上限。
        # 对应原版：
        # - robot config `joint_effort_limit`
        # - `simulation_bridge.py::compute_torques` 里的 torque clip
        self.tau_limit = _resolve_regex_to_vector(
            self.robot_config["joint_effort_limit"],
            self.isaac_joint_names,
            strict_targets=True,
            strict_patterns=True,
        )

        # 取出 policy 观测组配置。
        # 对应原版：
        # `self.obs_cfg = policy_config["observation"]`
        # 这里只保留 ONNX policy 真正用到的 `policy` group。
        self.obs_cfg = self.policy_config["observation"]["policy"]

        # 声明当前 adapter 已经复刻的 observation term。
        # 对应原版：
        # `rl_policy/observations` 里注册的 observation class
        self._supported_obs = {
            "base_ang_vel",
            "base_ang_vel_history",
            "projected_gravity",
            "projected_gravity_history",
            "dof_pos_minus_default",
            "dof_pos_minus_default_history",
            "dof_vel",
            "dof_vel_history",
            "prev_actions",
            "prev_actions_history",
        }

        # 如果 YAML 里出现当前 adapter 还没实现的 observation，就直接报错。
        for obs_name in self.obs_cfg.keys():
            if obs_name not in self._supported_obs:
                raise ValueError(f"Unsupported BFM observation term in adapter: '{obs_name}'")

        # 为带历史的 observation 分配缓存。
        # 对应原版：
        # `rl_policy/observations/bfm_zero.py` 中各个 observation 对象的内部状态
        self._init_obs_buffers()

        # 为 task-specific 上下文初始化占位，真正内容在 `_setup_task_context()` 里填充。
        self.ctx = np.zeros((0, 0), dtype=np.float32)
        self.gamma = 0.0
        self.window_size = 0
        self.t = 0
        self.t_end = 0
        self.t_stop = 0
        self.goal_names: list[str] = []
        self.goal_latents: list[np.ndarray] = []
        self.goal_index = 0
        self.goal_name_to_index: dict[str, int] = {}

        # 创建 CPU ONNX session。
        # 对应原版：
        # `setup_policy()` 里的 `onnxruntime.InferenceSession(model_path)`
        self.ort_session = onnxruntime.InferenceSession(
            self.model_onnx, providers=["CPUExecutionProvider"]
        )

        # 缓存输入张量名。
        # 对应原版：
        # `self.onnx_input_name = ...`
        self.input_name = self.ort_session.get_inputs()[0].name

        # 缓存输出张量名。
        # 对应原版：
        # `self.onnx_output_name = ...`
        self.output_name = self.ort_session.get_outputs()[0].name

        self.model_input_dim = int(self.ort_session.get_inputs()[0].shape[-1])
        self.model_output_dim = int(self.ort_session.get_outputs()[0].shape[-1])
        if self.model_output_dim != self.num_actions:
            raise ValueError(
                f"BFM model output dim mismatch: expected {self.num_actions}, got {self.model_output_dim}"
            )

        # 冻结 control rate，默认 50 Hz。
        # 对应原版：
        # `BFMZeroPolicy(..., rl_rate=50)`
        self.control_rate_hz = float(control_rate_hz)

        # 计算 control period。
        # 对应原版：
        # `self.rl_dt = 1.0 / rl_rate`
        self.control_dt = 1.0 / self.control_rate_hz

        # 计算一个 control step 对应多少个 plant physics substep。
        # 这是 compare_SBT 新增的，因为这里没有原版那种两进程调度。
        substeps_float = self.control_dt / float(self.plant.model.opt.timestep)

        # 把 substep 数量四舍五入成整数。
        self.control_substeps = int(round(substeps_float))

        # 要求 control_dt / sim_dt 必须接近整数，否则时序会不整齐。
        if not np.isclose(self.control_substeps, substeps_float, atol=1e-9):
            raise ValueError(
                "control_dt / model_timestep must be close to integer. "
                f"Got {substeps_float} for dt={self.control_dt} and model_dt={self.plant.model.opt.timestep}."
            )

        # 全局 step 计数器。
        self.step_idx = 0

        # `prev_actions` / `prev_actions_history` 使用的最近动作缓冲。
        # 对应原版：
        # `self.last_action = np.zeros(...)`
        self.last_action = np.zeros(self.num_actions, dtype=np.float64)

        # 初始化插值总步数。
        # 对应原版：
        # - `self.init_count`
        # - `get_init_target()` 默认 500 步插值
        self.init_interp_steps = int(init_interp_steps)

        # 当前初始化插值计数。
        self.init_count = 0

        # 找到 root free joint 在 qpos/qvel 里的地址。
        # 对应原版：
        # root 状态在 `state_processor.py` 和 `simulation_bridge.py` 中的处理
        self._root_qpos_adr, self._root_qvel_adr = self._find_root_addresses()

        # 最后再做 task-specific latent/context 初始化。
        self._setup_task_context()

    def _find_root_addresses(self) -> tuple[int, int]:
        """找到 MuJoCo 模型里 root free joint 的 qpos/qvel 地址。

        在 compare_SBT 里的作用：
        - 直接从 unified plant 里重建 root state

        对应原版：
        - `simulation_bridge.py::init_joint_indices`
        """
        # 收集模型中的 joint 名字。
        joint_names = [self.plant.model.joint(i).name for i in range(self.plant.model.njnt)]

        # 依次尝试常见 root joint 名字。
        for candidate in ("floating_base_joint", "pelvis_root"):
            if candidate in joint_names:
                # 找到 root joint id。
                j_id = joint_names.index(candidate)

                # 返回该 joint 在 qpos 和 qvel 中的地址。
                return int(self.plant.model.jnt_qposadr[j_id]), int(self.plant.model.jnt_dofadr[j_id])

        # 如果没有已知 root 名字，就直接报错。
        raise ValueError("Cannot find root joint name (floating_base_joint or pelvis_root)")

    def _init_obs_buffers(self) -> None:
        """为 observation history 分配缓存。

        在 compare_SBT 里的作用：
        - 取代原版 observation class 的对象内部状态

        对应原版：
        - `rl_policy/observations/bfm_zero.py` 里各个 observation 的构造函数
        """
        # 用一个字典统一管理所有 observation 的内部缓存。
        self.obs_buffers: dict[str, np.ndarray] = {}

        # 根据 YAML 配置逐项分配。
        for obs_name, obs_conf in self.obs_cfg.items():
            # root angular velocity 的历史。
            if obs_name == "base_ang_vel_history":
                self.obs_buffers[obs_name] = np.zeros((int(obs_conf["steps"]), 3), dtype=np.float64)

            # projected gravity 的历史。
            elif obs_name == "projected_gravity_history":
                self.obs_buffers[obs_name] = np.zeros((int(obs_conf["steps"]), 3), dtype=np.float64)

            # q - q_default 的历史。
            elif obs_name == "dof_pos_minus_default_history":
                self.obs_buffers[obs_name] = np.zeros(
                    (int(obs_conf["steps"]), self.num_dofs), dtype=np.float64
                )

            # joint velocity 的历史。
            elif obs_name == "dof_vel_history":
                self.obs_buffers[obs_name] = np.zeros(
                    (int(obs_conf["steps"]), self.num_dofs), dtype=np.float64
                )

            # previous action 的历史。
            elif obs_name == "prev_actions_history":
                self.obs_buffers[obs_name] = np.zeros(
                    (int(obs_conf["steps"]), self.num_actions), dtype=np.float64
                )

            # 单帧 previous action。
            elif obs_name == "prev_actions":
                self.obs_buffers[obs_name] = np.zeros(self.num_actions, dtype=np.float64)

    def _resolve_task_ctx_path(self, ctx_path: str) -> str:
        """把 task 配置里的上下文路径解析到 bfm model 目录。"""
        path = Path(ctx_path)
        if path.is_absolute():
            resolved = path
        else:
            resolved = Path(self.model_onnx).parent / path
        _ensure_exists(str(resolved))
        return str(resolved)

    def _setup_task_context(self) -> None:
        """按 task_type 初始化 latent/context 状态。"""
        if self.task_type == "tracking":
            self._setup_tracking_task()
            return
        if self.task_type == "goal":
            self._setup_goal_task()
            return
        raise ValueError(f"Unsupported BFM task type: {self.task_type}")

    def _setup_tracking_task(self) -> None:
        """初始化 tracking 路径所需的时序 latent。"""
        raw_ctx_path = self.ctx_file if self.ctx_file is not None else str(self.task_config["ctx_path"])
        ctx_path = self._resolve_task_ctx_path(raw_ctx_path)
        self.ctx = np.asarray(joblib.load(ctx_path), dtype=np.float32)
        if self.ctx.ndim != 2:
            raise ValueError(f"Expected ctx shape [T, Z], got {self.ctx.shape}")
        if self.ctx.shape[0] <= 0:
            raise ValueError(f"Tracking ctx must contain at least one timestep, got {self.ctx.shape}")

        self.gamma = (
            float(self.tracking_gamma_override)
            if self.tracking_gamma_override is not None
            else float(self.task_config["gamma"])
        )
        self.window_size = (
            int(self.tracking_window_size_override)
            if self.tracking_window_size_override is not None
            else int(self.task_config["window_size"])
        )
        if self.window_size <= 0:
            raise ValueError(f"tracking window_size must be positive, got {self.window_size}")
        if not np.isfinite(self.gamma):
            raise ValueError(f"tracking gamma must be finite, got {self.gamma}")
        if self.gamma <= 0.0:
            raise ValueError(f"tracking gamma must be positive, got {self.gamma}")
        start = int(self.task_config["start"])
        end = int(self.task_config["end"])
        stop = int(self.task_config["stop"])
        last_ctx_index = int(self.ctx.shape[0] - 1)

        if start < 0:
            raise ValueError(f"Tracking start must be non-negative, got {start}")
        if start > last_ctx_index:
            raise ValueError(
                f"Tracking start {start} is out of range for ctx length {self.ctx.shape[0]}"
            )

        if self.ctx_file is not None:
            # A custom ctx.pkl is expected to represent the exact reference clip
            # being benchmarked, so we should consume the whole sequence instead of
            # inheriting the deploy-time walking.yaml horizon (end=2000, stop=0).
            end = last_ctx_index
            stop = last_ctx_index
        else:
            end = min(end, last_ctx_index)
            stop = min(max(stop, 0), last_ctx_index)

        self.t = start
        self.t_end = max(start, end)
        self.t_stop = stop

    @staticmethod
    def _normalize_goal_latent(name: str, latent: Any) -> np.ndarray:
        """把 goal latent 规范成 [1, Z] 的 float32 数组。"""
        arr = np.asarray(latent, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[0] != 1:
            raise ValueError(f"Goal latent '{name}' must have shape [1, Z], got {arr.shape}")
        return arr

    def _setup_goal_task(self) -> None:
        """初始化 goal reaching 路径所需的目标 latent 集。"""
        goal_path = self._resolve_task_ctx_path(str(self.task_config["ctx_path"]))
        raw = joblib.load(goal_path)
        if not isinstance(raw, dict):
            raise TypeError(f"Expected goal latent dict at {goal_path}, got {type(raw)}")

        available_names = list(raw.keys())
        selected_goals = self.task_config.get("selected_goals", available_names)
        if not isinstance(selected_goals, list):
            raise TypeError("selected_goals must be a list when task_type='goal'")

        missing = [name for name in selected_goals if name not in raw]
        if missing:
            raise ValueError(f"selected_goals contains missing entries: {missing}")

        self.goal_names = list(selected_goals)
        self.goal_latents = [
            self._normalize_goal_latent(name, raw[name]) for name in self.goal_names
        ]
        if not self.goal_names:
            raise ValueError("Goal task selected no valid goals")

        self.goal_name_to_index = {name: idx for idx, name in enumerate(self.goal_names)}
        self.goal_index = 0

    def get_goal_names(self) -> list[str]:
        """返回当前 goal task 中可用的目标名列表。"""
        if self.task_type != "goal":
            raise TypeError("Goal names are only available when task_type='goal'")
        return list(self.goal_names)

    def get_current_goal_name(self) -> str:
        """返回当前激活的 goal 名称。"""
        if self.task_type != "goal":
            raise TypeError("Current goal is only available when task_type='goal'")
        return self.goal_names[self.goal_index]

    def _current_goal_latent(self) -> np.ndarray:
        if self.task_type != "goal":
            raise TypeError("Current goal latent is only available when task_type='goal'")
        return self.goal_latents[self.goal_index]

    def set_goal_index(self, goal_index: int) -> str:
        """切换到指定序号的 goal，并返回 goal 名称。"""
        if self.task_type != "goal":
            raise TypeError("Goal switching is only available when task_type='goal'")
        idx = int(goal_index)
        if not 0 <= idx < len(self.goal_names):
            raise IndexError(f"goal_index out of range: {idx}, valid=[0, {len(self.goal_names) - 1}]")
        self.goal_index = idx
        return self.goal_names[self.goal_index]

    def set_goal_name(self, goal_name: str) -> int:
        """切换到指定名称的 goal，并返回对应序号。"""
        if self.task_type != "goal":
            raise TypeError("Goal switching is only available when task_type='goal'")
        if goal_name not in self.goal_name_to_index:
            raise KeyError(f"Unknown goal_name '{goal_name}'. Available: {self.goal_names}")
        self.goal_index = self.goal_name_to_index[goal_name]
        return self.goal_index

    def next_goal(self) -> str:
        """循环切换到下一个 goal，并返回新的 goal 名称。"""
        if self.task_type != "goal":
            raise TypeError("Goal switching is only available when task_type='goal'")
        self.goal_index = (self.goal_index + 1) % len(self.goal_names)
        return self.goal_names[self.goal_index]

    def _get_root_quat_and_ang_vel(self) -> tuple[np.ndarray, np.ndarray]:
        """从 plant 中恢复 BFM 风格的 root 姿态和角速度。

        在 compare_SBT 里的作用：
        - 模拟原版 low_state 里已经准备好的 `root_quat_b` / `root_ang_vel_b`

        对应原版：
        - `simulation_bridge.py::publish_low_state`
        - `state_processor.py::_prepare_low_state`
        """
        # 取出 MuJoCo 原始状态数组，便于阅读。
        qpos = self.plant.data.qpos
        qvel = self.plant.data.qvel

        # free joint 的 qpos 布局是 [root_pos(3), root_quat(4)]。
        root_quat_w = qpos[self._root_qpos_adr + 3 : self._root_qpos_adr + 7]

        # 强制转成 float64，避免后续 NumPy 计算的 dtype 问题。
        root_quat_w = np.asarray(root_quat_w, dtype=np.float64)

        # 提取世界系姿态里的纯 yaw 四元数。
        root_quat_yaw = _yaw_quat(root_quat_w[None, :])[0]

        # 转换到原版 BFM 使用的 heading 对齐 body frame。
        root_quat_b = _quat_mul(_quat_conjugate(root_quat_yaw[None, :]), root_quat_w[None, :])[0]

        # free joint 的 qvel 布局是 [root_lin_vel(3), root_ang_vel(3)]。
        root_ang_vel_b = np.asarray(
            qvel[self._root_qvel_adr + 3 : self._root_qvel_adr + 6], dtype=np.float64
        )

        # 返回 BFM low_state 等价的 root 姿态和角速度。
        return root_quat_b, root_ang_vel_b

    def _update_obs_buffers(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        root_quat_b: np.ndarray,
        root_ang_vel_b: np.ndarray,
    ) -> None:
        """把所有带历史的 observation 缓存推进一帧。

        在 compare_SBT 里的作用：
        - 取代原版 `Observation.update(...)` 回调链

        对应原版：
        - `bfm_zero.py::update`
        - `rl_policy/observations/bfm_zero.py` 中每个 observation 的 `update()`
        """
        # 先计算当前帧的 projected gravity。
        projected_gravity = _quat_rotate_inverse_numpy(
            root_quat_b[None, :], np.array([[0.0, 0.0, -1.0]], dtype=np.float64)
        )[0]

        # 遍历当前启用的 observation term。
        for obs_name in self.obs_cfg.keys():
            # 更新 root angular velocity history。
            if obs_name == "base_ang_vel_history":
                buf = self.obs_buffers[obs_name]
                buf[:] = np.roll(buf, 1, axis=0)
                buf[0, :] = root_ang_vel_b

            # 更新 projected gravity history。
            elif obs_name == "projected_gravity_history":
                buf = self.obs_buffers[obs_name]
                buf[:] = np.roll(buf, 1, axis=0)
                buf[0, :] = projected_gravity

            # 更新 q - q_default history。
            elif obs_name == "dof_pos_minus_default_history":
                buf = self.obs_buffers[obs_name]
                buf[:] = np.roll(buf, 1, axis=0)
                buf[0, :] = q - self.default_dof_angles

            # 更新 dq history。
            elif obs_name == "dof_vel_history":
                buf = self.obs_buffers[obs_name]
                buf[:] = np.roll(buf, 1, axis=0)
                buf[0, :] = dq

            # 更新 previous action history。
            elif obs_name == "prev_actions_history":
                buf = self.obs_buffers[obs_name]
                buf[:] = np.roll(buf, 1, axis=0)
                buf[0, :] = self.last_action

            # 更新单帧 previous action。
            elif obs_name == "prev_actions":
                self.obs_buffers[obs_name][:] = self.last_action

    def _build_policy_obs(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        root_quat_b: np.ndarray,
        root_ang_vel_b: np.ndarray,
    ) -> np.ndarray:
        """按原版配置顺序构造 policy observation 向量。

        在 compare_SBT 里的作用：
        - 取代原版 `ObsGroup.compute()` 这条观测构造路径

        对应原版：
        - `bfm_zero.py::prepare_obs_for_rl`
        - `ObsGroup.compute()`
        - `rl_policy/observations/bfm_zero.py` 中各个 observation 的 `compute()`
        """
        # 先推进所有 history 缓冲。
        self._update_obs_buffers(q, dq, root_quat_b, root_ang_vel_b)

        # 对当前帧 observation term 再算一次 projected gravity。
        projected_gravity = _quat_rotate_inverse_numpy(
            root_quat_b[None, :], np.array([[0.0, 0.0, -1.0]], dtype=np.float64)
        )[0]

        # 每个 observation term 都会生成一个 chunk，最后按顺序拼接。
        chunks: list[np.ndarray] = []

        # 按 YAML 定义顺序遍历，这样最终维度布局就和原版一致。
        for obs_name, obs_conf in self.obs_cfg.items():
            # 取每个 term 的缩放系数。
            scale = float(obs_conf.get("scale", 1.0))

            # 当前 root angular velocity。
            if obs_name == "base_ang_vel":
                chunks.append(root_ang_vel_b * scale)

            # 当前 projected gravity。
            elif obs_name == "projected_gravity":
                chunks.append(projected_gravity * scale)

            # 当前 q - q_default。
            elif obs_name == "dof_pos_minus_default":
                chunks.append((q - self.default_dof_angles) * scale)

            # 当前 dq。
            elif obs_name == "dof_vel":
                chunks.append(dq * scale)

            # 当前 previous action。
            elif obs_name == "prev_actions":
                chunks.append(self.obs_buffers[obs_name] * scale)

            # 所有 history buffer 与原版一样拍平成一维向量。
            elif obs_name in {
                "base_ang_vel_history",
                "projected_gravity_history",
                "dof_pos_minus_default_history",
                "dof_vel_history",
                "prev_actions_history",
            }:
                chunks.append(self.obs_buffers[obs_name].reshape(-1) * scale)

            # 理论上这里不会走到，因为上面初始化时已经检查过支持列表。
            else:  # pragma: no cover
                raise ValueError(f"Unsupported observation '{obs_name}'")

        # 拼成最终观测，并加 batch 维度，和原版一致返回 [1, D]。
        obs = np.concatenate(chunks, axis=-1)[None, :].astype(np.float32)

        # 返回最终观测。
        return obs

    def _build_tracking_latent(self) -> np.ndarray:
        """构造 tracking 任务的折扣 latent z。

        在 compare_SBT 里的作用：
        - 复刻原版 tracking latent 预处理逻辑

        对应原版：
        - `bfm_zero.py::prepare_obs_for_rl` 里的 tracking 分支
        """
        # 从当前 tracking cursor 开始截取一个 latent window。
        window = self.ctx[self.t : self.t + self.window_size]

        # 如果意外越界到末尾之外，就退化成最后一个 latent。
        if len(window) == 0:
            window = self.ctx[-1:]

        # 构造 [1, gamma, gamma^2, ...] 折扣权重。
        discounts = self.gamma ** np.arange(len(window), dtype=np.float32)

        # 归一化权重，使其和为 1。
        discounts = discounts / np.sum(discounts)

        # 对 window 做折扣平均。
        discounted_avg = np.sum(window * discounts[:, None], axis=0)

        # 复刻原版 BFM 的 norm 恢复步骤。
        norm_now = float(np.linalg.norm(discounted_avg))
        norm_ref = float(np.linalg.norm(self.ctx[0]))
        if norm_now > 1e-12 and norm_ref > 0:
            discounted_avg = discounted_avg / norm_now * norm_ref

        # 加 batch 维，返回 [1, Z]。
        return discounted_avg[None, :].astype(np.float32)

    def _advance_tracking_cursor(self) -> None:
        """按原版逻辑推进 tracking latent 游标。

        在 compare_SBT 里的作用：
        - 保持 tracking z 与原版配置一致地向前推进

        对应原版：
        - `bfm_zero.py::prepare_obs_for_rl` 里 tracking 分支的游标更新
        """
        # 只要还没到 end frame，就继续往前推进。
        if self.t < self.t_end:
            self.t += 1
            self.t = self.t % self.ctx.shape[0]

        # 一旦达到 end frame，就固定在 stop frame。
        else:
            self.t = self.t_stop

    def _build_policy_input_with_latent(self, obs: np.ndarray, latent: np.ndarray) -> np.ndarray:
        """把 policy observation 和 task latent 拼成最终 ONNX 输入。"""
        z = np.asarray(latent, dtype=np.float32)
        if z.ndim == 1:
            z = z[None, :]
        if z.ndim != 2 or z.shape[0] != 1:
            raise ValueError(f"Expected task latent shape [1, Z], got {z.shape}")

        policy_input = np.concatenate([obs, z], axis=-1).astype(np.float32)
        if int(policy_input.shape[-1]) != self.model_input_dim:
            raise ValueError(
                f"BFM model input dim mismatch: built {int(policy_input.shape[-1])}, "
                f"model expects {self.model_input_dim}"
            )
        return policy_input

    def _run_policy_step_with_latent(
        self,
        task_latent: np.ndarray,
        *,
        do_step: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
        """执行一步通用的 BFM policy 前向与 PD 下发。"""
        state = self.plant.get_canonical_state()
        q = state.q
        dq = state.dq

        root_quat_b, root_ang_vel_b = self._get_root_quat_and_ang_vel()
        obs = self._build_policy_obs(q, dq, root_quat_b, root_ang_vel_b)
        policy_input = self._build_policy_input_with_latent(obs, task_latent)

        raw_action = self.ort_session.run([self.output_name], {self.input_name: policy_input})[0]
        raw_action = np.asarray(raw_action, dtype=np.float64).reshape(-1)
        raw_action = np.clip(raw_action, -1.0, 1.0)

        action_scaled = self.action_rescale * raw_action
        self.last_action = action_scaled.copy()

        policy_action = np.zeros(self.num_dofs, dtype=np.float64)
        policy_action[self.controlled_joint_indices] = action_scaled
        q_des = policy_action * self.action_scale + self.default_dof_angles
        q_des_clipped = np.clip(q_des, self.q_lower, self.q_upper)
        num_q_clipped = int(np.count_nonzero(np.abs(q_des_clipped - q_des) > 1e-12))
        q_des = q_des_clipped

        tau, num_tau_clipped = self._apply_q_des_via_substep_pd(q_des, do_step=do_step)
        return obs, policy_input, action_scaled, q_des, tau, num_q_clipped, num_tau_clipped

    def _compute_tau_from_q_des(
        self,
        q_des: np.ndarray,
        q: np.ndarray,
        dq: np.ndarray,
    ) -> tuple[np.ndarray, int]:
        """把 q_des 转成 torque，并做 effort clip。

        在 compare_SBT 里的作用：
        - 实现冻结后的 command schema：
          policy 只输出 `q_des`
          adapter 本地负责做 PD

        对应原版：
        - 本质上等价于下面两块拼起来：
          - `command_sender.py` 发送 `q_target, dq_target=0, tau_ff=0, kp, kd`
          - `simulation_bridge.py::compute_torques` 在仿真侧执行：
            `tau_ff + kp*(q_des-q) + kd*(dq_des-dq)`
        """
        # 按 compare_SBT 冻结的语义做 PD。
        # 这等价于原版里 dq_des=0、tau_ff=0 的情况。
        tau = self.kp * (q_des - q) + self.kd * (0.0 - dq)
        # 按 robot effort limit 做 clip，这和原版 sim bridge 的行为一致。
        tau_clipped = np.clip(tau, -self.tau_limit, self.tau_limit)

        # 统计有多少关节被 clip，用于调试。
        num_tau_clipped = int(np.count_nonzero(np.abs(tau_clipped - tau) > 1e-12))

        # 返回 clip 后的 torque 和 clip 数量。
        return tau_clipped, num_tau_clipped

    def _apply_q_des_via_substep_pd(
        self,
        q_des: np.ndarray,
        *,
        do_step: bool,
    ) -> tuple[np.ndarray, int]:
        """在每个 physics substep 里重算一次 PD torque。

        在 compare_SBT 里的作用：
        - 更贴近原版 BFM 下层语义：
          `q_des/kp/kd` 以 control rate 更新，
          但 torque 在 sim rate 下按最新 `q/dq` 重算

        对应原版：
        - `bfm-deploy/sim_env/base_sim.py::sim_step`
        - `bfm-deploy/sim_env/utils/simulation_bridge.py::compute_torques`

        返回值：
        - `last_tau`: 最后一个 substep 上实际施加的 torque
        - `total_tau_clipped`: 这个 control step 内所有 substep 的 clip 次数总和
        """
        # 如果当前调用方只是想“算这一帧会下发什么”，不真正推进仿真，
        # 那就只基于当前状态计算一次 torque 并写入 ctrl。
        if not do_step:
            state = self.plant.get_canonical_state()
            tau, num_tau_clipped = self._compute_tau_from_q_des(q_des, state.q, state.dq)
            self.plant.set_torque(tau)
            return tau, num_tau_clipped

        # 记录最后一个 substep 的 torque，用于调试输出。
        last_tau = np.zeros_like(q_des)

        # 累积这个 control step 内一共发生了多少次 torque clip。
        total_tau_clipped = 0

        # 在每个 physics substep 里都重新读取最新状态并重算 PD。
        for _ in range(self.control_substeps):
            state = self.plant.get_canonical_state()
            tau, num_tau_clipped = self._compute_tau_from_q_des(q_des, state.q, state.dq)
            self.plant.set_torque(tau)
            self.plant.step(1)

            last_tau = tau
            total_tau_clipped += num_tau_clipped

        return last_tau, total_tau_clipped

    def step_init_once(self, *, do_step: bool = True) -> tuple[np.ndarray, np.ndarray, int]:
        """执行一步“插值到默认站姿”的初始化控制。

        在 compare_SBT 里的作用：
        - 复刻原版 BFM 的 get-ready 插值阶段

        对应原版：
        - `bfm_zero.py::get_init_target`
        - `_rl_step_scheduled` 里 `self.get_ready_state` 为真时的分支
        """
        # 读取当前 canonical joint 状态。
        state = self.plant.get_canonical_state()
        q = state.q
        dq = state.dq

        # 把当前 init step 转成 [0, 1] 之间的插值进度。
        progress = min(self.init_count, self.init_interp_steps) / max(self.init_interp_steps, 1)

        # 从当前 q 线性插值到默认站姿。
        q_des = q + (self.default_dof_angles - q) * progress

        # 对插值目标做 joint limit clip。
        q_des = np.clip(q_des, self.q_lower, self.q_upper)

        # 更贴近原版下层语义：
        # 在每个 physics substep 中用最新 q/dq 重算一次 PD torque。
        # tau, num_tau_clipped = self._apply_q_des_via_substep_pd(q_des, do_step=do_step)
        tau, num_tau_clipped = self._apply_q_des_via_substep_pd(self.default_dof_angles, do_step=do_step)

        # init 计数往前推进一格。
        self.init_count += 1

        # 返回 init target、对应 torque 和 clip 信息。
        return q_des, tau, num_tau_clipped

    def step_once(self, *, do_step: bool = True) -> BFMTrackingStepResult:
        """执行一步 BFM tracking 控制。

        在 compare_SBT 里的作用：
        - 这是“原版 BFM 一步 policy loop”的直接替代版本
        - 区别在于 ZMQ 边界被拿掉了，torque 直接写给 unified plant

        对应原版：
        - 主要对应 `bfm_zero.py::_rl_step_scheduled`
        """
        if self.task_type != "tracking":
            raise TypeError(
                f"BFMTrackingAdapter expects task_type='tracking', got '{self.task_type}'"
            )

        z = self._build_tracking_latent()
        obs, policy_input, action_scaled, q_des, tau, num_q_clipped, num_tau_clipped = (
            self._run_policy_step_with_latent(z, do_step=do_step)
        )

        # 打包这一帧的所有调试和输出量。
        result = BFMTrackingStepResult(
            obs_dim=int(obs.shape[-1]),
            policy_input_dim=int(policy_input.shape[-1]),
            action_scaled=action_scaled.copy(),
            q_des=q_des.copy(),
            tau=tau.copy(),
            num_q_clipped=num_q_clipped,
            num_tau_clipped=num_tau_clipped,
            step_index=self.step_idx,
            tracking_t=self.t,
        )

        # 推进 tracking latent 游标，为下一步做准备。
        self._advance_tracking_cursor()

        # 步数加一。
        self.step_idx += 1

        # 返回这一帧的结构化结果。
        return result


class BFMGoalAdapter(BFMTrackingAdapter):
    """驱动 UnifiedMujocoPlant 的 BFM goal reaching 适配器。"""

    def __init__(
        self,
        plant: UnifiedMujocoPlant,
        *,
        policy_yaml: str | None = None,
        robot_yaml: str | None = None,
        task_yaml: str | None = None,
        ctx_file: str | None = None,
        model_onnx: str | None = None,
        control_rate_hz: float = 50.0,
        init_interp_steps: int = 500,
    ) -> None:
        paths = FrameworkPaths()
        super().__init__(
            plant,
            policy_yaml=policy_yaml,
            robot_yaml=robot_yaml,
            task_yaml=task_yaml or paths.bfm_goal_yaml,
            ctx_file=ctx_file,
            model_onnx=model_onnx,
            control_rate_hz=control_rate_hz,
            init_interp_steps=init_interp_steps,
        )
        if self.task_type != "goal":
            raise ValueError(f"BFMGoalAdapter requires task_type='goal', got '{self.task_type}'")

    def step_once(self, *, do_step: bool = True) -> BFMGoalStepResult:
        """执行一步 BFM goal reaching 控制。"""
        goal_name = self.get_current_goal_name()
        goal_latent = self._current_goal_latent()
        obs, policy_input, action_scaled, q_des, tau, num_q_clipped, num_tau_clipped = (
            self._run_policy_step_with_latent(goal_latent, do_step=do_step)
        )

        result = BFMGoalStepResult(
            obs_dim=int(obs.shape[-1]),
            policy_input_dim=int(policy_input.shape[-1]),
            action_scaled=action_scaled.copy(),
            q_des=q_des.copy(),
            tau=tau.copy(),
            num_q_clipped=num_q_clipped,
            num_tau_clipped=num_tau_clipped,
            step_index=self.step_idx,
            goal_index=self.goal_index,
            goal_name=goal_name,
            goal_latent_norm=float(np.linalg.norm(goal_latent)),
        )
        self.step_idx += 1
        return result
