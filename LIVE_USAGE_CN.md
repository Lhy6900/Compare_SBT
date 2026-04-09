# compare_SBT live 脚本使用说明

> 注意：本文档包含历史说明，参数与默认值请以 `README.md` 和各脚本 `--help` 输出为准。

这份说明面向当前工作区里的 live 入口脚本：

- `scripts/run_bfm_tracking_live.py`
- `scripts/run_bfm_goal_live.py`
- `scripts/run_sonic_live.py`
- `scripts/run_sonic_tracking_live.py`
- `scripts/run_twist_live.py`
- `scripts/run_decoupled_live.py`

它对应的是当前 `compare_SBT` 版本，也就是把 [`unisim.md`](/home/ubuntu/unitracker/unisim.md) 里 C 部分落实到代码后的这一版。

## 1. 运行前置

在当前工作区里，系统 Python 没装 `mujoco`。请统一用下面这个虚拟环境：

```bash
cd /home/ubuntu/unitracker/compare_SBT
/home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python scripts/run_xxx_live.py ...
```

## 2. 当前有哪些 live 脚本

| 脚本 | 作用 | 当前可调参数概览 |
| --- | --- | --- |
| `run_bfm_tracking_live.py` | 跑 BFM tracking adapter | `--xml-source`、`--passive-source`、`--ctx-file` |
| `run_bfm_goal_live.py` | 跑 BFM goal-reaching adapter | `--xml-source`、`--passive-source`、`--goal-name`、`--goal-index`、`--list-goals`、`--cycle-goals-every`、`--init-steps` |
| `run_sonic_live.py` | 跑 SONIC decoder/encoder adapter | `--xml-source`、`--passive-source`、`--token-source`、`--token-file`、`--reference-motion-dir`、`--unified-trajectory-file`、`--encoder-mode-id`、`--init-steps` |
| `run_sonic_tracking_live.py` | 只是复用 `run_sonic_live.py` 的 `main()` | 和 `run_sonic_live.py` 完全相同 |
| `run_twist_live.py` | 跑 TWIST 低层 tracker | `--xml-source`、`--passive-source`、`--mimic-source`、`--mimic-file`、`--unified-trajectory-file`、`--mimic-loop/--no-mimic-loop`、`--device`、`--init-steps` |
| `run_decoupled_live.py` | 跑 decoupled_wbc adapter | `--adapter-version`、`--xml-source`、`--passive-source`、`--upper-body-source`、`--upper-body-file`、`--upper-body-loop/--no-upper-body-loop`、`--navigate-cmd`、`--base-height-command`、`--torso-rpy-cmd`、`--init-steps` |

## 3. 通用参数说明

下面这几个参数在多个 live 脚本里都出现。

### `--xml-source {sonic,bfm}`

选择加载哪套 MuJoCo XML。

- `sonic`
  - 加载 `GR00T-WholeBodyControl/gear_sonic_deploy/g1/g1_29dof.xml`
  - 这是当前所有脚本的默认值
- `bfm`
  - 加载 `bfm/bfm-deploy/data/robots/g1/scene_29dof_freebase.xml`

常见用法：

```bash
/home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python scripts/run_twist_live.py --xml-source bfm
```

### `--passive-source {original,sonic,bfm}`

决定是否用另一套 XML 的被动参数覆盖当前 plant 的被动参数。

- `original`
  - 不覆盖
  - 保留当前 `--xml-source` 对应 XML 自己的参数
  - 这是默认值
- `sonic`
  - 从 SONIC XML 复制 canonical 29 个关节的 `armature`、`damping`、`frictionloss`
- `bfm`
  - 从 BFM XML 复制 canonical 29 个关节的 `armature`、`damping`、`frictionloss`

这适合做类似“SONIC 几何/控制结构 + BFM passive 参数”的对比。

## 4. `run_bfm_tracking_live.py`

### 基本命令

```bash
cd /home/ubuntu/unitracker/compare_SBT
/home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python scripts/run_bfm_tracking_live.py
```

### 可调参数

| 参数 | 默认值 | 可选值/格式 | 说明 |
| --- | --- | --- | --- |
| `--xml-source` | `sonic` | `sonic` / `bfm` | 选择 plant XML |
| `--passive-source` | `original` | `original` / `sonic` / `bfm` | 选择 passive 参数来源 |
| `--ctx-file` | 无 | `.pkl` 文件路径 | 覆盖默认的 tracking latent 文件 |
| `--unified-trajectory-file` | 无 | `UnifiedTrajectory` `.npz` 路径 | 脚本内部先编译 `ctx.pkl`，再启动 BFM tracking |

### 当前版本的固定行为

- 这个脚本没有暴露 `--init-steps`
- 初始化插值步数在代码里固定为 `500`
- 控制频率固定是 `50 Hz`
- 如果 `sim_dt=0.005`，那么每个 control step 会跑 `4` 个物理 substep

### `--ctx-file`

默认情况下，脚本会继续读取：

- `bfm/bfm-deploy/config/exp/tracking/walking.yaml`
  里配置的 `ctx_path`

也就是当前工作区默认的：

- `bfm/bfm-deploy/model/tracking_inference/zs_walking.pkl`

如果你想让 BFM tracking 跟 `UnifiedTrajectory` 对齐，可以先离线编译一份新的 `ctx.pkl`，再通过 `--ctx-file` 显式覆盖：

```bash
cd /home/ubuntu/unitracker/compare_SBT
/home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python scripts/compile_bfm_tracking_ctx_from_unified_trajectory.py \
  --unified-trajectory-file /tmp/walk1_subject1_unified.npz \
  --output /tmp/walk1_subject1_ctx.pkl
```

然后再运行：

```bash
/home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python scripts/run_bfm_tracking_live.py \
  --ctx-file /tmp/walk1_subject1_ctx.pkl
```

### `--unified-trajectory-file`

如果你不想手工分两步，也可以直接：

```bash
/home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python scripts/run_bfm_tracking_live.py \
  --unified-trajectory-file /tmp/walk1_subject1_unified.npz
```

当前脚本会自动做：

```text
UnifiedTrajectory -> ctx.pkl -> BFMTrackingAdapter
```

限制：

- `--unified-trajectory-file` 和 `--ctx-file` 不能同时使用

### 示例

```bash
/home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python scripts/run_bfm_tracking_live.py --xml-source bfm
```

## 4.1 `run_bfm_goal_live.py`

这个脚本对应的是 `bfm-deploy` 里的 goal reaching 路径。

### 基本命令

```bash
cd /home/ubuntu/unitracker/compare_SBT
/home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python scripts/run_bfm_goal_live.py
```

### 可调参数

| 参数 | 默认值 | 可选值/格式 | 说明 |
| --- | --- | --- | --- |
| `--xml-source` | `sonic` | `sonic` / `bfm` | 选择 plant XML |
| `--passive-source` | `original` | `original` / `sonic` / `bfm` | 选择 passive 参数来源 |
| `--goal-name` | 无 | 字符串 | 按名称选择一个 goal |
| `--goal-index` | 无 | 整数 | 按序号选择一个 goal |
| `--list-goals` | 关闭 | 开关 | 只打印当前可用的 goal 列表后退出 |
| `--cycle-goals-every` | 无 | 正整数 | 每隔 N 个 policy step 自动切到下一个 goal |
| `--init-steps` | `500` | 整数 | 初始化插值步数 |

### 当前版本的 goal latent 说明

- 默认 task 配置来自：
  - `bfm/bfm-deploy/config/exp/goal/goal.yaml`
- 默认 latent 文件来自：
  - `bfm/bfm-deploy/model/goal_inference/goal_reaching.pkl`
- 当前文件结构是：
  - `dict[str, ndarray]`
  - 每个 goal 对应一个形状约为 `[1, 256]` 的 latent

### `--goal-name` / `--goal-index`

- 两个参数二选一
- 如果两个都不传，默认使用列表里的第 `0` 个 goal

先看 goal 列表：

```bash
/home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python scripts/run_bfm_goal_live.py --list-goals
```

按名字启动：

```bash
/home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python scripts/run_bfm_goal_live.py --goal-name dance1_subject3_4024
```

按序号启动：

```bash
/home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python scripts/run_bfm_goal_live.py --goal-index 3
```

### `--cycle-goals-every`

这个参数是 compare_SBT 里额外加的非交互式切换方式，用来替代原版终端里按键切 goal 的体验。

例如每 `200` 个 policy step 切一次：

```bash
/home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python scripts/run_bfm_goal_live.py --cycle-goals-every 200
```

## 5. `run_sonic_live.py`

`run_sonic_tracking_live.py` 只是直接调用 `run_sonic_live.py` 的 `main()`，所以参数完全一样。

### 基本命令

```bash
cd /home/ubuntu/unitracker/compare_SBT
/home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python scripts/run_sonic_live.py
```

### 可调参数

| 参数 | 默认值 | 可选值/格式 | 说明 |
| --- | --- | --- | --- |
| `--xml-source` | `sonic` | `sonic` / `bfm` | 选择 plant XML |
| `--passive-source` | `original` | `original` / `sonic` / `bfm` | 选择 passive 参数来源 |
| `--token-source` | `encoder` | `zero` / `fixed` / `external` / `encoder` | 选择 decoder 的 token 来源 |
| `--token-file` | 无 | 文件路径 | 给 `fixed` 或 `external` 提供 token 数据 |
| `--reference-motion-dir` | 内置冻结路径 | 目录路径 | 给 `encoder` 模式提供参考动作目录 |
| `--unified-trajectory-file` | 无 | `UnifiedTrajectory` `.npz` 路径 | 把统一轨迹直接转换成 SONIC encoder 需要的 reference view |
| `--encoder-mode-id` | `0` | 整数 | 选择 encoder mode |
| `--init-steps` | `150` | 整数 | 初始化插值步数；默认来自 `3.0s / 0.02s` |

### `--token-source` 详细说明

- `zero`
  - token 恒为全 0
  - 不需要 `--token-file`
- `fixed`
  - 从 `--token-file` 读取一个固定 token
  - 如果没传 `--token-file` 会直接报错
- `external`
  - 代码里会创建一个“可外部更新”的 token provider
  - 但当前 `run_sonic_live.py` 没有再暴露实时更新入口
  - 所以当前脚本里它的实际效果是：
    - 传了 `--token-file`：把这个文件作为初始 token，并保持不变
    - 没传 `--token-file`：整个运行过程都保持全 0
- `encoder`
  - 用 SONIC encoder ONNX 从参考动作目录在线编码 token
  - 这是当前默认模式

### `--token-file` 支持的文件格式

支持：

- `.npy`
- `.npz`
  - 读取第一个 array
- 纯文本 / `.txt`
- `.csv`

读取后会被直接展平成 1 维向量。

### `--reference-motion-dir` 目录要求

`encoder` 模式下，这个目录里至少要有：

- `joint_pos.csv`
- `joint_vel.csv`
- `body_quat.csv`
- `body_pos.csv`

要求：

- `joint_pos.csv` 必须是 29 列
- `joint_vel.csv` 必须是 29 列
- `body_quat.csv` 至少 4 列
- `body_pos.csv` 至少 3 列
- 这 4 个文件的时间长度必须一致

当前默认目录是：

```text
/home/ubuntu/unitracker/GR00T-WholeBodyControl/gear_sonic_deploy/reference/example/walking_quip_360_R_002__A428
```

### `--unified-trajectory-file`

这是当前版本新加的统一轨迹入口。

当你传：

```bash
--unified-trajectory-file /path/to/motion.npz
```

脚本会把 `UnifiedTrajectory` 里的：

- `joint_pos_canonical`
- `joint_vel_canonical`
- `root_quat_wxyz`
- `root_pos_xyz`

重排/透传成 SONIC encoder 需要的 reference motion view。

其中关节顺序会从 `canonical_29` 自动转换成 SONIC 使用的 IsaacLab 顺序，所以不需要你手工再导出一套 `joint_pos.csv` / `joint_vel.csv`。

限制：

- `--unified-trajectory-file` 不能和 `--reference-motion-dir` 同时使用
- 这个参数只有在 `--token-source encoder` 时才真正参与 token 编码

### `--encoder-mode-id` 当前版本建议值

当前 `observation_config.yaml` 里定义了 3 个 mode：

- `0`
  - `g1`
  - 这是默认值
- `1`
  - `teleop`
- `2`
  - `smpl`

虽然脚本允许你传任意整数，但当前版本建议只用 `0/1/2`。其它值不会立刻报错，但行为不建议依赖。

### 示例

```bash
/home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python scripts/run_sonic_live.py --token-source zero
```

```bash
/home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python scripts/run_sonic_live.py --token-source fixed --token-file /path/to/token.npy
```

```bash
/home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python scripts/run_sonic_tracking_live.py --xml-source bfm --passive-source sonic
```

## 6. `run_twist_live.py`

### 基本命令

```bash
cd /home/ubuntu/unitracker/compare_SBT
/home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python scripts/run_twist_live.py
```

### 可调参数

| 参数 | 默认值 | 可选值/格式 | 说明 |
| --- | --- | --- | --- |
| `--xml-source` | `sonic` | `sonic` / `bfm` | 选择 plant XML |
| `--passive-source` | `original` | `original` / `sonic` / `bfm` | 选择 passive 参数来源 |
| `--mimic-source` | `default` | `default` / `file` | 选择 mimic 输入来源 |
| `--mimic-file` | 无 | 文件路径 | 当 `--mimic-source file` 时必填 |
| `--unified-trajectory-file` | 无 | `UnifiedTrajectory` `.npz` 路径 | 把 `UnifiedTrajectory` 当作统一轨迹源，自动转换成 TWIST `mimic_obs` |
| `--mimic-loop` / `--no-mimic-loop` | `--mimic-loop` | 布尔开关 | 文件序列播完后是否循环 |
| `--device` | `cpu` | 例如 `cpu`、`cuda`、`cuda:0` | TorchScript policy 的运行设备 |
| `--init-steps` | `150` | 整数 | 初始化插值步数；默认来自 `3.0s / 0.02s` |

### `--mimic-source` 详细说明

- `default`
  - 使用代码内置的静态 `DEFAULT_MIMIC_OBS`
- `file`
  - 从 `--mimic-file` 读取一个时间序列

### `--unified-trajectory-file`

这是当前版本新加的统一轨迹入口。

当你传：

```bash
--unified-trajectory-file /path/to/motion.npz
```

脚本会把 `UnifiedTrajectory` 里的 full-state 轨迹自动转换成 TWIST 所需的 `mimic_obs [T, 33]`。

当前转换使用的信息包括：

- `joint_pos_canonical`
- `root_pos_xyz`
- `root_quat_wxyz`
- `root_lin_vel_xyz`
- `root_ang_vel_xyz`

转换逻辑是：

- 从 `canonical_29` 里切出 TWIST 需要的 `25` 维 mimic joint 顺序
- 用 root 的位置、姿态、线速度、角速度拼成标准 `mimic_obs`

限制：

- `--unified-trajectory-file` 不能和 `--mimic-source file` / `--mimic-file` 同时使用
- `--mimic-loop` / `--no-mimic-loop` 仍然会控制序列是否循环

注意：

- adapter 内部其实还支持 `external`
- 但当前 `run_twist_live.py` 没把这个模式暴露到 CLI
- 所以当前脚本只能直接用 `default` 或 `file`

### `--mimic-file` 支持的文件格式和形状

支持：

- `.npy`
- `.npz`
  - 读取第一个 array
- `.json`
- 纯文本 / `.txt`
- `.csv`

要求数组形状是：

```text
[T, 33]
```

也就是每一帧 33 维 mimic obs。

### `--device` 说明

- 默认是 `cpu`
- 如果传的是 `cuda` 或 `cuda:0`，但当前机器上 `torch.cuda.is_available()` 为假，代码会自动退回到 `cpu`

### 示例

```bash
/home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python scripts/run_twist_live.py --mimic-source file --mimic-file /path/to/mimic.npy
```

```bash
/home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python scripts/run_twist_live.py --mimic-source file --mimic-file /path/to/mimic.csv --no-mimic-loop
```

```bash
/home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python scripts/run_twist_live.py \
  --unified-trajectory-file /path/to/motion.npz
```

## 7. `run_decoupled_live.py`

这是当前参数关系最复杂的一个脚本，因为它同时保留了 `v1` 和 `v2` 两套语义。

### 基本命令

```bash
cd /home/ubuntu/unitracker/compare_SBT
/home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python scripts/run_decoupled_live.py
```

### 可调参数

| 参数 | 默认值 | 可选值/格式 | 说明 |
| --- | --- | --- | --- |
| `--adapter-version` | 脚本顶部常量决定 | `v1` / `v2` | 选择 decoupled 适配方式 |
| `--xml-source` | `sonic` | `sonic` / `bfm` | 选择 plant XML |
| `--passive-source` | `original` | `original` / `sonic` / `bfm` | 选择 passive 参数来源 |
| `--upper-body-source` | `default` | `default` / `file` | 只对 `v1` 真正有意义 |
| `--upper-body-file` | 无 | 文件路径 | `v1` 下可作为上肢序列；`v2` 下会触发语义 waypoint 序列加载 |
| `--upper-body-loop` / `--no-upper-body-loop` | `--upper-body-loop` | 布尔开关 | 只对 `v1 + file` 真正生效 |
| `--navigate-cmd` | `0,0,0` | `vx,vy,wz` 三个逗号分隔浮点数 | 下肢导航命令 |
| `--base-height-command` | 配置文件默认值 | 单个浮点数 | 基座高度命令 |
| `--torso-rpy-cmd` | `0,0,0` | `roll,pitch,yaw` 三个逗号分隔浮点数 | 躯干姿态命令 |
| `--init-steps` | `150` | 整数 | 初始化插值步数；默认来自 `3.0s / 0.02s` |

### 当前版本脚本顶部常量

如果你不传 `--adapter-version`，脚本会读顶部常量，而不是 argparse 自己的默认值。

当前版本是：

```python
LIVE_ADAPTER_VERSION = "v2"
V2_ENABLE_WAIST_TO_TORSO_RPY = True
V2_USE_INTERNAL_WAYPOINT_DEMO = True
```

这意味着当前“裸跑”：

- 默认走 `v2`
- 默认开启 “waist waypoint -> torso_rpy_cmd” 的 MuJoCo FK 自动换算
- 默认开启脚本内置 waypoint demo

### `v1` 和 `v2` 的区别

#### `v1`

- 上肢来自一个 provider
  - `default`：固定姿态
  - `file`：文件序列
- 下肢直接吃：
  - `navigate_cmd`
  - `base_height_command`
  - `torso_rpy_cmd`

换句话说，`v1` 更像“显式命令驱动版”。

#### `v2`

- 上肢目标被表达成 17 维 semantic pose
  - `waist(3) + arms/wrists(14)`
- 支持按 `target_time` 调度 waypoint
- `torso_rpy_cmd` 默认不是直接从 CLI 用，而是根据 waist 目标做 FK 自动推出来

换句话说，`v2` 更像“语义 waypoint 版”。

### `--upper-body-source` / `--upper-body-file` 在 `v1` 和 `v2` 下的差别

#### `v1`

- `--upper-body-source default`
  - 用 teleop YAML 里的默认 locomotion 上肢姿态
- `--upper-body-source file --upper-body-file <path>`
  - 从文件读取上肢序列
- `--upper-body-loop/--no-upper-body-loop`
  - 会真的控制序列是否循环

#### `v2`

当前代码里：

- `--upper-body-source` 基本不决定行为
- 只要传了 `--upper-body-file`，脚本就会加载它作为 semantic sequence
- `--upper-body-loop/--no-upper-body-loop` 在 `v2` 里不会起作用

这是当前 CLI 和内部实现之间最容易误解的一点。

### `--upper-body-file` 支持的文件格式

支持：

- `.npy`
- `.npz`
  - 读取第一个 array
- `.json`
- 纯文本 / `.txt`
- `.csv`

#### `v1` 下的形状要求

`v1` 最终需要的是每帧 14 维上肢关节目标，但当前 loader 也接受以下几种输入：

- `[T, 14]`
  - 直接当成 upper body
- `[T, 17]`
  - 当成 `waist(3) + upper(14)`，其中 waist 会被丢掉
- `[T, 29]`
  - 当成 canonical full-body，然后取 `15:29` 这一段上肢

#### `v2` 下的形状要求

`v2` 最终需要的是每帧 17 维 semantic upper-body pose，当前 loader 接受：

- `[T, 17]`
  - 直接使用
- `[T, 14]`
  - 自动在前面补 3 个 0，当成 waist 为 0
- `[T, 29]`
  - 当成 canonical full-body，然后取 `12:29`

### `--navigate-cmd`

格式：

```text
vx,vy,wz
```

例如：

```bash
--navigate-cmd 0.15,0,0
```

当前单位与原始 decoupled_wbc 一致：

- `vx` / `vy`：m/s
- `wz`：rad/s

### `--base-height-command`

如果不传，默认来自 decoupled 的 gear_wbc 配置：

```text
height_cmd: 0.74
```

### `--torso-rpy-cmd`

格式：

```text
roll,pitch,yaw
```

例如：

```bash
--torso-rpy-cmd 0,0.1,0
```

但要注意：

- 在 `v1` 里它是直接生效的
- 在当前默认的 `v2` 里，且 `V2_ENABLE_WAIST_TO_TORSO_RPY=True` 时，它基本会被 semantic waypoint 同步逻辑覆盖
- 也就是说，当前版本下它对 `v2` 不是一个稳定可靠的主控制入口

### 当前 `v2` 内置 waypoint demo 的真实行为

在当前脚本里，如果：

- 你没传 `--adapter-version`
  - 就会默认走 `v2`
- 你也没传 `--upper-body-file`
- 且顶部 `V2_USE_INTERNAL_WAYPOINT_DEMO=True`

那么脚本会加载内置的 3 个 waypoint：

- 时间：`[0.0, 2.0, 4.0]` 秒
- 导航命令：
  - `[0.0, 0.0, 0.0]`
  - `[0.15, 0.0, 0.0]`
  - `[0.0, 0.0, 0.0]`
- 基座高度：
  - `0.74`
  - `0.76`
  - `0.74`

并且有一个细节：

- 第 1 个 waypoint 的 `navigate_cmd` 和 `base_height_command` 会被 CLI 覆盖
- 后面的 waypoint 仍然使用脚本里写死的内置值

所以如果你只是想“给一个固定命令持续跑”，当前最稳妥的方式通常是：

- 直接用 `--adapter-version v1`
- 或者自己传 `--upper-body-file`
- 或者手动改脚本顶部的 `V2_USE_INTERNAL_WAYPOINT_DEMO`

### 示例

#### 例 1：按 `v1` 跑固定命令

```bash
/home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python scripts/run_decoupled_live.py \
  --adapter-version v1 \
  --navigate-cmd 0.1,0,0 \
  --base-height-command 0.74 \
  --torso-rpy-cmd 0,0,0
```

#### 例 2：按 `v1` 回放上肢文件

```bash
/home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python scripts/run_decoupled_live.py \
  --adapter-version v1 \
  --upper-body-source file \
  --upper-body-file /path/to/upper.npy \
  --no-upper-body-loop
```

#### 例 3：按 `v2` 读取 semantic sequence

```bash
/home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python scripts/run_decoupled_live.py \
  --adapter-version v2 \
  --upper-body-file /path/to/semantic_upper.npy \
  --navigate-cmd 0,0,0 \
  --base-height-command 0.74
```

## 8. 一个最实用的速查表

如果你只是想知道“每个 live 脚本到底能改什么”，可以直接看这张表：

| 脚本 | 可传参数 |
| --- | --- |
| `run_bfm_tracking_live.py` | `--xml-source`、`--passive-source`、`--ctx-file` |
| `run_bfm_goal_live.py` | `--xml-source`、`--passive-source`、`--goal-name`、`--goal-index`、`--list-goals`、`--cycle-goals-every`、`--init-steps` |
| `run_sonic_live.py` | `--xml-source`、`--passive-source`、`--token-source`、`--token-file`、`--reference-motion-dir`、`--unified-trajectory-file`、`--encoder-mode-id`、`--init-steps` |
| `run_sonic_tracking_live.py` | 同 `run_sonic_live.py` |
| `run_twist_live.py` | `--xml-source`、`--passive-source`、`--mimic-source`、`--mimic-file`、`--unified-trajectory-file`、`--mimic-loop/--no-mimic-loop`、`--device`、`--init-steps` |
| `run_decoupled_live.py` | `--adapter-version`、`--xml-source`、`--passive-source`、`--upper-body-source`、`--upper-body-file`、`--upper-body-loop/--no-upper-body-loop`、`--navigate-cmd`、`--base-height-command`、`--torso-rpy-cmd`、`--init-steps` |

## 9. 建议怎么选

- 只想验证 BFM tracking pipeline：`run_bfm_tracking_live.py`
- 想看 BFM goal reaching：`run_bfm_goal_live.py`
- 想看 SONIC encoder/decoder 路径：`run_sonic_live.py`
- 想看 TWIST mimic tracking：`run_twist_live.py`
- 想做 decoupled 命令级对比：优先 `run_decoupled_live.py --adapter-version v1`
- 想看 decoupled 语义 waypoint：用 `run_decoupled_live.py --adapter-version v2`
