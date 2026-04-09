# UnifiedTrajectory Spec

`UnifiedTrajectory` 是 `compare_SBT` 内部拟采用的上游 full-state 轨迹格式。

目标：

- 作为 `compare_SBT` 内部的统一轨迹真源
- 信息量覆盖 `TWIST`、`SONIC`、`BFM tracking`
- 不直接绑定某一家的 runtime 输入格式

当前 Python 参考实现位于：

- [compare_sbt/unified_trajectory.py](/home/ubuntu/unitracker/compare_SBT/compare_sbt/unified_trajectory.py)

## 1. 设计原则

- joint 顺序固定为 `canonical_29`
- root 四元数统一为 `wxyz`
- body 轨迹使用世界系
- 该格式是 full-state schema，不是 minimal schema
- 对 `BFM tracking` 而言，`body_*` 字段是主链必需信息

## 2. 必需字段

| 字段 | 形状 | 说明 |
| --- | --- | --- |
| `schema_version` | 标量字符串 | 当前版本：`unified_trajectory.v1` |
| `source_name` | 标量字符串 | 来源标识，例如 `bfm_lafan_29dof` |
| `motion_name` | 标量字符串 | motion 名称 |
| `fps` | 标量浮点 | 帧率 |
| `time_s` | `[T]` | 时间戳 |
| `joint_names_canonical` | `[29]` | joint 名称，固定为 `canonical_29` |
| `joint_pos_canonical` | `[T, 29]` | canonical 顺序关节角 |
| `joint_vel_canonical` | `[T, 29]` | canonical 顺序关节速度 |
| `root_pos_xyz` | `[T, 3]` | root 世界位置 |
| `root_quat_wxyz` | `[T, 4]` | root 世界四元数 |
| `root_lin_vel_xyz` | `[T, 3]` | root 世界线速度 |
| `root_ang_vel_xyz` | `[T, 3]` | root 世界角速度 |
| `body_names` | `[B]` | body 名字列表 |
| `body_pos_w` | `[T, B, 3]` | body 世界位置 |
| `body_quat_wxyz` | `[T, B, 4]` | body 世界四元数 |
| `body_lin_vel_w` | `[T, B, 3]` | body 世界线速度 |
| `body_ang_vel_w` | `[T, B, 3]` | body 世界角速度 |

## 3. 可选字段

| 字段 | 形状 | 说明 |
| --- | --- | --- |
| `pose_aa` | `[T, J_or_B, 3]` | 若需要保留 `BFM-Zero` 的上游 axis-angle 姿态表示，可选保存 |
| `root_trans_offset` | `[T, 3]` | 若需要与 `BFM-Zero` 源 motion data 保持可追溯关系，可选保存 |
| `smpl_joints` | `[T, N, 3]` | 当前主链通常不用，但可作为附加人体语义信息保留 |

## 4. 当前文件格式草案

建议落盘格式：

- 单文件 `.npz`
- `np.savez_compressed(...)`

当前键如下：

| NPZ Key | 类型 |
| --- | --- |
| `metadata_json` | JSON 字符串，存 `schema_version/source_name/motion_name/fps` |
| `time_s` | 浮点数组 |
| `joint_names_canonical` | 字符串数组 |
| `joint_pos_canonical` | 浮点数组 |
| `joint_vel_canonical` | 浮点数组 |
| `root_pos_xyz` | 浮点数组 |
| `root_quat_wxyz` | 浮点数组 |
| `root_lin_vel_xyz` | 浮点数组 |
| `root_ang_vel_xyz` | 浮点数组 |
| `body_names` | 字符串数组 |
| `body_pos_w` | 浮点数组 |
| `body_quat_wxyz` | 浮点数组 |
| `body_lin_vel_w` | 浮点数组 |
| `body_ang_vel_w` | 浮点数组 |
| `pose_aa` | 可选 |
| `root_trans_offset` | 可选 |
| `smpl_joints` | 可选 |

## 5. 为什么是 full-state

如果只看 `TWIST` 和 `SONIC`，一个更瘦的 schema 也许就够：

- `root + 29 joints`

但 `BFM tracking` 当前不是直接吃关节轨迹，而是吃由 full-body reference state 构造出来的 backward observation，再进一步得到 latent `ctx`。

因此：

- `UnifiedTrajectory` 如果要真的服务三家
- 就不能只做 minimal schema
- 必须直接覆盖 full-body state

## 6. 当前建议的使用方式

推荐链路：

```text
BFM-Zero motion data (lafan_29dof.pkl)
  -> importer / FK reconstruction
  -> UnifiedTrajectory
  -> TWIST mimic sequence
  -> SONIC reference clip
  -> BFM tracking ctx
```

其中：

- `BFM-Zero motion data` 更适合作为高信息量的 donor
- `UnifiedTrajectory` 更适合作为 `compare_SBT` 内部稳定的 source of truth

## 7. Python API 草案

当前实现提供：

- `UnifiedTrajectory.validate()`
- `UnifiedTrajectory.to_npz_dict()`
- `UnifiedTrajectory.save_npz(path)`
- `UnifiedTrajectory.load_npz(path)`
- `list_bfm_lafan_motion_names(path)`
- `import_bfm_lafan_motion_to_unified_trajectory(...)`

可直接通过：

```python
from compare_sbt import UnifiedTrajectory
```

导入。

## 8. Adapter Migration Plan

下面这份计划描述的是，如何把 `UnifiedTrajectory` 真正接到三家 adapter 上，并逐步替换掉当前“以 SONIC reference dir 充当统一源”的过渡做法。

### 8.1 `TWIST`

目标链路：

```text
UnifiedTrajectory
  -> build_twist_mimic_sequence(...)
  -> TwistAdapter
```

当前状态：

- 已完成 `UnifiedTrajectory -> TWIST mimic_obs [T, 33]`
- `run_twist_smoke.py` / `run_twist_live.py` 已支持 `--unified-trajectory-file`

后续收尾：

1. 保留 `--mimic-file` 作为显式兼容输入
2. 后续如果需要，再增加一个离线导出脚本：
   - `UnifiedTrajectory -> TWIST mimic .npy/.csv`

### 8.2 `SONIC`

目标链路：

```text
UnifiedTrajectory
  -> export/reference clip view
  -> SonicAdapter
```

建议步骤：

1. 给 `SonicAdapter` 增加一种新的 reference 源：
   - 直接接受 `UnifiedTrajectory`
   - 或接受从 `UnifiedTrajectory` 导出的临时 reference clip
2. 给：
   - `run_sonic_smoke.py`
   - `run_sonic_live.py`
   增加 `--unified-trajectory-file`
3. 兼容保留旧的 `--reference-motion-dir`
4. 等 UnifiedTrajectory 主链稳定后，再把当前 `reference_motion.py` 里的 SONIC reference loader 明确降级为 adapter-specific input，而不是“统一源”

### 8.3 `BFM tracking`

目标链路：

```text
UnifiedTrajectory
  -> build_backward_observation(...)
  -> tracking_inference / project_z
  -> ctx.pkl
  -> BFMTrackingAdapter
```

建议步骤：

1. 新增 `UnifiedTrajectory -> BFM backward observation` builder
2. 新增离线编译脚本：
   - `compile_bfm_tracking_ctx_from_unified_trajectory.py`
3. 给：
   - `run_bfm_tracking_smoke.py`
   - `run_bfm_tracking_live.py`
   增加 `--ctx-file`
4. 后续再考虑是否一步到位支持：
   - `--unified-trajectory-file`
   脚本内部自动先编译 ctx 再运行

### 8.4 当前可以删掉什么，什么时候删

当前不建议立刻删掉旧代码，因为：

- `TWIST` 和 `SONIC` 虽然已经能互通
- 但它们还没正式切到 `UnifiedTrajectory` 作 source of truth

更合理的删除顺序是：

1. 先完成 `TWIST -> UnifiedTrajectory`
2. 再完成 `SONIC -> UnifiedTrajectory`
3. 最后补 `BFM tracking -> UnifiedTrajectory`
4. 三家都跑通后，再删除：
   - 把 `SONIC reference dir` 当统一源的中间层代码
   - 当前仅服务过渡路径的 helper

在那之前，旧代码更适合作为：

- 兼容层
- 对照实现
- 验证基线
