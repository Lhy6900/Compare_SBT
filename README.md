# compare_SBT

用于统一比较 `decoupled / sonic / bfm / twist` 在同一 MuJoCo plant 下的 tracking 能力。  
当前代码框架对齐 `unisim.md` 的“冻结基线 + 统一轨迹 + 独立 benchmark 入口”思路。

## 1. 这次整理后的变化

- 已删除验证/烟测脚本：
  - `scripts/smoke_plant.py`
  - `scripts/run_bfm_tracking_smoke.py`
  - `scripts/run_bfm_goal_smoke.py`
  - `scripts/run_twist_smoke.py`
  - `scripts/run_decoupled_smoke.py`
- 新增统一运行配置：
  - Python: `compare_sbt/runtime_config.py`
  - Bash: `scripts/common_defaults.sh`

## 2. 配置单一真源（建议先看）

### 2.1 冻结框架路径与模型资产

文件：`compare_sbt/baseline.py`

- 这里保存绝对路径基线（BFM/SONIC/TWIST/decoupled 等）
- 对应 `unisim.md` 的“冻结基线”要求

### 2.2 统一运行时默认参数

文件：`compare_sbt/runtime_config.py`

- 集中管理：
  - `xml_source / passive_source` choices 与默认值
  - live/benchmark 默认 `init_steps`
  - benchmark 默认视频参数、失败判据
  - decoupled v2 demo 默认参数
  - batch 常用默认 motion 列表
- 各 Python 入口脚本已改为读取这里，避免默认值散落在多个脚本里

### 2.3 Bash 公共默认参数

文件：`scripts/common_defaults.sh`

- `run_tracking_benchmark_batch.sh` 与 `run_selected_lafan_tracking_benchmark.sh`
  统一从这里读取默认 venv/python/lafan/log 路径和默认 motion 集

## 3. 运行前置

```bash
cd /home/ubuntu/unitracker/compare_SBT
VENV_PY=/home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python
```

建议统一使用这个 venv（系统 python 常缺 `mujoco`）。

## 4. Live 脚本用法（run_*_live）

### 4.1 `run_bfm_tracking_live.py`

作用：跑 BFM tracking adapter（支持直接吃 unified trajectory）。

```bash
$VENV_PY scripts/run_bfm_tracking_live.py
```

常用参数：

- `--xml-source {sonic,bfm}`
- `--passive-source {original,sonic,bfm}`
- `--ctx-file /path/to/tracking_ctx.pkl`
- `--unified-trajectory-file /path/to/motion_unified.npz`
- `--bfm-latent-window N`
- `--bfm-latent-gamma X`
- `--init-steps N`

约束：

- `--ctx-file` 与 `--unified-trajectory-file` 不能同时传

### 4.2 `run_bfm_goal_live.py`

作用：跑 BFM goal-reaching adapter。

```bash
$VENV_PY scripts/run_bfm_goal_live.py
```

常用参数：

- `--goal-name NAME` 或 `--goal-index N`（二选一）
- `--list-goals`
- `--cycle-goals-every N`
- `--init-steps N`
- 以及通用 `--xml-source / --passive-source`

### 4.3 `run_sonic_live.py`

作用：跑 SONIC decoder/encoder adapter。

```bash
$VENV_PY scripts/run_sonic_live.py
```

常用参数：

- `--token-source {zero,fixed,external,encoder}`（默认 `encoder`）
- `--token-file /path/to/token.npy`
- `--reference-motion-dir /path/to/ref_dir`
- `--unified-trajectory-file /path/to/motion_unified.npz`
- `--encoder-mode-id N`
- `--init-steps N`

约束：

- `--unified-trajectory-file` 与 `--reference-motion-dir` 不能同时传

### 4.4 `run_sonic_tracking_live.py`

作用：`run_sonic_live.py` 的等价入口（直接复用其 `main()`）。

```bash
$VENV_PY scripts/run_sonic_tracking_live.py --token-source encoder
```

### 4.5 `run_twist_live.py`

作用：跑 TWIST tracker。

```bash
$VENV_PY scripts/run_twist_live.py
```

常用参数：

- `--mimic-source {default,file}`
- `--mimic-file /path/to/mimic.npy`
- `--unified-trajectory-file /path/to/motion_unified.npz`
- `--mimic-loop / --no-mimic-loop`
- `--device {cpu,cuda,...}`
- `--init-steps N`

约束：

- `--mimic-source file/--mimic-file` 与 `--unified-trajectory-file` 互斥

### 4.6 `run_decoupled_live.py`

作用：跑 decoupled adapter（`v1` + `v2`）。

```bash
$VENV_PY scripts/run_decoupled_live.py
```

常用参数：

- `--adapter-version {v1,v2}`
- `--upper-body-source {default,file}`
- `--upper-body-file /path/to/upper.npy`
- `--unified-trajectory-file /path/to/motion_unified.npz`（当前要求 `v2`）
- `--navigate-cmd vx,vy,wz`
- `--base-height-command H`
- `--torso-rpy-cmd r,p,y`
- `--upper-body-loop / --no-upper-body-loop`
- `--init-steps N`

约束：

- `--unified-trajectory-file` 目前仅支持 `v2`
- `--unified-trajectory-file` 不能与 `--upper-body-file` / `--upper-body-source file` 同时传

## 5. Benchmark 主入口（run_tracking_benchmark.py）

作用：对单条 unified trajectory 跑单策略 benchmark，输出日志、指标和视频。

```bash
$VENV_PY scripts/run_tracking_benchmark.py \
  --policy sonic \
  --unified-trajectory-file /tmp/walk3_subject4_unified.npz \
  --output-dir /tmp/bench_walk3_sonic \
  --record-mp4
```

关键参数：

- `--policy {twist,sonic,bfm_tracking,decoupled}`
- `--unified-trajectory-file PATH`（必填）
- `--ctx-file PATH`（仅 `bfm_tracking` 可用）
- `--xml-source / --passive-source`
- `--init-steps`、`--max-steps`
- `--reset-on-failure / --no-reset-on-failure`
- `--failure-root-z-threshold-m`、`--failure-streak-steps`
- `--record-mp4`
- `--record-reference-mp4 / --no-record-reference-mp4`
- `--record-compare-mp4 / --no-record-compare-mp4`
- `--video-width`、`--video-height`、`--video-fps`

默认输出文件（`--output-dir` 下）：

- `step_log.npz`
- `summary.json`
- `summary.csv`
- `tracking.mp4`（启用录制时）
- `reference.mp4`（启用参考录制时）
- `compare.mp4`（启用对比录制且两路视频存在时）
- `tracking_ctx.pkl`（`bfm_tracking` 且需要在线编译时）

## 6. 批量脚本（bash）

### 6.1 `run_tracking_benchmark_batch.sh`

作用：对多个 `.npz`，按 `bfm/sonic/twist/decoupled` 四策略批量跑 benchmark。

```bash
bash scripts/run_tracking_benchmark_batch.sh \
  --log-root /home/ubuntu/unitracker/compare_SBT/log \
  /tmp/walk3_subject4_unified.npz \
  /tmp/walk4_subject1_unified.npz
```

每条 motion 的输出目录：

- `<log-root>/<motion>/bfm`
- `<log-root>/<motion>/sonic`
- `<log-root>/<motion>/twist`
- `<log-root>/<motion>/decoupled`

### 6.2 `run_selected_lafan_tracking_benchmark.sh`

作用：先把 BFM lafan 数据转换成 unified trajectory，再跑上面的 batch benchmark。

```bash
bash scripts/run_selected_lafan_tracking_benchmark.sh
```

常用：

```bash
bash scripts/run_selected_lafan_tracking_benchmark.sh \
  --motion walk3_subject4 \
  --motion jumps1_subject1 \
  --max-steps 2000
```

```bash
bash scripts/run_selected_lafan_tracking_benchmark.sh \
  --no-record-mp4 \
  --force-regenerate
```

## 7. 评估与画图命令

### 7.1 重新评估某次 step_log

```bash
$VENV_PY scripts/evaluate_tracking_benchmark.py \
  --step-log-file /path/to/step_log.npz \
  --unified-trajectory-file /path/to/motion_unified.npz \
  --output-dir /path/to/output_dir
```

### 7.2 生成报告图

```bash
$VENV_PY plot/make_tracking_report.py
```

可选指定输入/输出目录：

```bash
$VENV_PY plot/make_tracking_report.py \
  --log-dir /home/ubuntu/unitracker/compare_SBT/log \
  --output-dir /home/ubuntu/unitracker/compare_SBT/plot
```

输出：

- `tracking_report_overview.svg`
- `tracking_report_heatmap.svg`
- `tracking_report_key_metrics.svg`
- `pro_motions_small_multiples.svg`
- `pro_strategies_radar_parallel.svg`
- `tracking_report.svg`（overview 别名）
- `tracking_report_scores.csv`

## 8. 常用辅助脚本

### 8.1 LaFan 转 UnifiedTrajectory

```bash
$VENV_PY scripts/convert_bfm_lafan_to_unified_trajectory.py \
  --lafan-path /home/ubuntu/unitracker/bfm/BFM-Zero/humanoidverse/data/lafan_29dof.pkl \
  --motion-name walk3_subject4 \
  --output /tmp/walk3_subject4_unified.npz
```

### 8.2 UnifiedTrajectory 转 BFM tracking ctx.pkl

```bash
$VENV_PY scripts/compile_bfm_tracking_ctx_from_unified_trajectory.py \
  --unified-trajectory-file /tmp/walk3_subject4_unified.npz \
  --output /tmp/walk3_subject4_ctx.pkl
```

## 9. 推荐工作流

1. 先准备统一轨迹（`convert_bfm_lafan_to_unified_trajectory.py`）。
2. 用 `run_tracking_benchmark.py` 先跑单策略确认链路。
3. 用 `run_tracking_benchmark_batch.sh` 或 `run_selected_lafan_tracking_benchmark.sh` 批量跑全策略。
4. 最后用 `plot/make_tracking_report.py` 产出对比图。
