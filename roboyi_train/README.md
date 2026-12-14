# Roboyi 训练与回放使用指南

[环境](#环境) · [训练与续训](#训练与续训) · [Isaac Lab Play](#isaac-lab-play) · [MuJoCo Sim2Sim](#mujoco-sim2sim) · [录视频](#录视频) · [验证脚本](#验证脚本) · [踩坑与排查](TROUBLESHOOTING.md)

| 任务 | 用途 | 训练日志 |
| --- | --- | --- |
| `Roboyi-Flat` | 自研 10 关节 `urdf2`，平地速度跟踪 PPO | `logs/rsl_rl/roboyi_flat/` |
| `Roboyi-AMP` | 同一模型，使用 CMU 真人动作训练 AMP | `logs/rsl_rl/roboyi_amp/` |
| `RPO-Flat` / `RPO-Rough` | 原 RoboParty 23 关节机器人，分别用于基础速度跟踪和复杂地形 | `logs/rsl_rl/rpo_flat/` / `logs/rsl_rl/rpo_rough/` |

## 环境

从仓库根目录进入训练目录后执行以下命令。本机使用 Isaac Sim 5.1、Python 3.11 和仓库内 RSL-RL 3.3.0。首次安装或重建时运行 `setup_env.sh`，仿真器默认位于 `/isaac-sim`，其他安装路径可用 `ISAACSIM_ROOT_PATH` 指定。[依赖约束](constraints-isaacsim51.txt)

```bash
cd roboyi_train
./scripts/setup_env.sh
./scripts/python.sh robolab/scripts/tools/list_envs.py
```

日常用 `./scripts/python.sh` 启动。它会配置 Isaac Sim 动态库，并优先加载仓库源码和项目 `.venv`。独立跑 MuJoCo 可使用 Python 3.11、PyTorch、NumPy、PyYAML 和 MuJoCo 3.3.3。加载训练 checkpoint 还需本仓库 RSL-RL，键盘窗口需 `mujoco-python-viewer`，录像需 `imageio` 和 `imageio-ffmpeg`。

## 训练与续训

先用 64 个环境跑 3 轮验证启动、更新和保存。AMP 可用 `--task Roboyi-AMP` 做同样的短跑。

```bash
./scripts/python.sh robolab/scripts/rsl_rl/train.py \
  --task Roboyi-Flat --headless --logger tensorboard \
  --num_envs 64 --max_iterations 3 --seed 42 --run_name urdf2_smoke
```

正式训练从头启动。以下并行数和轮数可按显存和训练预算调整。两种 Roboyi 配置默认每 500 轮保存一次，正常结束会保存最终权重。每次运行的 `params/` 保存该轮训练的环境和策略配置。

```bash
./scripts/python.sh robolab/scripts/rsl_rl/train.py \
  --task Roboyi-Flat --headless --logger tensorboard \
  --num_envs 4096 --max_iterations 7001 --seed 42 --run_name urdf2_walk

./scripts/python.sh robolab/scripts/rsl_rl/train.py \
  --task Roboyi-AMP --headless --logger tensorboard \
  --num_envs 1024 --max_iterations 5000 --seed 42 --run_name urdf2_locomotion
```

| 当前配置 | Roboyi-Flat | Roboyi-AMP |
| --- | --- | --- |
| 前后 vx（m/s） | −0.2～0.5 | 0～0.4 |
| 横移 vy（m/s） | 0 | −0.2～0.2 |
| 转向 wz（rad/s） | −0.5～0.5 | −0.5～0.5 |
| 零指令环境比例 | 20% | 10% |
| 动作缩放 | 0.20 | 0.50 |

AMP 当前参考库有 40 个片段，包含前走、转向、侧移、减速停止和站立。需要重定向、预览或重建参考库时，按数据目录中的命令执行。[当前多方向参考库](robolab/data/motions/roboyi_locomotion/README.md) · [早期三段慢走](robolab/data/motions/roboyi_cmu_walk/README.md)

监控训练时另开终端运行 TensorBoard，浏览器访问 `http://127.0.0.1:6006`。远程使用时转发同一端口。

```bash
./scripts/python.sh -m tensorboard.main \
  --logdir logs/rsl_rl --host 127.0.0.1 --port 6006
```

续训传入原运行的**目录名**和其中的 **checkpoint 文件名**。训练会创建新目录并恢复优化器，`--max_iterations` 是这次追加的轮数。AMP 续训还会恢复判别器。

```bash
./scripts/python.sh robolab/scripts/rsl_rl/train.py \
  --task Roboyi-Flat --headless --logger tensorboard --num_envs 256 \
  --resume --load_run '<原运行目录名>' --checkpoint model_500.pt \
  --max_iterations 1000 --run_name urdf2_resume
```

## Isaac Lab Play

下面用仓库所在机器已有的 `urdf2` PPO 权重举例。换成自己的路径即可。回放 AMP 时同时将 `task` 改成 `Roboyi-AMP`，并选对应的 AMP checkpoint。后续命令共用这里定义的变量。

```bash
task=Roboyi-Flat
ckpt=logs/rsl_rl/roboyi_flat/2026-11-30_17-48-24_roboyi_walk/model_7000.pt

./scripts/python.sh robolab/scripts/rsl_rl/play.py \
  --task "$task" --checkpoint "$ckpt" --num_envs 1 --plane --follow-camera
```

Play 会向权重旁的 `exported/` 写入 `policy.pt` 和 `policy.onnx`。同目录下回放另一个 checkpoint 会更新这两个文件。窗口初始指令为零，点击视窗后可操作。绿色箭头为目标平面速度，蓝色为实测平面速度。

| 操作 | Isaac Lab Play | MuJoCo `--keyboard` |
| --- | --- | --- |
| 前进 / 后退 | W / S，每次 0.05 m/s | W / S，每次 0.05 m/s |
| 左移 / 右移 | A / D，每次 0.05 m/s | A / D，受训练配置横移范围约束 |
| 左转 / 右转 | Q / E，每次 0.05 rad/s | Q / E，每次 0.1 rad/s |
| 清零指令 | X | 空格 |
| 重置 | R | R，保留当前速度指令 |

Isaac 窗口可直接发指令。评估速度跟踪时，按 checkpoint 的训练范围选值，例如 `Roboyi-Flat` 的横移训练指令为零。

## MuJoCo Sim2Sim

Roboyi PPO 和 AMP 共用 `sim2sim_roboyi.py`，可直接加载训练权重。窗口模式加 `--keyboard`，服务器测试用 `--headless` 和固定速度。

```bash
./scripts/python.sh robolab/scripts/mujoco/sim2sim_roboyi.py \
  --checkpoint "$ckpt" --duration 60 --keyboard

./scripts/python.sh robolab/scripts/mujoco/sim2sim_roboyi.py \
  --checkpoint "$ckpt" --headless --vx 0.15 --duration 10 \
  --output-dir outputs/roboyi_mujoco_forward
```

- `--duration` 用仿真秒。无窗口默认尽快运行，可用 `--real-time` 限速。
- 默认使用 `model/mujoco/standing_scene.xml`，物理步长 1 ms，策略周期来自训练配置，当前为 20 ms。`--physics-dt` 必须整除策略周期。
- `--max-vx` 控制前进指令上限，默认 1.0 m/s。按当前训练范围评估时，Flat 用 0.5，AMP 用 0.4。横移和转向范围从该次训练的配置读取。
- 默认复用保存配置中的观测噪声、参数随机化和初始扰动。可固定 `--seed 42`，或加 `--no-training-disturbances` 做标称条件对照。两种模式下执行器目标立即生效，周期推扰关闭。用 `--kd` 可覆盖本次回放的默认 Kd=1。
- 看 `summary.json` 的运行时长、`stop_reason`、实测速度、最大倾角和限速统计。`trajectory.npz` 有逐控制步观测、动作、关节与机身状态，关节顺序见其中的 `joint_names`。

加载 Play 导出的 TorchScript 时使用 `--load-model`。标准运行目录可自动找到 `params/`，移动模型后用 `--config-dir` 指定配套目录。直接从 checkpoint 导出 TorchScript 可给 Sim2Sim 加 `--export-policy <输出路径>`。

```bash
./scripts/python.sh robolab/scripts/mujoco/sim2sim_roboyi.py \
  --load-model "$(dirname "$ckpt")/exported/policy.pt" \
  --config-dir "$(dirname "$ckpt")/params" --headless --vx 0.15 --duration 10
```

## 录视频

录制视频集中在训练目录的 `videos/` 下，Git 会忽略整个目录。历史录像按原来的 `outputs/` 或 `logs/` 路径归档。

两个引擎可使用同一份 `--command-profile` JSON。每段用递增的 `end_s` 标记结束时间，`vx`、`vy`、`wz` 是速度指令，可附 `label`。现有 `scripts/roboyi_demo_60s.json` 包含多档前走和左右转弯。AMP 慢走可用 `scripts/roboyi_amp_walk.json`，固定前进 0.15 m/s，此时将时长同步改为 500 步 / 10 秒。

### Isaac Lab 录像

```bash
./scripts/python.sh robolab/scripts/rsl_rl/play.py \
  --task "$task" --checkpoint "$ckpt" --num_envs 1 --plane --follow-camera \
  --headless --video --video_length 3000 \
  --command-profile scripts/roboyi_demo_60s.json \
  --video-output-dir videos/roboyi_record_isaac
```

`--video_length` 用控制步，50 Hz 下 3000 步对应 60 秒。录完自动退出，MP4 默认写到训练目录的 `videos/rsl_rl/<实验名>/<运行名>/play/`，可按示例改路径。传入指令表时同时写出 `commands_and_motion.csv` 和含重置次数的 `summary.json`。

### MuJoCo 录像

```bash
MUJOCO_GL=egl ./scripts/python.sh robolab/scripts/mujoco/sim2sim_roboyi.py \
  --checkpoint "$ckpt" --headless --duration 60 \
  --command-profile scripts/roboyi_demo_60s.json --velocity-arrows \
  --video videos/roboyi_record_mujoco/rl-video-step-0.mp4 \
  --output-dir videos/roboyi_record_mujoco
```

MuJoCo 的 `--video` 接收 MP4 路径。触发跌倒或终止接触时会提前收尾，先查同目录的 `summary.json`。仓库三个 `scripts/record_*60s.sh` 固定了历史权重路径，用于复现原演示。给自己的录制目录加字幕可运行 `python3 scripts/annotate_roboyi_recording.py <目录>`，需要目录中已有 `rl-video-step-0.mp4`、`summary.json` 和本机 `ffmpeg`。Isaac 使用 `commands_and_motion.csv`，MuJoCo 可用带指令表的 `trajectory.npz` 生成字幕所需的 CSV。

## 验证脚本

```bash
./scripts/python.sh scripts/verify_roboyi_runtime.py --headless --checkpoint "$ckpt"
./scripts/python.sh scripts/verify_roboyi_gait_rewards.py --headless
./scripts/python.sh scripts/verify_roboyi_zero_command.py --headless
./scripts/python.sh scripts/verify_roboyi_sim2sim.py --checkpoint "$ckpt"
./scripts/python.sh scripts/verify_roboyi_disturbances.py --config-dir "$(dirname "$ckpt")/params"
./scripts/python.sh scripts/verify_roboyi_command_delay.py --config-dir "$(dirname "$ckpt")/params"
./scripts/python.sh scripts/verify_roboyi_amp.py --headless
```

Runtime 和奖励检查使用 Flat 权重及配置。Sim2Sim 检查校验 checkpoint / TorchScript 推理、观测历史、关节映射与限位，可加 `--viewer` 做 X11 键盘回归。AMP 检查覆盖参考姿态、关键刚体、示范片段边界和重置历史。执行器和模型文件见 [模型交付说明](model/README.md)。

## 原 RoboParty 入口

`train.py` 支持 `--task RPO-Flat` 和 `RPO-Rough`，普通回放用对应任务和权重执行 `play.py`。MuJoCo 用 `sim2sim_rpo.py --load_model '<运行目录>/exported/policy.pt'`。需要按指令表录 RPO 视频时，用 `record_rpo_demo.py --checkpoint '<运行目录>/model_9000.pt' --command-profile scripts/roboyi_demo_60s.json --duration 60 --video --output-dir videos/rpo_video`。其他 RoboParty 回放入口在同一 `robolab/scripts/rsl_rl/` 目录。

| 功能 | 脚本及任务参数 |
| --- | --- |
| AMP | `play_amp.py --task RPO-AMP-Play --num_envs 1` |
| BeyondMimic | `play_bm.py --task RPO-BeyondMimic --num_envs 1` |
| Parkour | `play_parkour.py --task RPO-Parkour-Play --num_envs 1`，导出 ONNX 时加 `--exportonnx` |

GMR 重定向生成的关节顺序按 URDF/XML 排列。训练前参照 `robolab/scripts/tools/retarget/config/rpo.yaml` 配置名称映射，再运行 `robolab/scripts/tools/retarget/dataset_retarget.py`。[GMR](https://github.com/Roboparty/GMR)

项目基于 IsaacLab、RSL-RL、legged_gym、legged_lab、robot_lab 和 InstinctLab 构建。
