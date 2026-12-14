# Roboyi 踩坑与排查记录

[环境与训练](#环境与训练) · [策略加载](#策略加载) · [跨仿真与录像](#跨仿真与录像) · [站立与步态](#站立与步态) · [已有验证结果](#已有验证结果) · [返回使用指南](README.md)

## 环境与训练

| 现象 | 已知原因与处理 |
| --- | --- |
| 激活 `.venv` 后仍找不到 Isaac 库，或训练导入了错误的 RSL-RL | 用 `./scripts/python.sh` 启动。Isaac Sim 自带的 RSL-RL 3.1.2 曾抢占导入顺序，项目入口将本地 3.3.0 提到前面。用下方命令检查实际来源。 |
| 找不到 `handle_deprecated_rsl_rl_cfg`，或 PPO 收到未知配置字段 | 本机 Isaac Lab 2.3.2 快照缺少新版接口。`train.py` 和 `play.py` 使用本地 `compat.py`，并按 RSL-RL 版本处理配置字段。 [兼容代码](robolab/scripts/rsl_rl/compat.py) |
| 安装大 wheel 中途截断，或 OpenCV 升级后要求 NumPy 2 | 本机安装脚本为镜像配置了代理例外，并用 `constraints-isaacsim51.txt` 固定基础依赖。从训练目录 `roboyi_train/` 运行 `./scripts/setup_env.sh`。 |
| 任务名找不到 | 用 `./scripts/python.sh robolab/scripts/tools/list_envs.py` 查实际注册名。 |
| 大量并行环境导致显存不足 | 先用 64 环境短跑，再测目标并行数。遇到 OOM 时降低 `--num_envs`。Flat 的实际默认并行数看 `scene.num_envs`，历史 YAML 里的 `scene_context.num_envs` 可能仍写 1024。 |
| Ctrl+C 后找不到最新 checkpoint，或续训编号与预期差一轮 | 中断后选择已落盘的文件。RSL-RL 从记录的编号开始计数，例如从 `model_9.pt` 续跑 2 轮，曾保存为 `model_10.pt`。续训创建新目录，保留原 run 便于核对配置。 |
| TensorBoard 页面连不上 | 启动端口、SSH 转发和浏览器端口用同一个值。若本机代理接管回环地址，将 `localhost`、`127.0.0.1` 和 `::1` 加入代理例外。 |

```bash
./scripts/python.sh -c 'import rsl_rl, importlib.metadata as m; print(m.version("rsl-rl-lib"), rsl_rl.__file__)'
```

## 策略加载

**旧权重能加载，换模型后步态变了。** 当前资产为 `urdf2`，11 个刚体、10 个关节、约 6.779059 kg，使用 CAD 质量和惯量。旧 urdf1 与 1.4 倍模型的质量、几何和零位属于各自的实验。Play 和 Sim2Sim 读取历史策略接口时仍加载当前资产。评估当前模型时选用 urdf2 上训练的权重，换模型或换 AMP 参考库时从头训练。 [模型交付说明](model/README.md)

**权重能读，观测尺寸或动作幅度不对。** 训练恢复用 `model_*.pt`，Sim2Sim 推理可用同一 checkpoint 或导出的 TorchScript。保存和搬运时把该 run 的 `params/env.yaml` 与 `params/agent.yaml` 一并带上。Flat 当前动作缩放为 0.20，AMP 为 0.50，旧运行还有 0.15 等设置。Play 缺少配套 `env.yaml` 时会警告并采用现行接口，Sim2Sim 需要能找到配套配置。历史开启 `observe_stand_still` 的策略每帧多一维，10 帧就是 400 维。 [Play 接口恢复](robolab/scripts/rsl_rl/compat.py)

### 对接观测和关节时核对这些字段

- Actor 单帧 39 维，按顺序为机身角速度 `0:3`、机身重力投影 `3:6`、速度指令 `6:9`、相对默认关节角 `9:19`、相对默认关节速度 `19:29`、上一拍动作 `29:39`。上一拍取包装器裁剪后、位置缩放前的动作。机身坐标为 +X 向前、+Y 向左、+Z 向上，直立时重力投影为 `[0, 0, -1]`。
- 10 帧按整帧由旧到新拼接，重置后用首帧填满，得到 390 维。Critic 每帧额外包含机身线速度、双脚接触和接触力、腾空时间、离地高度、关节加速度和力矩，共 74 × 10 = 740 维。运行导出策略时直接传入堆叠、裁剪后的观测，由导出模型应用已保存的归一化。
- 关节按 pitch、roll、yaw、knee、ankle 排列，每对先 Left 后 Right，例如 `Left_pitch, Right_pitch, Left_roll, Right_roll`。观测、动作和力矩按名称做映射，资产字典和 XML 各自有自己的顺序。CAD 零位的偏移和资产关节名称见模型元数据。
- 默认关节角和速度均为零。当前归一化动作先裁剪到 ±3，再乘动作缩放并加默认关节角，最后裁剪到软限位（系数 0.9）。训练物理步 5 ms，每 4 步推理一次。MuJoCo 用机身框架读取角速度，使用 `mjOBJ_XBODY` 避免取成惯性主轴框架。 [Isaac 实现](robolab/robolab/tasks/direct/base/base_env.py) · [MuJoCo 实现](robolab/scripts/mujoco/sim2sim_roboyi.py)

## 跨仿真与录像

**Isaac 里能走，MuJoCo 容易倒。** 先对齐权重、指令表、地面、初始条件、控制周期和 Kd，再用固定 seed 与 `--no-training-disturbances` 做对照。Isaac Play 默认关闭观测噪声和周期推扰，MuJoCo 默认读取保存配置中的噪声、基座和腿部质量、质心、增益、armature、接触材料及初始状态扰动。启动参数跨重置保留，初始状态每次重置重新抽样。MuJoCo 的接触材料、求解和终止接触力是对 PhysX 的近似。训练显式 PD 有 0、5 或 10 ms 的目标延迟，当前 MuJoCo 回放直接下发目标。

**力矩或关节速度与训练差异明显。** 当前模型基准 Kp=100、Kd=1，当前训练的 Kp 随机化为 ±10%，Kd 固定。MuJoCo 从保存配置读取 Kp，Kd 默认来自现行资产元数据，也可用 `--kd` 指定。训练清零 USD 的内置驱动，Sim2Sim 将 XML 执行器在内存中转为力矩模式，由代码计算显式 PD。当前资产力矩上限 ±28 N·m，仿真关节限速 ±3 rad/s。MuJoCo 用完整质量矩阵求限速冲量并重新积分位置，直接在其他工具打开 XML 时需另行实现该约束。排查时对照 `peak_pre_limit_joint_speed_rad_s`、`peak_joint_speed_rad_s` 和 `velocity_limit_active_steps`。限速冲量单独记录，电机输出看执行器力矩字段。 [执行器参数](model/metadata/actuator_parameters.json)

**横移键没反应，或指令表报超范围。** MuJoCo 按该 run 的 `vy/wz` 范围验证命令，Flat 的 `vy` 为零。旧 AMP 慢走权重也可能没有横移训练范围。MuJoCo 的 `--max-vx` 只改前进指令上限，单位 m/s。评估时同时核对 `summary.json` 的 `command_ranges` 和 `training_command_ranges`。

**脚本打印 `There was an error running python`，视频也提前结束。** MuJoCo 在倒地、终止接触或数值警告时以非零状态退出，Isaac Sim 的 Python 包装器可能只打印通用错误。先查 `summary.json` 的 `stop_reason`、`fell` 和警告计数。若日志停在 `Killed` 且缺少 summary，另查系统进程、内存和 GPU 记录。2026-12-04 的 AMP 60 秒 Isaac 录像曾被终止，现有日志未确定原因。 [对应实验](#已有验证结果)

**SSH 无桌面时跑得动，但录不出视频。** MuJoCo 纯物理测试只需 `--headless`，录像另需 EGL 和编码依赖。先用短片确认渲染再跑长片。Isaac Play 按控制步数录制，MuJoCo 按仿真秒录制。两个引擎都要检查产物和统计，Isaac 可以在重置后继续跑满，MuJoCo 遇到终止条件会收尾。普通 Isaac 窗口回放默认 40 秒回合上限，录像会延长上限以覆盖指定帧数。

**轨迹平均速度读错。** MuJoCo 的 `base_velocity` 顺序是机身坐标下的 `[wx, wy, wz, vx, vy, vz]`，前进取索引 3，`base_quat` 采用 `wxyz`。轨迹在每个控制周期开始取观测和状态，`torque` 记录该周期最后一个物理步的执行器力矩。`mean_body_velocity_after_warmup` 排除了前 20% 样本。要定位某一档速度跟踪或站停抖动，应按指令段单独统计。

## 站立与步态

**零指令时抖动，站立惩罚却几乎没触发。** 旧函数同时要求指令接近零和机身速度足够低。2026-11-21 同一历史 checkpoint 的 20 秒测试中，零指令下旧门槛仅使 Isaac 的 0/1000 步、MuJoCo 的 12/1000 步产生站立惩罚，阻断主要来自偏航角速度。现行实现移除了机身速度门槛，统一按 `norm(command_xy) + abs(command_yaw) <= 0.01` 判断，仍乘直立系数。条件调整已验证，是否减轻抖动要看重新训练后的轨迹。历史统计在 `outputs/roboyi_stand_still_20s/`，现行权重为 −0.2，位置/速度系数为 1.0/0.2。 [奖励配置](robolab/robolab/tasks/direct/base/roboyi_env_cfg.py) · [阈值](robolab/robolab/utils/command_thresholds.py)

**抬脚、着地或屈膝的奖励数值在旧实验里互相冲突。** 当前 Flat 抬脚门槛为足底离地超过 0.015 m，权重 0.4。腾空时间奖励权重 1.0，有运动指令且单脚支撑时，原始值在 0.4 秒内从 0.4 增到 0.6，超时归零。旧记录出现过 2 cm、3 cm 抬脚门槛和 0.6 秒腾空门槛。当前落地脚倾斜权重 −3，独立的摆动膝屈曲项关闭。AMP 关闭抬脚、腾空时间和步宽三项，用参考动作提供风格信号。奖励改动需在新启动的训练进程中学习。 [Flat 奖励实现](robolab/robolab/tasks/direct/base/mdp/rewards.py) · [AMP 配置](robolab/robolab/tasks/direct/base/roboyi_amp_cfg.py)

**膝盖正负方向弄反。** 两侧膝盖负角度为正常屈膝，正角度反弓，已用模型运动学核对。反弓项按 `max(q, 0)^2 / radians(10)^2` 对双膝求和，再乘权重 −5 和控制周期 0.02 秒。单膝正向 10° 每步扣 0.1，机械约束另看关节限位。历史验证在 `outputs/roboyi_gait_reward_verification/` 和 `outputs/roboyi_stance_reward_verification/`。

**AMP 能训练但步态仍贴地，或策略与示范的判别分数分离。** 判别器用 3 帧 × 41 维，包括机身重力、线速度、角速度、关节角与关节速度，以及左右脚和左右小腿相对机身的位置。示范重定向必须匹配关节与四个刚体的顺序，并在同一动作片段内堆叠历史。风格奖励与任务奖励的混合权重分别为 0.4 和 0.6。定位时结合判别分数、足底间隙和左右膝相位，视频能站住的时长只能说明这一段轨迹的稳定情况。原始动捕受腿长、踝自由度和 3 rad/s 限速影响，重定向后的参考速度可能变化。 [参考库及拒收片段说明](robolab/data/motions/roboyi_locomotion/README.md)

## 已有验证结果

以下是本机已有结果。日志目录通常由 Git 忽略，表中的路径供本机追溯。短跑用于确认训练、载入和推理链路，步态表现以各实验的指令、模型和扰动条件为准。

| 实验 | 已记录结果 | 本机记录 |
| --- | --- | --- |
| 2026-10-16 RPO-Flat PPO | 64 和 2048 环境各训练 10 轮，2048 环境续训 2 轮，单环境回放导出及 4 秒录像完成 | `logs/ppo_verification.json` |
| 2026-11-07 历史 Flat PPO | 同一旧权重在零指令下约 12.455 秒触发高度终止。0.3 m/s 指令下原实现约 16.97% 的物理步至少一关节超速。加限速后跑满 30 秒，超限为零，去掉前 20% 样本后平均前向速度约 0.152 m/s | `outputs/sim2sim_roboyi_validation/`、`outputs/sim2sim_roboyi_velocity_limit/forward_03/` |
| 2026-11-27 urdf1 / 11-30 urdf2 接入 | 两代模型均完成 PPO 短跑。urdf2 为 64 环境、3 轮，另完成 16 环境 × 128 控制步检查，以及奖励、MuJoCo 推理和扰动检查 | `outputs/urdf1_training_verification/`、`outputs/urdf2_training_verification/` |
| urdf2 Flat `model_7000.pt` | Isaac 与 MuJoCo 都跑满同一 60 秒指令表，无重置。MuJoCo 最大采样倾角约 8.68°，去掉前 20% 样本后平均前向速度约 0.110 m/s，需按段核对跟踪 | `outputs/ppo_7000_demo_60s/` |
| 早期 AMP `model_204.pt` | 固定 0.15 m/s，Isaac 跑满 10 秒、零重置，平均前向约 0.036 m/s。MuJoCo 在训练扰动 seed 42 下 0.708 秒触发倾角终止，关闭扰动后为 1.234 秒 | `outputs/roboyi_amp_verification/` |
| 扩充参考库后的 AMP | 64 环境、5 次更新的短跑通过。后续 `model_1500.pt` 固定 0.15 m/s 时两边都跑满 10 秒，MuJoCo 去掉前 20% 样本的平均前向速度约 0.220 m/s，足底间隙和判别分数仍有差异 | `outputs/roboyi_amp_locomotion_check/`、`outputs/roboyi_amp_latest_audit/` |
| 2026-12-04 AMP `model_2500.pt` 多方向演示 | MuJoCo 到 37.109 秒时在右侧移段触发倾角终止。Isaac 录像日志记录进程被杀，未得到完整 60 秒结果 | `outputs/amp_2500_demo_60s/` |
