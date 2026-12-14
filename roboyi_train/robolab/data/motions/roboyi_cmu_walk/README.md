# Roboyi 真人慢走参考动作

三段平地直行来自动捕演员 CMU Subject 35，已经重定向至当前 CAD 模型 `urdf2`。每个 PKL 是一段独立的运动学示范，按 50 Hz 采样，首尾使用 CLAMP。动作包含支撑交换与连续前移，适合用来定义低速前走风格。来源为 [CMU Graphics Lab Motion Capture Database](https://mocap.cs.cmu.edu/)，数据采集受 NSF EIA-0196217 资助。

| 文件 | 原始帧（含首尾，120 Hz） | 参考时长 | 向前位移 | 平均前进速度 |
|---|---|---:|---:|---:|
| cmu_35_01.pkl | 13–298 | 6.84 s | 1.019 m | 0.149 m/s |
| cmu_35_02.pkl | 59–346 | 6.84 s | 1.001 m | 0.146 m/s |
| cmu_35_03.pkl | 57–407 | 9.10 s | 1.219 m | 0.134 m/s |

## 接入 AMP

将 `motion_data_dir` 指向本目录，`motion_data_weights` 可从三个等权片段开始，键名为文件名去掉 .pkl。机器人侧的判别器和示范侧须使用同样的关键刚体及顺序。Roboyi 训练任务已注册为 `Roboyi-AMP`，具体命令见[训练和回放说明](../../../../README.md#训练与续训)。

| 字段 | 形状或单位 |
|---|---|
| root_pos | N × 3，机身在世界坐标的位置，米，+X 向前、+Y 向左、+Z 向上 |
| root_rot | N × 4，机身在世界坐标的单位四元数，wxyz |
| dof_pos | N × 10，弧度，顺序与文件中的 joint_names 一致 |
| key_body_pos | N × 4 × 3，世界坐标中的刚体原点，米 |
| key_body_names | Left_foot_link、Right_foot_link、Left_shank_link、Right_shank_link |
| fps、loop_mode | 50、0 |

踝关节处的足部刚体原点与足底接触点有高度差。滑移和净空检查使用 MJCF 实际碰撞网格。

## 动作取舍与验证

从真人骨架计算髋、膝、踝、前脚掌和脚尖的三维位置，以低速足部标志点估计支撑时段。按腿长缩放水平轨迹，再将步幅乘以 0.74，并按 Roboyi 的宽髋调整落脚宽度。支撑时固定足底目标，摆动时保留真人抬腿变化。通过十关节逆运动学求解，再按各段的关节速度调整播放时间。当前模型的 3 rad/s 是仿真配置值，三段参考的持续时间是对应真人片段的 2.86–3.12 倍。对照视频中两侧按同一动作相位播放。

逐帧 MuJoCo 运动学复核覆盖 1142 帧。四个刚体的最大坐标复算误差小于 0.000001 m，所有关节在限位内，最大关节速度为 2.88 rad/s。各段支撑期接触点水平速度的第 95 百分位为 2.8–3.2 mm/s，最高瞬时值为 22.9 mm/s。支撑由真人运动学估计，滑移取前后帧同一足底材料点的位移。每帧的机身高度已按最低碰撞点对地校正。详见本目录的 metrics.json。现有 Isaac Lab AMP 动作加载器已实际读取三段示范并在每段 51 个时刻完成插值。验证范围是运动学参考与加载接口，动力学平衡和策略行走效果需通过后续训练评估。

## 复现

在已有 Roboyi 工程根目录执行，输入压缩包中应有 35.asf 和 35_01.amc 至 35_03.amc。

```bash
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 ./scripts/python.sh \
  scripts/retarget_roboyi_cmu.py /mnt/data/CMU_subject35_walk.zip \
  --preview videos/Roboyi_CMU_walk.mp4
```
