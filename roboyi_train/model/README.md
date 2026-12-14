# urdf2 模型交付

三种格式统一使用机器人名 `urdf2`，包含 11 个杆件和 10 个驱动关节。以下入口和配套文件按 `model` 示例组织。

## 模型入口

| 用途 | 文件 |
| --- | --- |
| URDF，网格用同目录下的相对路径 | [mujoco/meshes/urdf2.urdf](mujoco/meshes/urdf2.urdf) |
| MuJoCo 浮动基座本体 | [mujoco/urdf2.xml](mujoco/urdf2.xml) |
| MuJoCo 带地面站立场景 | [mujoco/standing_scene.xml](mujoco/standing_scene.xml) |
| Isaac Sim 浮动基座本体，默认 prim 为 `/urdf2` | [isaacsim/urdf2.usda](isaacsim/urdf2.usda) |
| Isaac Sim 带地面站立场景，机器人位于 `/World/urdf2` | [isaacsim/standing_scene.usda](isaacsim/standing_scene.usda) |

复制或分发时，请将 `mujoco/` 连同 `meshes/`、`isaacsim/` 连同 `Payload/` 一并带上。原始导出与旧入口位于同级的 `urdf2/`。

## 原包差异与对齐结果

| 检查项 | 原包 | 交付版 |
| --- | --- | --- |
| 入口与资源 | URDF 依赖 `package://`，MJCF 本体内嵌地面，USD 需选择物理变体且包内缺少带地面场景 | URDF 可用相对路径加载，本体和场景分别提供入口，USD 默认加载物理层 |
| 命名 | `left_pitch` 大小写混用，部分关节与杆件同名 | 左右统一用 `Left` / `Right`，踝关节用 `*_ankle`，杆件用 `*_link` |
| 坐标和站姿 | CAD 根坐标原点在地面附近，杆件轴不统一，CAD 零位的双足底面有倾斜差和高度差 | 根原点取两髋中点，采用右手坐标 +X 向前、+Y 向左、+Z 向上。软件零位的 11 个杆件坐标轴与基座对齐，双膝保持 CAD 零位，双足底面水平等高 |
| 惯性和驱动 | 原 URDF 的连续关节无显式限位，原 USD 的驱动、限位和过滤与 MJCF 不一致 | 使用 `urdf2` 的原始 CAD 质量、惯量和 MJCF 仿真参数，三种格式统一角度范围并记录各引擎的参数接入方式 |
| USD 层级与碰撞 | 刚体嵌套，自碰撞默认关闭 | 刚体是 `/urdf2/Geometry` 下的同级节点，启用自碰撞，沿用原 MJCF 的 18 对排除项 |

## 关节与杆件

| 左关节 | 右关节 | 左杆件 | 右杆件 |
| --- | --- | --- | --- |
| `Left_pitch` | `Right_pitch` | `Left_hip_pitch_link` | `Right_hip_pitch_link` |
| `Left_roll` | `Right_roll` | `Left_hip_roll_link` | `Right_hip_roll_link` |
| `Left_yaw` | `Right_yaw` | `Left_thigh_link` | `Right_thigh_link` |
| `Left_knee` | `Right_knee` | `Left_shank_link` | `Right_shank_link` |
| `Left_ankle` | `Right_ankle` | `Left_foot_link` | `Right_foot_link` |

躯干名为 `base_link`。软件零位换算采用 `q_CAD = q_交付 + offset`，左右髋 roll 的偏移约为 −0.020543 和 +0.020543 rad，其余偏移为 0。默认基座高度约 0.41655 m，双脚底面各留 0.5 mm 初始间隙。实际 CAD 转轴及其正方向通过坐标变换保留。11 个 STL 内容与原始文件逐字节一致，总质量为 6.779059 kg。

## 参数与碰撞

- 交付原 MJCF 的位置控制参数为 `kp=60`、`kv=2`；2026-11-30 按用户要求统一覆盖为 **`kp=100`、`kv=1`**，同步参数表、MJCF 和 USD 内置驱动。力矩限幅 ±28 N·m，被动阻尼 0.05 N·m·s/rad、关节侧附加惯量 0.01 kg·m²、干摩擦 0.01 N·m。髋 roll 的角度上下限按软件零位平移，保持原仿真角度范围。
- 原 CAD 未提供速度限值，本包沿用示例的 3 rad/s 作为仿真占位值。角度限位和速度限值均为仿真配置。Isaac Sim 的 PhysX 关节原生执行速度限制。URDF 声明速度限制并由导入器执行，MuJoCo 的原生位置执行器需由控制侧另行限制速度。
- MuJoCo 和现成 USD 均内置 18 对装配碰撞排除。独立导入 URDF 时需显式应用 [SRDF](mujoco/meshes/urdf2.srdf) 或碰撞表，并通过导入器配置 armature 和位置控制器。

配套文件记录 [命名映射](metadata/naming_map.json)、[坐标变换](metadata/coordinate_convention.json)、[站姿零位](metadata/standing_pose.json)、[质量及惯量](metadata/mass_properties.json)、[执行器参数](metadata/actuator_parameters.json) 和 [碰撞过滤](metadata/collision_filters.json)。命名表的交付入口以本目录为基准，历史来源以同级的 `urdf2/` 为基准。

## 验证结果

- 零位加 8 组非零关节姿态，检查原 CAD 与交付 URDF、MJCF 的几何变换、质心、惯量与关节轴。USD 另通过零位网格、惯量、关节框架及引用检查。SRDF、MJCF 和 USD 的 18 对排除项一致。
- MuJoCo 3.12.0，2 ms 步长自由站立 8 秒，双脚接地，最大躯干倾角约 0.90°，无数值警告。
- Isaac Sim 6.2.0（PhysX CPU），2 ms 步长自由站立 8 秒、5 ms 步长自由站立 2 秒，双脚接地，最大躯干倾角分别约 0.02° 和 0.04°。10 个关节的角度范围、速度、力矩、增益、阻尼、干摩擦和附加惯量均通过运行时读回。
- MuJoCo 和 Isaac Sim 的无地面本体入口均通过自由落体验证。验证覆盖本包的模型加载和仿真站立。

## 本工作区训练接入（2026-11-30）

已接入 `Roboyi-Flat`。加载 `isaacsim/urdf2.usda`，配套 JSON 从 `metadata/` 读取，
直接采用 CAD 质量和惯量，不额外缩放。默认日志目录保留 `logs/rsl_rl/roboyi_flat/`，
运行名为 `urdf2_walk`。训练和 sim2sim 的 kp 基准 100、kd 固定 1；kp ±10% 随机化保留。
sim2sim 不启用执行器延迟和周期性推扰，其他噪声与随机化沿用已接入的保存配置。

已完成 64 环境、3 轮 GPU PPO 短跑，16 环境 / 128 控制步运行检查，
并核对逐杆件质量、惯量特征值、关节限位、PD、干摩擦和被动阻尼。
奖励、MuJoCo 策略推理与随机扰动检查均通过；详细记录见 `outputs/urdf2_training_verification/`。
这只验证训练链路，不代表步态已经收敛。启动方式见[使用指南](../README.md#训练与续训)。
