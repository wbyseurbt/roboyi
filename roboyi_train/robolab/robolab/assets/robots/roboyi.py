"""The current CAD robot, loaded without additional mass scaling."""

import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg
from isaaclab.assets import ArticulationCfg


from robolab.utils.roboyi_model import (  # Re-export the existing asset interface.
    ROBOYI_MODEL_DIR, ROBOYI_MOTOR_PARAMETERS, ROBOYI_STANDING_POSE,
    ROBOYI_MASS_PROPERTIES, ROBOYI_JOINT_NAMES, ROBOYI_FOOT_HEIGHT,
    ROBOYI_TOTAL_MASS_KG, ROBOYI_USD_PATH,
)

ROBOYI_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(ROBOYI_USD_PATH),
        activate_contact_sensors=True,
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_depenetration_velocity=1.0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, ROBOYI_STANDING_POSE["default_spawn_height_m"]),
        # JSON zero angles can be integers; Isaac Lab assigns these into a
        # float tensor and requires matching dtypes.
        joint_pos={name: float(value) for name, value in
                   ROBOYI_STANDING_POSE["new_zero_joint_positions_rad"].items()},
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": DelayedPDActuatorCfg(
            joint_names_expr=ROBOYI_JOINT_NAMES,
            effort_limit=ROBOYI_MOTOR_PARAMETERS["joint_effort_limit_Nm"],
            effort_limit_sim=ROBOYI_MOTOR_PARAMETERS["joint_effort_limit_Nm"],
            velocity_limit_sim=ROBOYI_MOTOR_PARAMETERS["joint_velocity_limit_rad_s"],
            stiffness=ROBOYI_MOTOR_PARAMETERS["kp_Nm_per_rad"],
            damping=ROBOYI_MOTOR_PARAMETERS["kv_Nm_s_per_rad"],
            armature=ROBOYI_MOTOR_PARAMETERS["joint_reflected_armature_kg_m2"],
            friction=ROBOYI_MOTOR_PARAMETERS.get("joint_dry_friction_Nm", 0.0),
            dynamic_friction=ROBOYI_MOTOR_PARAMETERS.get("joint_dry_friction_Nm", 0.0),
            viscous_friction=ROBOYI_MOTOR_PARAMETERS["passive_damping_Nm_s_per_rad"],
            # Match the RPO command-delay randomization: 0/1/2 physics steps.
            # With the task's 5 ms physics step this is 0/5/10 ms, sampled per reset.
            min_delay=0,
            max_delay=2,
        ),
    },
)
