"""Roboyi forward, lateral, turning and standing AMP with balanced CMU demonstrations."""

import json
from collections import Counter
from pathlib import Path

from isaaclab.utils import configclass

from robolab import ROBOLAB_ROOT_DIR
from robolab.tasks.manager_based.amp.agents.rpo_amp_agent_cfg import RslRlOnPolicyRunnerAmpCfg
from robolab.tasks.manager_based.amp.managers import MotionDataTermCfg

from .roboyi_env_cfg import FEET, KNEES, RoboyiFlatEnvCfg

MOTION_DIRECTORY = Path(ROBOLAB_ROOT_DIR) / "data/motions/roboyi_locomotion"
MOTION_MANIFEST = json.loads((MOTION_DIRECTORY / "manifest.json").read_text())["clips"]


# Balance behavior families instead of letting the number of mirrored walking
# files determine how often lateral motion, turning and standing are sampled.
def motion_family(category):
    return {
        "slow_walk": "walk",
        "veer_left": "turn",
        "veer_right": "turn",
        "turn_left": "turn",
        "turn_right": "turn",
    }.get(category, category)


FAMILY_COUNTS = Counter(motion_family(clip["category"]) for clip in MOTION_MANIFEST.values())
FAMILY_WEIGHTS = {"walk": 4.0, "turn": 2.0, "sideways": 2.0, "walk_stop": 1.0, "stand": 1.0}


@configclass
class RoboyiAmpEnvCfg(RoboyiFlatEnvCfg):
    motion_data: MotionDataTermCfg = MotionDataTermCfg(
        motion_data_dir=str(MOTION_DIRECTORY),
        motion_data_weights={
            name: FAMILY_WEIGHTS[motion_family(clip["category"])]
            / FAMILY_COUNTS[motion_family(clip["category"])]
            for name, clip in MOTION_MANIFEST.items()
        },
        joint_names=[
            f"{side}_{joint}"
            for joint in ("pitch", "roll", "yaw", "knee", "ankle")
            for side in ("Left", "Right")
        ],
        key_body_names=FEET + KNEES,
    )

    def __post_init__(self):
        super().__post_init__()
        self.commands.ranges.lin_vel_x = (0.0, 0.4)
        self.commands.ranges.lin_vel_y = (-0.2, 0.2)
        self.commands.ranges.ang_vel_z = (-0.5, 0.5)
        self.commands.ranges.heading = None
        self.commands.heading_command = False
        self.commands.rel_heading_envs = 0.0
        self.commands.rel_standing_envs = 0.1
        self.commands.debug_vis = False
        # With action clipping at 3, the policy can reach the full knee flexion range.
        self.robot.action_scale = 0.5
        self.reward.track_lin_vel_xy_exp.params["std"] = 0.12
        # Reference data supplies the step width, swing timing and clearance.
        self.reward.feet_distance.weight = 0.0
        self.reward.feet_air_time.weight = 0.0
        self.reward.feet_height.weight = 0.0


@configclass
class RoboyiAmpAgentCfg(RslRlOnPolicyRunnerAmpCfg):
    experiment_name = "roboyi_amp"
    save_interval = 500
    run_name = "urdf2_locomotion"
    wandb_project = "roboyi_amp"
    logger = "tensorboard"
    clip_actions = 3.0

    def __post_init__(self):
        self.policy.init_noise_std = 0.5
        self.algorithm.symmetry_cfg = None
