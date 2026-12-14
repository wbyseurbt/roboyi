"""PPO settings for roboyi; no RPO 23-joint mirror map is used."""

from isaaclab.utils import configclass
from robolab.utils.roboyi_model import ROBOYI_ROBOT_NAME

from .rpo_agent_cfg import RPOFlatAgentCfg


@configclass
class RoboyiFlatAgentCfg(RPOFlatAgentCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "roboyi_flat"
        self.wandb_project = "roboyi_urdf1_flat"
        self.logger = "tensorboard"
        self.run_name = f"{ROBOYI_ROBOT_NAME}_walk"
        self.max_iterations = 7001
        self.save_interval = 500
        self.policy.init_noise_std = 0.5
        self.clip_actions = 3.0
        self.algorithm.symmetry_cfg = None
