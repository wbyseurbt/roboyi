"""Check Roboyi AMP reference features, live frames and episode boundaries in Isaac Lab."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import robolab.tasks  # noqa: F401
import torch
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry


def main():
    cfg = load_cfg_from_registry("Roboyi-AMP", "env_cfg_entry_point")
    cfg.scene.num_envs = 4
    cfg.seed = 42
    if args.device:
        cfg.sim.device = args.device
    env = gym.make("Roboyi-AMP", cfg=cfg)
    try:
        base = env.unwrapped
        obs, _ = env.reset()
        assert obs["disc"].shape == obs["disc_demo"].shape == (4, 3, 41)
        assert obs["policy"].shape == (4, 390) and obs["critic"].shape == (4, 740)
        assert base.robot.joint_names == list(cfg.motion_data.joint_names)
        # Inject one expert pose into PhysX and compare its transformed link positions
        # and orientation to the independently retargeted MuJoCo demonstration.
        motion = base.motions
        selected = torch.linspace(0, len(motion.motion_num_frames) - 1, 4, device=base.device).long()
        rows = motion.motion_start_indices[selected] + torch.minimum(
            torch.full_like(selected, 50), motion.motion_num_frames[selected] - 1
        )
        assert cfg.commands.ranges.lin_vel_x == (0.0, 0.4)
        assert cfg.commands.ranges.lin_vel_y == (-0.2, 0.2)
        assert cfg.commands.ranges.ang_vel_z == (-0.5, 0.5)
        root_pose = torch.cat(
            (motion.root_pos_w[rows] + base.scene.env_origins, motion.root_quat[rows]), dim=1
        )
        base.robot.write_root_pose_to_sim(root_pose)
        base.robot.write_joint_state_to_sim(motion.dof_pos[rows], motion.dof_vel[rows])
        base.sim.forward()
        frame = base._style_frame()
        expert = base.reference[rows]
        torch.testing.assert_close(frame[:, :3], expert[:, :3], atol=2e-5, rtol=0)
        torch.testing.assert_close(frame[:, 9:29], expert[:, 9:29], atol=2e-5, rtol=0)
        torch.testing.assert_close(frame[:, 29:], expert[:, 29:], atol=0.0001, rtol=0)
        window = base.reference.unfold(0, 3, 1).transpose(1, 2)
        valid = torch.ones(len(window), dtype=torch.bool, device=base.device)
        for start in motion.motion_start_indices[1:].tolist():
            valid[start - 2 : start] = False
        windows = window[valid]
        for demo in obs["disc_demo"]:
            assert (windows == demo).all(dim=2).all(dim=1).any()
        obs, _ = env.reset()
        actions = torch.zeros(4, 10, device=base.device)
        base.episode_length_buf[0] = base.max_episode_length - 1
        new, _, _, truncated, _ = env.step(actions)
        assert truncated[0] and torch.isfinite(new["disc"]).all()
        torch.testing.assert_close(new["disc"][:, :2], obs["disc"][:, 1:])
        reset_frame = base._style_frame()[0].clone()
        next_obs = env.step(actions)[0]
        torch.testing.assert_close(next_obs["disc"][0, :2], reset_frame.expand(2, -1))
        print(
            "PASS: actor 390, critic 740, actions 10, AMP 3x41; expert FK, clip windows and terminal history."
        )
    finally:
        env.close()


main()
app.close()
