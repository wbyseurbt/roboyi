"""Roboyi policy observations plus separate three-frame AMP discriminator inputs."""

import torch
from isaaclab.utils.math import quat_apply_inverse

from robolab.tasks.manager_based.amp.managers import MotionDataTerm

from .base_env import BaseEnv


def style_frame(quat, linear_vel_w, angular_vel_w, joint_pos, joint_vel, relative_keys_w):
    gravity = torch.zeros_like(linear_vel_w)
    gravity[:, 2] = -1.0
    local_keys = quat_apply_inverse(
        quat[:, None].expand(-1, relative_keys_w.shape[1], -1), relative_keys_w
    )
    return torch.cat(
        (
            quat_apply_inverse(quat, gravity),
            quat_apply_inverse(quat, linear_vel_w),
            quat_apply_inverse(quat, angular_vel_w),
            joint_pos,
            joint_vel,
            local_keys.flatten(1),
        ),
        dim=-1,
    )


class RoboyiAmpEnv(BaseEnv):
    history_steps = 3

    def init_buffers(self):
        super().init_buffers()
        cfg = self.cfg.motion_data
        self.style_joints = self.robot.find_joints(cfg.joint_names, preserve_order=True)[0]
        self.style_bodies = self.robot.find_bodies(cfg.key_body_names, preserve_order=True)[0]
        self.motions = MotionDataTerm(cfg, self)
        # Cache features at native sample times. Windows never bridge clips.
        if not torch.allclose(
            self.motions.motion_dt, torch.full_like(self.motions.motion_dt, self.step_dt)
        ):
            raise ValueError("Roboyi reference frames must use the policy control period")
        if torch.any(self.motions.motion_num_frames < self.history_steps):
            raise ValueError("Each Roboyi reference must have at least three frames")
        clip = self.motions
        self.reference = style_frame(
            clip.root_quat,
            clip.root_vel_w,
            clip.root_ang_vel_w,
            clip.dof_pos,
            clip.dof_vel,
            clip.key_body_pos_w - clip.root_pos_w[:, None],
        )
        self.window_offsets = torch.arange(self.history_steps, device=self.device)
        self.style_history = self.reference.new_zeros(
            self.num_envs, self.history_steps, self.reference.shape[1]
        )
        self.terminal_window = None

    def _style_frame(self, ids=slice(None)):
        robot = self.robot.data
        quat = robot.root_link_quat_w[ids]
        relative = robot.body_link_pos_w[ids][:, self.style_bodies] - robot.root_link_pos_w[ids, None]
        return style_frame(
            quat,
            robot.root_link_lin_vel_w[ids],
            robot.root_link_ang_vel_w[ids],
            robot.joint_pos[ids][:, self.style_joints],
            robot.joint_vel[ids][:, self.style_joints],
            relative,
        )

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self.style_history[env_ids] = self._style_frame(env_ids)[:, None]

    def _get_rewards(self):
        # BaseEnv calls this once after physics and before auto-reset. Keep the
        # terminal state for this transition's style reward, then seed the new history.
        self.style_history = torch.cat((self.style_history[:, 1:], self._style_frame()[:, None]), dim=1)
        self.terminal_window = self.style_history.clone()
        return super()._get_rewards()

    def _get_observations(self):
        obs = super()._get_observations()
        obs["disc"] = (
            self.style_history.clone() if self.terminal_window is None else self.terminal_window
        )
        self.terminal_window = None
        clips = self.motions.sample_motions(self.num_envs)
        counts = self.motions.motion_num_frames[clips] - self.history_steps + 1
        starts = (
            self.motions.motion_start_indices[clips]
            + (torch.rand_like(counts, dtype=torch.float) * counts).long()
        )
        obs["disc_demo"] = self.reference[starts[:, None] + self.window_offsets]
        return obs
