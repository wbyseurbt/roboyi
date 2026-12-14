"""Timed velocity commands for reproducible policy demonstrations."""

from robolab.utils.command_profile import CommandProfile


def apply_profile_command(base, observations, segment):
    """Refresh the external command in the newest policy frame without advancing history."""
    command = base.command_generator.command
    for index, key in enumerate(("vx", "vy", "wz")):
        command[:, index] = float(segment.get(key, 0.0))
    # Keyboard-like changes happen between environment steps. Make the new command
    # visible immediately, preserving the older observation frames as recorded.
    histories = {
        "policy": base.cfg.robot.actor_obs_history_length,
        "critic": base.cfg.robot.critic_obs_history_length,
    }
    for key, history in histories.items():
        frame_size = observations[key].shape[-1] // history
        latest = observations[key][:, -frame_size:]
        latest[:, 6:9] = command * base.obs_scales.commands
        if base.cfg.robot.observe_stand_still:
            from robolab.tasks.direct.base.mdp.observations import stand_still_mask

            latest[:, 39] = stand_still_mask(base).to(latest.dtype)
