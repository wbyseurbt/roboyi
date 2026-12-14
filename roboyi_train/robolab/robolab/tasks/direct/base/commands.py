"""Velocity commands for manual policy playback."""

from collections.abc import Sequence

from isaaclab.envs.mdp.commands import UniformVelocityCommand


class ManualVelocityCommand(UniformVelocityCommand):
    """Keep external commands through timer expiry and environment resets.

    The inherited velocity buffer starts at zero. Keyboard updates write to
    that same buffer; resampling must not replace them with random commands.
    """

    def _resample_command(self, env_ids: Sequence[int]):
        self.is_heading_env[env_ids] = False
        self.is_standing_env[env_ids] = False
