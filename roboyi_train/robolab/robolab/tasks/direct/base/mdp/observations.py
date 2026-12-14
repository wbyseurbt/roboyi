"""Observation helpers shared with the standing reward."""

import torch

from robolab.utils.command_thresholds import ZERO_COMMAND_THRESHOLD


def stand_still_mask(env) -> torch.Tensor:
    """Select near-zero commands regardless of measured robot motion."""
    command = env.command_generator.command
    command_size = command[:, :2].norm(dim=1) + command[:, 2].abs()
    return command_size <= ZERO_COMMAND_THRESHOLD
