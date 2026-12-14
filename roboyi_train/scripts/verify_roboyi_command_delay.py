"""Verify replay omits actuator delay even when its training config has delay."""

import argparse
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("roboyi_no_delay", ROOT / "robolab/scripts/mujoco/sim2sim_roboyi.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ZeroPolicy(torch.nn.Module):
    def forward(self, obs):
        return torch.zeros((obs.shape[0], 10))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/urdf1_disturbance_verification/no_delay.json"))
    args = parser.parse_args()
    env, agent = module.load_config(args.config_dir)
    cases = []
    for configured_lag in (0, 1, 2):
        for dt in (.001, .002):
            cfg = deepcopy(env)
            cfg["scene_context"]["robot"]["actuators"]["legs"].update(min_delay=configured_lag, max_delay=configured_lag)
            sim = module.RoboyiSim(mujoco, ROOT / "model/mujoco/standing_scene.xml", cfg, agent, ZeroPolicy(),
                                   physics_dt=dt, training_disturbances=False)
            for step in range(8):
                target = .03 if step % 2 else -.03
                sim.target[:] = target
                expected = np.clip(sim.kp * (sim.target - sim.data.qpos[sim.qadr])
                                   + sim.kd * (sim.dq0 - sim.data.qvel[sim.vadr]), -sim.effort, sim.effort)
                sim.physics_step()
                np.testing.assert_allclose(sim.applied_target, target)
                np.testing.assert_allclose(sim.data.actuator_force[sim.aids], expected, atol=1e-10)
                assert sim.command_delay_steps == 0 and sim.command_delay_seconds == 0
            sim.reset()
            assert sim.command_delay_steps == 0
            cases.append({"saved_training_delay_steps": configured_lag, "physics_dt": dt, "effective_replay_delay_s": 0})
    result = {"passed": True, "cases": cases}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print("REPLAY_NO_DELAY_VERIFIED", json.dumps(result))


if __name__ == "__main__":
    main()
