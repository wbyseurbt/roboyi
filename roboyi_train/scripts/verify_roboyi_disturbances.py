"""Check replay randomization ranges, lifecycle, noise, contacts and exclusions."""

import argparse
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import mujoco
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("roboyi_disturbances", ROOT / "robolab/scripts/mujoco/sim2sim_roboyi.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ZeroPolicy(torch.nn.Module):
    def forward(self, obs):
        return torch.zeros((obs.shape[0], 10))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/urdf1_disturbance_verification/checks.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    env, agent = module.load_config(args.config_dir)

    def make(config=env, **kwargs):
        return module.RoboyiSim(mujoco, ROOT / "model/mujoco/standing_scene.xml", config, agent, ZeroPolicy(), **kwargs)

    nominal = make(training_disturbances=False)
    sim = make(seed=123)
    same = make(seed=123)
    different = make(seed=124)
    original_env = deepcopy(env)
    np.testing.assert_array_equal(sim.model.body_mass, same.model.body_mass)
    np.testing.assert_array_equal(sim.data.qpos, same.data.qpos)
    assert not np.array_equal(sim.model.body_mass, different.model.body_mass)
    for seed in range(32):
        sample = make(seed=seed)
        ratio = sample.model.body_mass[1:] / nominal.model.body_mass[1:]
        for body in range(1, sample.model.nbody):
            if sample.model.body(body).name == "base_link":
                assert abs(sample.model.body_mass[body] - nominal.model.body_mass[body]) <= .2 + 1e-12
            else:
                assert .9 <= ratio[body - 1] <= 1.1
        np.testing.assert_allclose(sample.model.body_inertia[1:] / nominal.model.body_inertia[1:], ratio[:, None] * np.ones((1, 3)))
        assert (sample.kp >= 90).all() and (sample.kp <= 110).all()
        np.testing.assert_array_equal(sample.kd, nominal.kd)
        armature = sample.model.dof_armature[sample.vadr]
        assert (armature >= .008).all() and (armature <= .012).all()
        com_delta = sample.model.body_ipos[sample.body] - nominal.model.body_ipos[sample.body]
        assert (np.abs(com_delta) <= [.005, .005, .01]).all()
        assert (np.abs(sample.data.qpos[sample.qadr] - sample.q0) <= .05).all()
        mats = np.array(list(sample.disturbances.startup_samples["materials"].values()))
        assert ((mats[:, 0] >= .3) & (mats[:, 0] <= 1.6)).all()
        assert ((mats[:, 1] >= .3) & (mats[:, 1] <= 1.2) & (mats[:, 1] <= mats[:, 0])).all()
        assert ((mats[:, 2] >= 0) & (mats[:, 2] <= .5)).all()
        assert "push_robot" not in sample.disturbances.events
        assert sample.command_delay_steps == 0

    # Observation changes, without adding noise to commands or previous actions.
    obs, _ = sim.infer([.1, 0, 0])
    twin_obs, _ = same.infer([.1, 0, 0])
    np.testing.assert_array_equal(obs, twin_obs)
    noise = []
    for _ in range(400):
        sim.infer([.1, 0, 0])
        noise.append(sim.disturbances.last_noise.copy())
    noise = np.array(noise)
    bounds = np.r_[np.full(3, .2), np.full(3, .05), np.zeros(3), np.full(10, .01), np.ones(10), np.zeros(10)]
    assert (np.abs(noise) <= bounds + 1e-7).all()
    np.testing.assert_array_equal(noise[:, 6:9], 0)
    np.testing.assert_array_equal(noise[:, 29:39], 0)
    for sl in (slice(0, 3), slice(3, 6), slice(9, 19), slice(19, 29)):
        assert np.max(np.abs(noise[:, sl])) > .9 * bounds[sl][0]
        assert np.max(np.abs(noise[:, sl].mean(axis=0))) < .15 * bounds[sl][0]
    np.testing.assert_array_equal(nominal.infer([0, 0, 0])[0], nominal.infer([0, 0, 0])[0])

    # Startup properties persist over resets; reset offsets do not accumulate.
    masses, inertias, kp = sim.model.body_mass.copy(), sim.model.body_inertia.copy(), sim.kp.copy()
    for _ in range(20):
        sim.reset()
        assert (np.abs(sim.data.qpos[:2] - sim.initial["pos"][:2]) <= .5).all()
        assert (np.abs(sim.data.qpos[sim.qadr] - sim.q0) <= .05).all()
        assert (np.abs(sim.data.qvel[:3]) <= .100001).all()
        angular_world = sim.data.xmat[sim.body].reshape(3, 3) @ sim.data.qvel[3:6]
        assert (np.abs(angular_world) <= .100001).all()
        np.testing.assert_array_equal(sim.model.body_mass, masses)
        np.testing.assert_array_equal(sim.model.body_inertia, inertias)
        np.testing.assert_array_equal(sim.kp, kp)
        np.testing.assert_array_equal(sim.previous_action, 0)
    assert env == original_env

    # Check world-to-local angular velocity conversion at a fixed 90 degree yaw.
    rotated = deepcopy(env)
    rotated["events"]["reset_base"]["params"]["pose_range"] = {"yaw": [np.pi/2, np.pi/2]}
    rotated["events"]["reset_base"]["params"]["velocity_range"] = {"roll": [.1, .1]}
    yaw = make(rotated)
    np.testing.assert_allclose(yaw.state()[0][:3], [0, -.1, 0], atol=1e-12)

    # Contact overrides must reach the constraint arrays, for both slip regimes.
    contact_sim = make()
    contact_sim.data.qpos[:3] = [0, 0, contact_sim.initial["pos"][2] - .002]
    contact_sim.data.qpos[3:7] = [1, 0, 0, 0]
    contact_sim.data.qpos[contact_sim.qadr] = 0
    contact_checks = []
    for speed, index in ((0., 0), (.5, 1)):
        contact_sim.data.qvel[:] = 0
        contact_sim.data.qvel[0] = speed
        mujoco.mj_step1(contact_sim.model, contact_sim.data)
        contact_sim.disturbances.contacts()
        found = 0
        for contact in contact_sim.data.contact:
            g1, g2 = contact.geom1, contact.geom2
            if 0 not in contact_sim.model.geom_bodyid[[g1, g2]]:
                continue
            mats = contact_sim.disturbances.materials
            expected = mats[g1, index] * mats[g2, index]
            np.testing.assert_allclose(contact.friction[:2], expected)
            assert contact.solref[1] == 1.0  # Ground restitution=0, combine=multiply.
            found += 1
        assert found > 0
        mujoco.mj_step2(contact_sim.model, contact_sim.data)
        assert np.isfinite(contact_sim.data.qvel).all()
        contact_checks.append({"slip_speed": speed, "ground_contacts": found})

    # Long free-flight run crosses the old push interval without any injected
    # root velocity. Keep gravity/contacts off to isolate periodic perturbations.
    free_cfg = deepcopy(env)
    free_cfg["events"]["reset_base"]["params"]["velocity_range"] = {}
    free = make(free_cfg)
    free.model.opt.gravity[:] = 0
    free.model.geom_contype[:] = 0
    free.model.geom_conaffinity[:] = 0
    free.disturbances.materials = None
    free.data.qpos[2] = 2
    free.data.qpos[free.qadr] = free.q0
    free.data.qvel[:] = 0
    mujoco.mj_forward(free.model, free.data)
    for _ in range(16000):
        free.physics_step()
    np.testing.assert_allclose(free.data.qvel, 0, atol=1e-12)
    assert free.command_delay_seconds == 0

    # Check the enabled contact/noise path remains finite with reproducible seeds.
    first, second = make(seed=99), make(seed=99)
    for _ in range(30):
        np.testing.assert_array_equal(first.infer([.1, 0, 0])[0], second.infer([.1, 0, 0])[0])
        for _ in range(first.substeps):
            first.physics_step()
            second.physics_step()
        np.testing.assert_array_equal(first.data.qpos, second.data.qpos)
        assert np.isfinite(first.data.qpos).all()
        assert (np.abs(first.data.qvel[first.vadr]) <= first.velocity_limit + 1e-8).all()
        assert (np.abs(first.data.actuator_force[first.aids]) <= first.effort + 1e-8).all()
        assert not np.any(first.data.warning.number)
    assert first.disturbances.contact_updates > 0
    result = {"passed": True, "seed_range_checks": 32, "noise_samples": len(noise),
              "no_push_duration_s": float(free.data.time), "contact_checks": contact_checks,
              "checks": ["mass_and_inertia_scaling", "com_offsets", "gain_and_armature_ranges", "material_ranges",
                         "observation_noise_bounds_and_mean", "commands_actions_not_noised", "startup_persists_over_reset",
                         "world_angular_velocity_conversion", "seed_reproducibility", "finite_contact_trajectory",
                         "velocity_and_effort_limits", "actuator_delay_disabled", "periodic_pushes_disabled"],
              "sample": first.disturbances.summary()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print("REPLAY_DISTURBANCES_VERIFIED", json.dumps({k: v for k, v in result.items() if k != "sample"}))


if __name__ == "__main__":
    main()
