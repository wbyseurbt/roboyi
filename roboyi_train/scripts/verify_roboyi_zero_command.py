"""Check standing reward gating and manual commands with the restored 39D task."""

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=Path("outputs/roboyi_moving_knee_verification/checks.json"))
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

import robolab.tasks  # noqa: F401
from robolab.tasks.direct.base.commands import ManualVelocityCommand
from robolab.utils.command_thresholds import ZERO_COMMAND_THRESHOLD
from robolab.tasks.direct.base.mdp.observations import stand_still_mask
from robolab.tasks.direct.base.mdp.rewards import feet_swing_knee_flexion, stand_still
from robolab.tasks.direct.base.mdp import rewards as reward_functions


def check_shared_command_gates():
    """Check all eight reward functions at either side of the shared gate."""
    t = ZERO_COMMAND_THRESHOLD
    commands = torch.tensor([[0., 0., 0.], [.9*t, 0., 0.], [t, 0., 0.],
                             [1.1*t, 0., 0.], [.5*t, 0., 0.], [-.5*t, 0., 0.],
                             [0., 0., .5*t], [.6*t, .6*t, .3*t]])
    n = len(commands)
    moving = torch.tensor([0., 0., 0., 1., 0., 0., 0., 1.])
    forces = torch.zeros(n, 3, 2, 3)
    forces[:, :, 1, 2] = 25.
    sensor = SimpleNamespace(data=SimpleNamespace(
        net_forces_w_history=forces, current_air_time=torch.tensor([[.3, 0.]]).repeat(n, 1),
        current_contact_time=torch.full((n, 2), .3)))
    robot = SimpleNamespace(data=SimpleNamespace(
        joint_pos=torch.tensor([[-.1, -.2]]).repeat(n, 1), default_joint_pos=torch.zeros(n, 2),
        joint_vel=torch.tensor([[.3, -.4]]).repeat(n, 1),
        root_lin_vel_b=torch.zeros(n, 3), root_ang_vel_b=torch.zeros(n, 3),
        projected_gravity_b=torch.tensor([[0., 0., -1.]]).repeat(n, 1),
        body_lin_vel_w=torch.tensor([[[.1, 0., 0.], [0., 0., 0.]]]).repeat(n, 1, 1),
    ))
    class Scene(dict):
        @property
        def sensors(self):
            return self
    scanners = {}
    for name, height in [("left", .055), ("right", .025)]:
        pos = torch.zeros(n, 3)
        pos[:, 2] = height
        scanners[name] = SimpleNamespace(data=SimpleNamespace(pos_w=pos, ray_hits_w=torch.zeros(n, 4, 3)))
    env = SimpleNamespace(scene=Scene(robot=robot, contact=sensor, **scanners),
                          command_generator=SimpleNamespace(command=commands),
                          interrupt_mask=torch.zeros(n, dtype=torch.bool))
    feet = SceneEntityCfg("contact", body_ids=[0, 1])
    asset = SceneEntityCfg("robot", body_ids=[0, 1])
    joints = SceneEntityCfg("robot", joint_ids=[0, 1])
    left, right = SceneEntityCfg("left"), SceneEntityCfg("right")
    checks = {
        "feet_air_time_positive_biped": (reward_functions.feet_air_time_positive_biped(env, .6, feet), .3 * moving),
        "feet_air_time_linear_biped": (reward_functions.feet_air_time_linear_biped(env, .6, feet), .55 * moving),
        "feet_swing_clearance": (reward_functions.feet_swing_clearance(env, feet, asset, left, right), moving),
        "feet_swing_knee_flexion": (feet_swing_knee_flexion(env, feet, joints, .2), .5 * moving),
        "feet_height": (reward_functions.feet_height(env, feet, asset, left, right, ankle_height=.025, threshold=.02), moving),
        "stand_still": (stand_still(env, joints, joints), 1. - moving),
        "stand_still_interrupt": (reward_functions.stand_still_interrupt(env, joints, joints, SceneEntityCfg("robot", joint_ids=[])), 1. - moving),
    }
    # The contact reward uses strict '<', while standing cost includes equality.
    forces[:, :, 0, 2] = 25.
    checks["feet_contact_without_cmd"] = (reward_functions.feet_contact_without_cmd(env, feet),
                                            torch.tensor([1., 1., 0., 0., 1., 1., 1., 0.]))
    for actual, expected in checks.values():
        torch.testing.assert_close(actual, expected)
    return {"threshold": t, "commands": commands.tolist(),
            "rewards": {name: value[0].tolist() for name, value in checks.items()}}


def check_stand_still_cases():
    labels = ["zero_command", "fast_translation", "fast_yaw", "fast_translation_and_yaw",
              "fast_roll_pitch", "near_zero", "command_at_threshold", "command_above_threshold",
              "backward_command", "turn_command", "tilted", "horizontal", "inverted",
              "translation_at_threshold", "translation_above_threshold", "yaw_at_threshold",
              "yaw_above_threshold", "combined_at_threshold", "combined_above_threshold", "fast_vertical"]
    count = len(labels)
    commands = torch.zeros(count, 3)
    commands[5, 0] = ZERO_COMMAND_THRESHOLD * .9
    commands[6, 0] = ZERO_COMMAND_THRESHOLD
    commands[7, 0] = ZERO_COMMAND_THRESHOLD * 1.1
    commands[8, 0] = -.2
    commands[9, 2] = .2
    linear_velocity = torch.zeros(count, 3)
    angular_velocity = torch.zeros(count, 3)
    linear_velocity[[1, 3], 0] = 2.
    angular_velocity[[2, 3], 2] = 2.
    angular_velocity[4, :2] = 2.
    linear_velocity[13, 1] = -.5
    linear_velocity[14, 1] = -.501
    angular_velocity[15, 2] = -.5
    angular_velocity[16, 2] = -.501
    linear_velocity[17:19, 0] = .3
    angular_velocity[17, 2] = .2
    angular_velocity[18, 2] = .201
    linear_velocity[19, 2] = 2.
    gravity = torch.tensor([[0., 0., -1.]]).repeat(count, 1)
    gravity[10, 2] = -.35
    gravity[11, 2] = 0.
    gravity[12, 2] = 1.
    robot = SimpleNamespace(data=SimpleNamespace(
        joint_pos=torch.tensor([[.1, -.2]]).repeat(count, 1),
        default_joint_pos=torch.zeros(count, 2),
        joint_vel=torch.tensor([[.3, -.4]]).repeat(count, 1),
        root_lin_vel_b=linear_velocity, root_ang_vel_b=angular_velocity,
        projected_gravity_b=gravity,
    ))
    env = SimpleNamespace(scene={"robot": robot}, command_generator=SimpleNamespace(command=commands))
    joints = SceneEntityCfg("robot", joint_ids=[0, 1])
    cost = stand_still(env, joints, joints)
    mask = stand_still_mask(env)
    torch.testing.assert_close(mask, torch.tensor([
        True, True, True, True, True, True, True, False, False, False,
        True, True, True, True, True, True, True, True, True, True,
    ]))
    torch.testing.assert_close(cost, torch.tensor([
        1., 1., 1., 1., 1., 1., 1., 0., 0., 0., .5, 0., 0.,
        1., 1., 1., 1., 1., 1., 1.,
    ]))
    # An already motionless default pose still triggers the gate despite zero cost.
    robot.data.joint_pos.zero_()
    robot.data.joint_vel.zero_()
    torch.testing.assert_close(stand_still(env, joints, joints), torch.zeros(count))
    torch.testing.assert_close(stand_still_mask(env), mask)
    return {label: {"cost": value, "flag": int(flag)}
            for label, value, flag in zip(labels, cost.tolist(), mask.tolist())}


def check_reward_cases():
    commands = torch.tensor([[0., 0., 0.], [ZERO_COMMAND_THRESHOLD * .9, 0., 0.], [ZERO_COMMAND_THRESHOLD, 0., 0.],
                             [ZERO_COMMAND_THRESHOLD * 1.1, 0., 0.], [-.2, 0., 0.], [0., 0., .2], [0., 0., -.2],
                             [0., -ZERO_COMMAND_THRESHOLD * .9, 0.], [0., ZERO_COMMAND_THRESHOLD * 1.1, 0.], [0., 0., -ZERO_COMMAND_THRESHOLD * .9],
                             [ZERO_COMMAND_THRESHOLD * .6, ZERO_COMMAND_THRESHOLD * .6, ZERO_COMMAND_THRESHOLD * .3]])
    count = len(commands)
    forces = torch.zeros(count, 3, 2, 3)
    forces[:, :, 1, 2] = 25.0
    robot = SimpleNamespace(data=SimpleNamespace(joint_pos=torch.full((count, 2), -math.radians(25))))
    env = SimpleNamespace(
        scene={"robot": robot, "contact": SimpleNamespace(data=SimpleNamespace(net_forces_w_history=forces))},
        command_generator=SimpleNamespace(command=commands),
    )
    sensor = SceneEntityCfg("contact", body_ids=[0, 1])
    knees = SceneEntityCfg("robot", joint_ids=[0, 1])
    reward = feet_swing_knee_flexion(env, sensor, knees, math.radians(25))
    expected = torch.tensor([0., 0., 0., 1., 1., 1., 1., 0., 1., 0., 1.])
    torch.testing.assert_close(reward, expected)
    stricter = feet_swing_knee_flexion(env, sensor, knees, math.radians(25), command_threshold=.02)
    torch.testing.assert_close(stricter, torch.tensor([0., 0., 0., 0., 1., 1., 1., 0., 0., 0., 0.]))
    reversed_order = feet_swing_knee_flexion(
        env, SceneEntityCfg("contact", body_ids=[1, 0]), SceneEntityCfg("robot", joint_ids=[1, 0]),
        math.radians(25),
    )
    torch.testing.assert_close(reversed_order, reward)
    forces[:, :, 0, 2] = 25.0
    both_contact = feet_swing_knee_flexion(env, sensor, knees, math.radians(25))
    torch.testing.assert_close(both_contact, torch.zeros(count))
    forces.zero_()
    both_airborne = feet_swing_knee_flexion(env, sensor, knees, math.radians(25))
    torch.testing.assert_close(both_airborne, 2 * expected)
    return {"commands": commands.tolist(), "reward": reward.tolist(),
            "both_feet_contact": both_contact.tolist(), "both_feet_airborne": both_airborne.tolist(),
            "left_right_order_checked": True}


def check_environment():
    cfg = load_cfg_from_registry("Roboyi-Flat", "env_cfg_entry_point")
    assert not cfg.commands.manual_control, "Training must retain random command sampling"
    cfg.scene.num_envs = 16
    cfg.commands.manual_control = True
    cfg.commands.heading_command = False
    cfg.commands.rel_standing_envs = 0.0
    cfg.commands.resampling_time_range = (.04, .04)
    cfg.noise.add_noise = True
    cfg.events.push_robot = None
    cfg.seed = 42
    if args.device is not None:
        cfg.sim.device = args.device
    env = gym.make("Roboyi-Flat", cfg=cfg)
    try:
        base = env.unwrapped
        obs, _ = env.reset()
        assert not cfg.robot.observe_stand_still
        assert obs["policy"].shape == (16, 390)
        assert obs["critic"].shape == (16, 740)
        generator = base.command_generator
        assert isinstance(generator, ManualVelocityCommand)
        assert torch.count_nonzero(generator.command) == 0
        term = (base.reward_manager.get_term_cfg("swing_knee_flexion")
                if "swing_knee_flexion" in base.reward_manager.active_terms else None)
        stand_term = base.reward_manager.get_term_cfg("stand_still")
        if term is not None:
            assert term.params.get("command_threshold", ZERO_COMMAND_THRESHOLD) == ZERO_COMMAND_THRESHOLD
        expected = torch.zeros_like(generator.command)
        expected[8:, 0] = .2
        generator.command[:] = expected
        base.episode_length_buf[0] = int(base.episode_length) - 1
        actions = torch.zeros((16, 10), device=base.device)
        resets = 0
        with torch.inference_mode():
            for step in range(64):
                if step == 32:
                    expected.zero_()
                    generator.command.zero_()
                obs, reward, terminated, truncated, _ = env.step(actions)
                if step == 0:
                    assert bool(truncated[0]), "Forced timeout did not reset the environment"
                resets += int((terminated | truncated).sum())
                torch.testing.assert_close(generator.command, expected, rtol=0, atol=0)
                actor_frames = obs["policy"].reshape(16, 10, 39)
                torch.testing.assert_close(actor_frames[:, -1, 6:9], expected * base.obs_scales.commands)
                standing = stand_still_mask(base).float()
                assert torch.isfinite(reward).all()
                assert all(torch.isfinite(value).all() for value in obs.values())
                stand_cost = stand_term.func(base, **stand_term.params)
                assert torch.isfinite(stand_cost).all()
                assert torch.count_nonzero(stand_cost[standing == 0]) == 0
                moving = expected[:, :2].norm(dim=1) + expected[:, 2].abs() > ZERO_COMMAND_THRESHOLD
                assert torch.count_nonzero(stand_cost[moving]) == 0
                if term is None:
                    continue
                knee_reward = term.func(base, **term.params)
                contacts = base.contact_sensor.data.net_forces_w_history[
                    :, :, term.params["sensor_cfg"].body_ids, :
                ].norm(dim=-1).amax(dim=1) > 1.0
                positions = base.robot.data.joint_pos[:, term.params["knee_cfg"].joint_ids]
                factors = torch.clamp(
                    term.params["flexion_sign"] * (positions - term.params["straight_angle"])
                    / term.params["target_flexion"], min=0., max=1.,
                )
                eligible = expected[:, :2].norm(dim=1) + expected[:, 2].abs() > term.params.get("command_threshold", ZERO_COMMAND_THRESHOLD)
                assert torch.count_nonzero(knee_reward[~eligible]) == 0
                expected_knee_reward = (factors * ~contacts).sum(dim=1) * eligible
                torch.testing.assert_close(knee_reward, expected_knee_reward)
                assert ((knee_reward >= 0) & (knee_reward <= 2)).all()
        return {"device": str(base.device), "num_envs": 16, "control_steps": 64,
                "resets": resets, "resampling_period_s": .04,
                "zero_and_moving_commands_persist_through_resampling_and_reset": True,
                "stop_command_persists": True, "observed_commands_match": True,
                "actor_shape": list(obs["policy"].shape), "critic_shape": list(obs["critic"].shape),
                "standing_observation_disabled": True,
                "knee_reward_zero_for_near_zero_commands": True,
                "knee_reward_matches_airborne_knee_angle": True, "finite_observations_rewards": True}
    finally:
        env.close()


if __name__ == "__main__":
    try:
        result = {"passed": True, "shared_command_gates": check_shared_command_gates(),
                  "stand_still_cases": check_stand_still_cases(),
                  "reward_cases": check_reward_cases(), "runtime": check_environment()}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print("ZERO_COMMAND_VERIFIED", json.dumps(result), flush=True)
    finally:
        app.close()
