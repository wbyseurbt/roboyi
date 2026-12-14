"""Record a RoboParty checkpoint in MuJoCo with the shared velocity demonstration."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import torch
import yaml

from robolab.utils.command_profile import CommandProfile
from sim2sim_roboyi import ConfigLoader, InferencePolicy

ROOT = Path(__file__).resolve().parents[3]
# Isaac articulation order from the upstream RPO Sim2Sim mapping (usd2urdf).
POLICY_JOINTS = [
    'left_thigh_yaw_joint', 'right_thigh_yaw_joint', 'torso_joint',
    'left_thigh_roll_joint', 'right_thigh_roll_joint',
    'left_arm_pitch_joint', 'right_arm_pitch_joint',
    'left_thigh_pitch_joint', 'right_thigh_pitch_joint',
    'left_arm_roll_joint', 'right_arm_roll_joint',
    'left_knee_joint', 'right_knee_joint', 'left_arm_yaw_joint', 'right_arm_yaw_joint',
    'left_ankle_pitch_joint', 'right_ankle_pitch_joint',
    'left_elbow_pitch_joint', 'right_elbow_pitch_joint',
    'left_ankle_roll_joint', 'right_ankle_roll_joint',
    'left_elbow_yaw_joint', 'right_elbow_yaw_joint',
]


def make_scene(mj, model_path):
    """Style a temporary model; preserve the upstream robot and contact parameters."""
    raw = mj.MjModel.from_xml_path(str(model_path))
    root = ET.parse(model_path).getroot()
    compiler = root.find('compiler')
    compiler.set('meshdir', str((model_path.parent / compiler.get('meshdir', '')).resolve()))
    assets = root.find('asset')
    for texture in assets.findall('texture'):
        if texture.get('type') == 'skybox':
            texture.set('rgb1', '0.75 0.84 0.90')
            texture.set('rgb2', '0.75 0.84 0.90')
        if texture.get('name') == 'texplane':
            texture.attrib.update(builtin='flat', width='128', height='128',
                                  rgb1='0.315 0.445 0.548', rgb2='0.315 0.445 0.548',
                                  mark='edge', markrgb='0.64 0.65 0.66')
    assets.find("material[@name='matplane']").attrib.update(
        texrepeat='2 2', reflectance='0', specular='0.05', shininess='0.1')
    world = root.find('worldbody')
    world.find("geom[@name='ground']").set('size', '100 100 1')
    for light in list(world.findall('light')):
        world.remove(light)
    style = ET.parse(ROOT / 'model/mujoco/standing_scene.xml').getroot()
    for light in style.find('worldbody').findall('light'):
        world.append(ET.fromstring(ET.tostring(light)))
    for visual in list(root.findall('visual')):
        root.remove(visual)
    visual = ET.fromstring(ET.tostring(style.find('visual')))
    root.append(visual)
    root.append(ET.Element('statistic', center='0 0 0.8', extent='2.2'))
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    fields = ['body_mass', 'body_inertia', 'body_ipos', 'jnt_pos', 'jnt_axis', 'jnt_range',
              'dof_damping', 'dof_armature', 'geom_friction', 'geom_contype', 'geom_conaffinity',
              'geom_solref', 'geom_solimp', 'actuator_ctrlrange', 'actuator_gainprm', 'actuator_biasprm']
    for field in fields:
        np.testing.assert_array_equal(getattr(model, field), getattr(raw, field), err_msg=field)
    return model, ET.tostring(root, encoding='unicode'), fields


def resolve(value, joint, default=None):
    if not isinstance(value, dict):
        return float(value)
    matches = [v for pattern, v in value.items() if re.fullmatch(pattern, joint)]
    if not matches and default is not None:
        return default
    if len(matches) != 1:
        raise ValueError(f'Expected one value for {joint}, got {matches}')
    return float(matches[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--command-profile', type=Path, default=ROOT / 'scripts/roboyi_demo_60s.json')
    parser.add_argument('--duration', type=float, default=60)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    if args.duration <= 0 or not math.isfinite(args.duration):
        parser.error('--duration must be positive and finite')
    os.environ.setdefault('MUJOCO_GL', 'egl')
    import mujoco as mj
    from rsl_rl.modules import ActorCritic
    from tensordict import TensorDict

    torch.set_num_threads(1)
    checkpoint_path = args.checkpoint.resolve()
    params = checkpoint_path.parent / 'params'
    env = yaml.load((params / 'env.yaml').read_text(), Loader=ConfigLoader)
    agent = yaml.load((params / 'agent.yaml').read_text(), Loader=ConfigLoader)
    if int(env['action_space']) != 23 or agent['policy']['class_name'] != 'ActorCritic':
        raise ValueError('This recorder requires the 23-joint feed-forward RoboParty policy')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    state = checkpoint['model_state_dict']
    actor_size = state['actor.0.weight'].shape[1]
    critic_size = state['critic.0.weight'].shape[1]
    history_length = int(env['robot']['actor_obs_history_length'])
    if actor_size != 78 * history_length:
        raise ValueError(f'Expected 78 observations per RPO frame, got {actor_size}')
    policy_options = dict(agent['policy'])
    policy_options.pop('class_name')
    network = ActorCritic(TensorDict({'policy': torch.zeros(1, actor_size),
                                    'critic': torch.zeros(1, critic_size)}, batch_size=[1]),
                          agent['obs_groups'], 23, **policy_options)
    network.load_state_dict(state, strict=True)
    network.eval()
    policy = InferencePolicy(network).eval()
    iteration = int(checkpoint['iter'])
    expected_iteration = int(re.fullmatch(r'model_(\d+)\.pt', checkpoint_path.name).group(1))
    if iteration != expected_iteration:
        raise ValueError('Checkpoint filename and saved iteration do not match')
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    torch.jit.script(policy).save(str(output / 'policy_from_checkpoint.pt'))
    model_path = ROOT / 'robolab/data/robots/roboparty/rpo/mjcf/rpo.xml'
    model, styled_xml, physical_checks = make_scene(mj, model_path)
    (output / 'scene_used.xml').write_text(styled_xml)
    data = mj.MjData(model)
    body = model.body('base_link').id
    joints = np.array([model.joint(name).id for name in POLICY_JOINTS])
    qadr = model.jnt_qposadr[joints]
    vadr = model.jnt_dofadr[joints]
    aids = np.array([model.actuator(name).id for name in POLICY_JOINTS])
    native_joints = [model.joint(i).name for i in range(model.njnt) if model.jnt_type[i] != mj.mjtJoint.mjJNT_FREE]
    native_to_policy = [native_joints.index(name) for name in POLICY_JOINTS]
    assert native_to_policy == [0, 6, 12, 1, 7, 13, 18, 2, 8, 14, 19, 3, 9, 15, 20, 4, 10, 16, 21, 5, 11, 17, 22]
    asset = env['scene_context']['robot']
    q0 = np.array([resolve(asset['init_state']['joint_pos'], name, 0.0) for name in POLICY_JOINTS])
    kp, kd = [], []
    for name in POLICY_JOINTS:
        motors = [motor for motor in asset['actuators'].values()
                  if any(re.fullmatch(pattern, name) for pattern in motor['joint_names_expr'])]
        if len(motors) != 1:
            raise ValueError(f'Ambiguous actuator for {name}')
        kp.append(resolve(motors[0]['stiffness'], name))
        kd.append(resolve(motors[0]['damping'], name))
    kp, kd = np.asarray(kp), np.asarray(kd)
    data.qpos[qadr] = q0
    # The upstream entry point advances one initial physics step before inference.
    mj.mj_step(model, data)
    dt = float(model.opt.timestep)
    control_dt = float(env['sim']['dt']) * int(env['decimation'])
    substeps = round(control_dt / dt)
    assert math.isclose(substeps * dt, control_dt, abs_tol=1e-12)
    action_scale = float(env['robot']['action_scale'])
    action_clip = float(agent.get('clip_actions', 100.0))
    obs_clip = float(env['normalization']['clip_observations'])
    scales = env['normalization']['obs_scales']
    obs_scales = np.concatenate([np.full(count, scales[key]) for key, count in
                                [('ang_vel', 3), ('projected_gravity', 3), ('commands', 3),
                                 ('joint_pos', 23), ('joint_vel', 23), ('actions', 23)]])
    profile = CommandProfile(args.command_profile)
    history = None
    action = np.zeros(23, dtype=np.float32)
    rows, recorded_q, recorded_actions = [], [], []
    stop_reason = 'duration_reached'
    renderer = writer = None
    if args.video:
        import imageio.v2 as imageio
        renderer = mj.Renderer(model, height=720, width=1280)
        writer = imageio.get_writer(str(output / 'rl-video-step-0.mp4'), fps=1 / control_dt,
                                   ffmpeg_params=['-threads', '4'])
        camera = mj.MjvCamera()
        camera.distance, camera.azimuth, camera.elevation = 3.2, 230.194, -25.642
    last_segment = None
    try:
        for step in range(round(args.duration / control_dt)):
            seconds = step * control_dt
            segment = profile.at(seconds)
            if segment is not last_segment:
                print(f'[DEMO] t={seconds:.2f}s: {segment}', flush=True)
                last_segment = segment
            command = np.array([float(segment.get(key, 0.0)) for key in ['vx', 'vy', 'wz']])
            rotation = data.xmat[body].reshape(3, 3)
            omega = data.sensor('angular-velocity').data.copy()
            gravity = rotation.T @ np.array([0., 0., -1.])
            velocity = rotation.T @ data.qvel[:3]
            frame = np.concatenate([omega, gravity, command, data.qpos[qadr] - q0,
                                    data.qvel[vadr], action]).astype(np.float32) * obs_scales
            if history is None:
                history = np.tile(frame, (history_length, 1))
            else:
                history[:-1] = history[1:]
                history[-1] = frame
            observation = np.clip(history.reshape(1, -1), -obs_clip, obs_clip).astype(np.float32)
            with torch.inference_mode():
                action = policy(torch.from_numpy(observation))[0].numpy().copy()
            if not np.isfinite(action).all():
                stop_reason = 'nonfinite_policy_action'
                break
            action = np.clip(action, -action_clip, action_clip)
            target = q0 + action_scale * action
            pos = data.xpos[body].copy()
            tilt = math.degrees(math.acos(float(np.clip(-gravity[2], -1., 1.))))
            rows.append(dict(time_s=seconds, phase=segment.get('label', ''),
                             command_vx=command[0], command_vy=command[1], command_wz=command[2],
                             actual_vx=velocity[0], actual_vy=velocity[1], actual_wz=omega[2],
                             x=pos[0], y=pos[1], height=pos[2], tilt_deg=tilt, reset_after_step=0))
            recorded_q.append(data.qpos[qadr].copy())
            recorded_actions.append(action.copy())
            for _ in range(substeps):
                # Match the existing RPO Sim2Sim entry point: explicit PD, +/-200 Nm.
                torque = kp * (target - data.qpos[qadr]) - kd * data.qvel[vadr]
                data.ctrl[aids] = np.clip(torque, model.actuator_ctrlrange[aids, 0], model.actuator_ctrlrange[aids, 1])
                mj.mj_step(model, data)
            if writer is not None:
                camera.lookat[:] = data.xpos[body] + [0., 0., 0.05]
                renderer.update_scene(data, camera=camera)
                rotation = data.xmat[body].reshape(3, 3)
                measured = rotation.T @ data.qvel[:3]
                for vector, height, color in [(command * [1, 1, 0], .70, [0, 1, 0, 1]),
                                              (measured * [1, 1, 0], .61, [0, .25, 1, 1])]:
                    world_velocity = rotation @ vector
                    world_velocity[2] = 0
                    start = data.xpos[body] + [0, 0, height]
                    if np.linalg.norm(world_velocity) > 1e-6:
                        geom = renderer.scene.geoms[renderer.scene.ngeom]
                        mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_ARROW, np.zeros(3), start,
                                       np.eye(3).ravel(), np.array(color, dtype=np.float32))
                        mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_ARROW, .02, start, start + world_velocity)
                        renderer.scene.ngeom += 1
                writer.append_data(renderer.render())
            if data.xpos[body, 2] < .35 or tilt > 60 or np.any(data.warning.number):
                stop_reason = 'fall_or_numerical_warning'
                break
    finally:
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()
    with (output / 'commands_and_motion.csv').open('w', newline='') as stream:
        csv_writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        csv_writer.writeheader()
        csv_writer.writerows(rows)
    np.savez_compressed(output / 'policy_trajectory.npz', joint_pos=recorded_q, action=recorded_actions,
                        policy_joint_names=POLICY_JOINTS)
    summary = dict(robot_name='RoboParty', engine='MuJoCo', checkpoint=str(checkpoint_path),
                   checkpoint_iteration=iteration, actor_observations=actor_size, critic_observations=critic_size,
                   policy_joint_names=POLICY_JOINTS, model=str(model_path), physics_dt=dt,
                   control_dt=control_dt, simulated_seconds=len(rows) * control_dt, frames=len(rows),
                   action_scale=action_scale, segments=profile.segments, resets=0, stop_reason=stop_reason,
                   fell=stop_reason=='fall_or_numerical_warning', mujoco_warning_counts=data.warning.number.tolist(),
                   physical_arrays_verified=physical_checks, kp=kp.tolist(), kd=kd.tolist(),
                   control_reference='upstream sim2sim_rpo.py explicit PD, native +/-200 Nm motor limits, no added target delay',
                   video_name='roboparty_mujoco_walk_turn_60s.mp4')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0 if stop_reason=='duration_reached' else 2


if __name__ == '__main__':
    raise SystemExit(main())
