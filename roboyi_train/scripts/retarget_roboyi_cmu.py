"""Retarget CMU subject 35 (ASF/AMC) to the current ten-joint Roboyi CAD model."""

import argparse
import json
import pickle
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "model/mujoco/standing_scene.xml"
JOINTS = [
    f"{side}_{joint}"
    for joint in ("pitch", "roll", "yaw", "knee", "ankle")
    for side in ("Left", "Right")
]
BODIES = ["Left_foot_link", "Right_foot_link", "Left_shank_link", "Right_shank_link"]
SIDES = ("l", "r")
FPS = 50
CMU_FPS = 120


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def human_skeleton(asf, amc):
    """CMU Subject 35 has zero root rest transform and extrinsic XYZ channels."""
    if not re.search(r"order\s+TX TY TZ RX RY RZ", asf):
        raise ValueError("Expected subject 35 root channels")
    bones, tree = asf.split(":bonedata")[1].split(":hierarchy")
    hierarchy = {}
    for line in tree.splitlines():
        parts = line.split()
        if len(parts) > 1:
            hierarchy.update({child: parts[0] for child in parts[1:]})
    channels = defaultdict(list)
    for line in amc.splitlines():
        parts = line.split()
        if parts and parts[0] in {*hierarchy, "root"}:
            channels[parts[0]].append([float(v) for v in parts[1:]])
    root = np.array(channels["root"])
    rotations = {"root": Rotation.from_euler("xyz", root[:, 3:], degrees=True)}
    positions = {"root": root[:, :3]}
    for block in re.findall(r"\bbegin\b(.*?)\bend\b", bones, re.DOTALL):
        fields = {p[0]: p[1:] for p in (line.split() for line in block.splitlines()) if p}
        name = fields["name"][0]
        parent = hierarchy[name]
        rot = rotations[parent]
        if "dof" in fields:
            dofs = [ch[-1] for ch in fields["dof"]]
            angles = np.zeros((len(root), 3))
            angles[:, ["xyz".index(ch) for ch in dofs]] = channels[name]
            axis = fields["axis"]
            if axis[3] != "XYZ":
                raise ValueError(f"Unexpected rest axis order for {name}")
            basis = Rotation.from_euler("xyz", np.asarray(axis[:3], float), degrees=True)
            rot = rot * basis * Rotation.from_euler("xyz", angles, degrees=True) * basis.inv()
        rotations[name] = rot
        bone = np.asarray(fields["direction"], float) * float(fields["length"][0])
        positions[name] = positions[parent] + rot.apply(bone)

    # CMU is Y-up. Use the observed travel direction as robot +X and left as +Y.
    forward = root[-1, :3] - root[0, :3]
    forward[1] = 0
    up = np.array([0.0, 1.0, 0.0])
    basis = np.stack([unit(forward), unit(np.cross(up, forward)), up])
    for name, xyz in positions.items():
        positions[name] = (xyz - root[0, :3]) @ basis.T * (0.0254 / 0.45)
    return positions, hierarchy


def geometry(model, side):
    """Collision mesh vertices in the foot-link frame, including MJCF mesh transforms."""
    geom = model.geom(f"{side}_foot_link_collision")
    mesh = model.mesh(int(geom.dataid[0]))
    start, count = int(mesh.vertadr[0]), int(mesh.vertnum[0])
    vertices = model.mesh_vert[start : start + count]
    vertices = vertices[ConvexHull(vertices).vertices]
    return Rotation.from_quat(geom.quat[[1, 2, 3, 0]]).apply(vertices) + geom.pos


def contact_targets(human, side, scale, preserve_heading=False):
    """Anchor each observed stance and smoothly release the anchor during swing."""
    ankle = gaussian_filter1d(human[side + "tibia"], 2, axis=0)
    ball = gaussian_filter1d(human[side + "foot"], 2, axis=0)
    toe = gaussian_filter1d(human[side + "toes"], 2, axis=0)
    speeds = [CMU_FPS * np.linalg.norm(np.gradient(p, axis=0), axis=1) for p in (ankle, ball, toe)]
    stance = np.min(speeds, axis=0) < 0.65
    intervals = np.flatnonzero(np.diff(np.r_[False, stance, False])).reshape(-1, 2)
    stance[:] = False
    xy = ankle[:, :2] * scale
    if preserve_heading:
        left = unit(human["lhipjoint"] - human["rhipjoint"])
        xy += (1 if side == "l" else -1) * 0.072 * unit(left[:, :2])
    else:
        xy[:, 1] += (1 if side == "l" else -1) * 0.072
    anchored = xy.copy()
    for lo, hi in intervals:
        if hi - lo < 5:
            continue
        stance[lo:hi] = True
        anchored[lo:hi] = np.median(xy[lo:hi], axis=0)

    # Preserve the measured foot clearance and pitch in swing, blending to a
    # flat, planted robot sole during measured stance (the robot has rigid toes).
    direction = unit(ball - ankle)
    pitch = np.arcsin(direction[:, 2])
    pitch -= np.median(pitch[np.asarray(speeds[0]) < 0.4])
    heading = np.clip(np.arctan2(direction[:, 1], direction[:, 0]), -0.35, 0.35)
    if preserve_heading:
        left = unit(human["lhipjoint"] - human["rhipjoint"])
        pelvis_heading = np.unwrap(np.arctan2(-left[:, 0], left[:, 1]))
        relative_yaw = np.arctan2(direction[:, 1], direction[:, 0]) - pelvis_heading
        relative_yaw = (relative_yaw + np.pi) % (2 * np.pi) - np.pi
        heading = pelvis_heading + np.clip(relative_yaw, -0.35, 0.35)
    clearance = np.zeros(len(xy))
    swing_pitch = np.zeros(len(xy))
    swing_runs = np.flatnonzero(np.diff(np.r_[False, ~stance, False])).reshape(-1, 2)
    for lo, hi in swing_runs:
        a, b = max(0, lo - 1), min(len(xy) - 1, hi)
        u = np.linspace(0, 1, b - a + 1)
        smooth = u**2 * (3 - 2 * u)
        # Truncated swing at either file boundary is removed before export.
        offset = (1 - smooth[:, None]) * (anchored[a] - xy[a]) + smooth[:, None] * (anchored[b] - xy[b])
        swing_xy = xy[a : b + 1] + offset
        phase = u - np.sin(2 * np.pi * u) / (2 * np.pi)
        anchored[a : b + 1] = np.stack([np.interp(phase, u, col) for col in swing_xy.T], axis=1)
        wave = np.sin(np.pi * u) ** 2
        ankle_lift = ankle[a : b + 1, 2] - ((1 - u) * ankle[a, 2] + u * ankle[b, 2])
        clearance[a : b + 1] = wave * (0.010 + scale * np.maximum(ankle_lift, 0))
        swing_pitch[a : b + 1] = wave * np.clip(pitch[a : b + 1], -0.30, 0.30)
    stride_yaw = heading.copy()
    # The human foot can swivel during rollover. Hold yaw fixed on the flat
    # robot sole during stance; interpolate between the neighboring footfalls.
    for lo, hi in intervals:
        if stance[lo:hi].all():
            stride_yaw[lo:hi] = np.median(heading[lo:hi])
    for lo, hi in swing_runs:
        a, b = max(0, lo - 1), min(len(xy) - 1, hi)
        u = np.linspace(0, 1, b - a + 1)
        stride_yaw[a : b + 1] = stride_yaw[a] + (stride_yaw[b] - stride_yaw[a]) * u**2 * (3 - 2 * u)
    return anchored, clearance, swing_pitch, stride_yaw, stance


def retarget(model, human, speed_limit, preserve_heading=False):
    data = mj.MjData(model)
    joints = [model.joint(n).id for n in JOINTS]
    qadr = model.jnt_qposadr[joints]
    lower, upper = model.jnt_range[joints].T.copy()
    upper[6:8] = -0.02
    feet = [model.body(n).id for n in BODIES[:2]]
    keys = [model.body(n).id for n in BODIES]
    meshes = [geometry(model, s) for s in ("Left", "Right")]
    hips = [model.body(s + "_thigh_link").id for s in ("Left", "Right")]
    mj.mj_kinematics(model, data)
    hip_offset = data.xpos[hips] - data.qpos[:3]
    length = sum(np.linalg.norm(model.body(n).pos) for n in (BODIES[0], BODIES[2]))
    thigh = [human[s + "femur"] - human[s + "hipjoint"] for s in SIDES]
    shank = [human[s + "tibia"] - human[s + "femur"] for s in SIDES]
    human_leg = np.mean([np.linalg.norm(v[0]) + np.linalg.norm(w[0]) for v, w in zip(thigh, shank)])
    # Shorten human stride for the wide hips and unarticulated toes of urdf2.
    scale = 0.74 * length / human_leg
    targets = [contact_targets(human, s, scale, preserve_heading) for s in SIDES]
    xy, clearance, pitch, yaw, stance = [np.stack(v, axis=1) for v in zip(*targets)]
    knee = np.arccos(
        np.clip(
            np.stack([np.sum(unit(v) * unit(w), axis=1) for v, w in zip(thigh, shank)], axis=1), -1, 1
        )
    )
    pelvis = (human["lhipjoint"] + human["rhipjoint"]) / 2
    root = pelvis * scale
    left = unit(human["lhipjoint"] - human["rhipjoint"])
    roll = np.arcsin(left[:, 2])
    heading = np.unwrap(np.arctan2(-left[:, 0], left[:, 1]))
    root_angles = gaussian_filter1d(
        np.stack(
            [
                0.5 * (roll - np.median(roll)),
                np.zeros(len(roll)),
                heading if preserve_heading else heading - np.median(heading),
            ],
            axis=1,
        ),
        3,
        axis=0,
    )
    root_rotation = Rotation.from_euler("xyz", root_angles)
    offsets = np.stack([root_rotation.apply(off) for off in hip_offset], axis=1)
    reach_xy = np.linalg.norm(xy - root[:, None, :2] - offsets[:, :, :2], axis=2)
    desired_length = length * np.cos(np.maximum(knee, 0.27) / 2)
    ankle_z = clearance + 0.025 + 0.07 * np.abs(np.sin(pitch))
    hip_z = ankle_z + np.sqrt(np.maximum(0, desired_length**2 - reach_xy**2)) - offsets[:, :, 2]
    weight = np.where(stance, 1.0, 0.08)
    preferred_z = np.average(hip_z, axis=1, weights=weight)
    max_z = ankle_z + np.sqrt(np.maximum(0, (length - 0.004) ** 2 - reach_xy**2)) - offsets[:, :, 2]
    root[:, 2] = gaussian_filter1d(np.minimum(preferred_z, max_z.min(axis=1)), 3)
    # Cut partial first/last swings. Clips stay independent (CLAMP).
    double = np.flatnonzero(stance.all(axis=1))
    if len(double) < 2:
        raise ValueError("No double-support boundaries")
    interior = double[(double >= 12) & (double < len(root) - 12)]
    first, last = interior[0], interior[-1]
    frames = np.unique(np.r_[np.arange(first, last + 1, 1), last])
    q = np.zeros(10)
    q[6:8] = -0.55
    q[:2] = -0.25
    q[2:4] = [0.025, -0.025]
    poses = []
    for i in frames:
        data.qpos[:3] = root[i]
        data.qpos[3:7] = root_rotation[i].as_quat()[[3, 0, 1, 2]]

        def residual(angles, i=i):
            data.qpos[qadr] = angles
            mj.mj_kinematics(model, data)
            rotations = data.xmat[feet].reshape(2, 3, 3)
            pos = data.xpos[feet]
            floor = [pos[j, 2] + (vertices @ rotations[j, 2]).min() for j, vertices in enumerate(meshes)]
            foot_x = rotations[:, :, 0]
            foot_pitch = np.arcsin(np.clip(foot_x[:, 2], -1, 1))
            foot_yaw = np.arctan2(foot_x[:, 1], foot_x[:, 0])
            return np.r_[
                ((pos[:, :2] - 0.025 * rotations[:, :2, 2] - xy[i]) * 10).ravel(),
                (floor - clearance[i]) * 14,
                foot_pitch - pitch[i],
                np.arctan2(np.sin(foot_yaw - yaw[i]), np.cos(foot_yaw - yaw[i])),
            ]

        fit = least_squares(residual, q, bounds=(lower, upper), ftol=1e-8, max_nfev=70)
        if np.max(np.abs(fit.fun)) > 0.006:
            # Escape the nonsmooth contact normal at an exactly flat sole.
            seed = np.clip(
                fit.x + [0.01, -0.01, 0.025, -0.025, 0, 0, -0.04, -0.04, 0.02, -0.02],
                lower + 1e-5,
                upper - 1e-5,
            )
            retry = least_squares(residual, seed, bounds=(lower, upper), max_nfev=100)
            if retry.cost < fit.cost:
                fit = retry
        if np.max(np.abs(fit.fun)) > 0.025:
            raise RuntimeError(f"IK failed on source frame {i}: {fit.fun}")
        q = fit.x
        poses.append(q)
    t = frames / CMU_FPS
    duration = t[-1] - t[0]
    # Shape-preserving interpolation respects bounded joints at interior extrema.
    spline = PchipInterpolator(t, poses)
    # Slow the high-speed portions of the gait without forcing the whole
    # stride to play at the rate of its single fastest frame.
    grid = np.linspace(t[0], t[-1], int(duration * CMU_FPS * 4) + 1)
    rate = np.maximum(1.0, np.max(np.abs(spline(grid, 1)), axis=1) / (0.95 * speed_limit))
    envelope = maximum_filter1d(rate, size=49, mode="nearest")
    stretch = np.maximum(rate, gaussian_filter1d(envelope, 14))
    clock = np.r_[0.0, np.cumsum(np.diff(grid) * (stretch[1:] + stretch[:-1]) / 2)]
    n = int(np.ceil(FPS * clock[-1])) + 1
    times = np.interp(np.linspace(0, clock[-1], n), clock, grid)
    angles = spline(times)
    root_pos = CubicSpline(np.arange(len(root)) / CMU_FPS, root)(times)
    root_pos[:, :2] -= root_pos[0, :2].copy()
    root_rot = Rotation.from_euler("xyz", CubicSpline(t, root_angles[frames])(times)).as_quat()[
        :, [3, 0, 1, 2]
    ]
    key_pos, sole_z, slips = [], [], []
    sole_history = []
    for pos, quat, angle in zip(root_pos, root_rot, angles):
        data.qpos[:3], data.qpos[3:7], data.qpos[qadr] = pos, quat, angle
        mj.mj_kinematics(model, data)
        verts = [v @ data.xmat[b].reshape(3, 3).T + data.xpos[b] for v, b in zip(meshes, feet)]
        # Correct submillimetre interpolation/IK height errors against the actual floor.
        bottom = min(v[:, 2].min() for v in verts)
        pos[2] -= bottom
        for v in verts:
            v[:, 2] -= bottom
        key_pos.append(data.xpos[keys].copy() - [0, 0, bottom])
        sole_z.append([v[:, 2].min() for v in verts])
        sole_history.append(verts)
    sole_z = np.array(sole_z)
    sample_stance = stance[np.round(times * CMU_FPS).astype(int)]
    for i in range(1, n):
        for s in range(2):
            if sample_stance[i, s] and sample_stance[i - 1, s]:
                before, after = sole_history[i - 1][s], sole_history[i][s]
                j = np.argmin(before[:, 2] + after[:, 2])
                slips.append(FPS * np.linalg.norm(after[j, :2] - before[j, :2]))
    motion = {
        "fps": FPS,
        "loop_mode": 0,
        "root_pos": root_pos,
        "root_rot": root_rot,
        "dof_pos": angles,
        "key_body_pos": np.array(key_pos),
        "joint_names": JOINTS,
        "key_body_names": BODIES,
    }
    motion = {k: v.astype(np.float32) if isinstance(v, np.ndarray) else v for k, v in motion.items()}
    stats = {
        "frames": n,
        "duration_s": (n - 1) / FPS,
        "source_frames_1based": [int(first + 1), int(last + 1)],
        "source_duration_s": duration,
        "time_stretch": (n - 1) / FPS / duration,
        "travel_m": root_pos[-1, :2].tolist(),
        "peak_joint_speed_rad_s": float(abs(np.diff(angles, axis=0)).max() * FPS),
        "min_sole_z_m": float(sole_z.min()),
        "peak_clearance_m": sole_z.max(axis=0).tolist(),
        "contact_slip_p95_m_s": float(np.percentile(slips, 95)),
        "contact_slip_max_m_s": float(np.max(slips)),
        "max_stance_gap_m": float(np.max(sole_z[sample_stance])),
    }
    limits = model.jnt_range[joints]
    if (
        np.any(angles < limits[:, 0])
        or np.any(angles > limits[:, 1])
        or stats["peak_joint_speed_rad_s"] > speed_limit
        or not np.isfinite(motion["key_body_pos"]).all()
    ):
        raise ValueError(f"Invalid motion: {stats}")
    return motion, stats, times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_zip", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "robolab/data/motions/roboyi_cmu_walk")
    parser.add_argument("--preview", type=Path, help="Optional synchronized MP4 of all three motions")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = mj.MjModel.from_xml_path(str(MODEL))
    motors = json.loads((ROOT / "model/metadata/actuator_parameters.json").read_text())
    report = {}
    clips = []
    with zipfile.ZipFile(args.source_zip) as archive:
        asf = archive.read("35.asf").decode("ascii")
        for name in ("35_01", "35_02", "35_03"):
            human, tree = human_skeleton(asf, archive.read(name + ".amc").decode("ascii"))
            motion, report[name], source_time = retarget(
                model, human, motors["joint_velocity_limit_rad_s"]
            )
            with (args.output / f"cmu_{name}.pkl").open("wb") as f:
                pickle.dump(motion, f, protocol=4)
            clips.append((name, human, tree, motion, source_time))
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if args.preview:
        from preview_roboyi_cmu import render

        args.preview.parent.mkdir(parents=True, exist_ok=True)
        render(model, clips, args.preview)


if __name__ == "__main__":
    main()
