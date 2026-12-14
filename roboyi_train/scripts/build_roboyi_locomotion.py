"""Build diverse CMU locomotion demonstrations with per-clip validation."""

import argparse
import json
import pickle
import urllib.request
from pathlib import Path

import mujoco as mj
import numpy as np
from retarget_roboyi_cmu import BODIES, FPS, JOINTS, MODEL, ROOT, geometry, human_skeleton, retarget
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

CLIPS = {
    "07_01": "walk",
    "07_04": "slow_walk",
    "07_12": "brisk_walk",
    "08_01": "walk",
    "08_04": "slow_walk",
    "08_07": "long_stride",
    "16_11": "veer_left",
    "16_13": "veer_right",
    "16_17": "turn_left",
    "16_19": "turn_right",
    "16_33": "walk_stop",
    "143_40": "sideways",
}


def measure(model, motion):
    data = mj.MjData(model)
    addresses = model.jnt_qposadr[[model.joint(j).id for j in JOINTS]]
    keys = [model.body(b).id for b in BODIES]
    meshes = [geometry(model, side) for side in ("Left", "Right")]
    positions, bottoms, slides = [], [], []
    previous = None
    for root, quat, q in zip(motion["root_pos"], motion["root_rot"], motion["dof_pos"]):
        data.qpos[:3], data.qpos[3:7], data.qpos[addresses] = root, quat, q
        mj.mj_forward(model, data)
        vertices = [v @ data.xmat[b].reshape(3, 3).T + data.xpos[b] for v, b in zip(meshes, keys[:2])]
        floor = np.array([v[:, 2].min() for v in vertices])
        bottoms.append(floor)
        positions.append(data.xpos[keys].copy())
        if previous is not None:
            for before, after in zip(previous, vertices):
                j = np.argmin(before[:, 2] + after[:, 2])
                if max(before[j, 2], after[j, 2]) < 0.001:
                    slides.append(FPS * np.linalg.norm(after[j, :2] - before[j, :2]))
        previous = vertices
    q = motion["dof_pos"]
    joint_limits = model.jnt_range[[model.joint(j).id for j in JOINTS]]
    assert (q >= joint_limits[:, 0] - 1e-6).all() and (q <= joint_limits[:, 1] + 1e-6).all()
    peak = float(abs(np.diff(q, axis=0)).max() * FPS)
    assert peak <= 3.0001
    floor = np.array(bottoms)
    assert floor.min() >= -0.001, floor.min()
    # Recompute keys using the final sampled motion, including mirrored variants.
    motion["key_body_pos"] = np.array(positions, dtype=np.float32)
    velocity = np.gradient(motion["root_pos"], 1 / FPS, axis=0)
    rotation = Rotation.from_quat(motion["root_rot"][:, [1, 2, 3, 0]])
    local = rotation.inv().apply(velocity)
    yaw = np.unwrap(rotation.as_euler("xyz")[:, 2])
    return {
        "frames": len(q),
        "duration_s": (len(q) - 1) / FPS,
        "mean_velocity_body_m_s": local.mean(0).tolist(),
        "velocity_body_percentiles": np.percentile(local, [5, 50, 95], axis=0).tolist(),
        "yaw_change_rad": float(yaw[-1] - yaw[0]),
        "peak_joint_speed_rad_s": peak,
        "min_sole_z_m": float(floor.min()),
        "contact_speed_p95_m_s": float(np.percentile(slides, 95)) if slides else None,
    }


def resample(motion, speed_factor):
    duration = (len(motion["dof_pos"]) - 1) / FPS
    n = max(3, int(np.ceil(duration * FPS / speed_factor)) + 1)
    old_t = np.arange(len(motion["dof_pos"])) / FPS
    t = np.linspace(0, duration, n)
    out = dict(motion)
    for key in ("root_pos", "dof_pos"):
        out[key] = PchipInterpolator(old_t, motion[key])(t).astype(np.float32)
    # Interpolate continuous rotation vectors on these short independent clips.
    rot = Rotation.from_quat(motion["root_rot"][:, [1, 2, 3, 0]])
    euler = np.unwrap(rot.as_euler("xyz"), axis=0)
    out["root_rot"] = (
        Rotation.from_euler("xyz", PchipInterpolator(old_t, euler)(t))
        .as_quat()[:, [3, 0, 1, 2]]
        .astype(np.float32)
    )
    return out


def mirror(motion):
    out = dict(motion)
    out["root_pos"] = motion["root_pos"] * np.array([1, -1, 1], dtype=np.float32)
    quat = motion["root_rot"].copy()
    quat[:, [1, 3]] *= -1
    out["root_rot"] = quat
    # urdf2 has opposite ankle pitch axes on the two sides.
    out["dof_pos"] = motion["dof_pos"][:, [1, 0, 3, 2, 5, 4, 7, 6, 9, 8]] * np.array(
        [1, 1, -1, -1, -1, -1, 1, 1, -1, -1], dtype=np.float32
    )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download", action="store_true", help="Fetch missing ASF/AMC source files from CMU"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "robolab/data/motions/roboyi_locomotion")
    args = parser.parse_args()
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    if args.download:
        (folder / "source").mkdir(exist_ok=True)
        files = {name.split("_")[0] + ".asf" for name in CLIPS}
        files.update(name + ".amc" for name in CLIPS)
        for name in sorted(files):
            path = folder / "source" / name
            if not path.exists():
                subject = name.split("_")[0].split(".")[0]
                with urllib.request.urlopen(
                    f"http://mocap.cs.cmu.edu/subjects/{subject}/{name}", timeout=40
                ) as response:
                    raw = response.read()
                if b":bonedata" not in raw and b":DEGREES" not in raw:
                    raise ValueError(f"Invalid source file {name}")
                path.write_bytes(raw)
    model = mj.MjModel.from_xml_path(str(MODEL))
    report, rejected = {}, {}
    for name, category in CLIPS.items():
        try:
            human, _ = human_skeleton(
                (folder / "source" / (name.split("_")[0] + ".asf")).read_text(),
                (folder / "source" / (name + ".amc")).read_text(),
            )
            motion, _, _ = retarget(model, human, 3.0, preserve_heading=True)
            for factor, label in ((0.6, "slow"), (1.0, "native")):
                for reflected in (False, True):
                    key = f"cmu_{name}_{label}" + ("_mirror" if reflected else "")
                    out = resample(motion, factor)
                    if reflected:
                        out = mirror(out)
                    try:
                        metrics = measure(model, out)
                        metrics.update(
                            source=f"{name}.amc",
                            category=(
                                {
                                    "veer_left": "veer_right",
                                    "veer_right": "veer_left",
                                    "turn_left": "turn_right",
                                    "turn_right": "turn_left",
                                }.get(category, category)
                                if reflected
                                else category
                            ),
                            mirror=reflected,
                            speed_factor=factor,
                        )
                        report[key] = metrics
                        with (folder / (key + ".pkl")).open("wb") as f:
                            pickle.dump(out, f, protocol=4)
                    except (AssertionError, ValueError) as e:
                        rejected[key] = str(e)
            print(name, "done", len(report), flush=True)
        except (RuntimeError, ValueError, IndexError, AssertionError) as e:
            rejected[name] = str(e)
            print(name, "REJECTED", str(e)[:200], flush=True)
    # Include the three earlier accepted walks and a static CAD standing pose.
    for path in sorted((ROOT / "robolab/data/motions/roboyi_cmu_walk").glob("*.pkl")):
        out = pickle.load(path.open("rb"))
        metrics = measure(model, out)
        metrics.update(source="CMU Subject 35", category="walk", mirror=False, speed_factor=1.0)
        report[path.stem] = metrics
        with (folder / path.name).open("wb") as f:
            pickle.dump(out, f, protocol=4)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    stand = {
        "fps": FPS,
        "loop_mode": 0,
        "root_pos": np.tile(data.qpos[:3], (201, 1)).astype(np.float32),
        "root_rot": np.tile(data.qpos[3:7], (201, 1)).astype(np.float32),
        "dof_pos": np.zeros((201, 10), np.float32),
        "joint_names": JOINTS,
        "key_body_names": BODIES,
    }
    metrics = measure(model, stand)
    metrics.update(
        source="urdf2 CAD software-zero pose", category="stand", mirror=False, speed_factor=1.0
    )
    report["stand"] = metrics
    with (folder / "stand.pkl").open("wb") as f:
        pickle.dump(stand, f, protocol=4)
    (folder / "manifest.json").write_text(
        json.dumps({"clips": report, "rejected": rejected}, indent=2) + "\n"
    )
    print("accepted", len(report), "rejected", len(rejected), flush=True)


if __name__ == "__main__":
    main()
