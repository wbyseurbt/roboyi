"""Side-by-side kinematic replay for retarget_roboyi_cmu.py."""

import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def capsule(scene, a, b, radius, rgba):
    geom = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(), rgba)
    mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_CAPSULE, radius, a, b)


def render(model, clips, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = mj.MjData(model)
    model.geom("ground").size[:2] = 30
    model.vis.headlight.ambient[:] = 0.55
    model.vis.headlight.diffuse[:] = 0.7
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    camera = mj.MjvCamera()
    camera.azimuth, camera.elevation = 57, -10
    font = ImageFont.truetype("DejaVuSans.ttf", 21)
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 23)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1120x462",
        "-r",
        "25",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        with mj.Renderer(model, height=340, width=552) as renderer:
            for name, human, tree, motion, source_time in clips:
                qadr = model.jnt_qposadr[[model.joint(j).id for j in motion["joint_names"]]]
                floor = min(np.percentile(human[s + "toes"][:, 2], 2) for s in ("l", "r"))
                joints = [j for j in tree if not any(k in j for k in ("thumb", "finger", "wrist"))]
                source_frames = np.rint(source_time * 120).astype(int)
                for i in range(0, len(source_frames), 2):
                    frame = source_frames[i]
                    root = motion["root_pos"][i]
                    data.qpos[:3], data.qpos[3:7], data.qpos[qadr] = (
                        root,
                        motion["root_rot"][i],
                        motion["dof_pos"][i],
                    )
                    mj.mj_forward(model, data)
                    panels = []
                    for is_human in (True, False):
                        anchor = human["root"][frame] if is_human else root
                        ground = floor if is_human else 0.0
                        height = 1.8 if is_human else 0.55
                        camera.distance = 1.72 * height
                        camera.lookat[:] = [anchor[0], anchor[1], ground + height * 0.49]
                        renderer.update_scene(data, camera=camera, scene_option=opt)
                        scene = renderer.scene
                        if is_human:
                            # Keep the ground plane, then draw captured bones at world scale.
                            if scene.geoms[0].objid != model.geom("ground").id:
                                raise RuntimeError("Expected ground first in the render scene")
                            scene.ngeom = 1
                            scene.geoms[0].pos[2] = ground
                            for j in joints:
                                color = (
                                    [0.16, 0.64, 0.72, 1] if j.startswith("l") else [0.86, 0.46, 0.26, 1]
                                )
                                if j in (
                                    "lowerback",
                                    "upperback",
                                    "thorax",
                                    "lowerneck",
                                    "upperneck",
                                    "head",
                                ):
                                    color = [0.36, 0.53, 0.67, 1]
                                capsule(scene, human[tree[j]][frame], human[j][frame], 0.028, color)
                        # Fixed transverse markings make stance and travel visible.
                        spacing = 0.3 if is_human else 0.10
                        for k in range(-4, 5):
                            x = (np.floor(anchor[0] / spacing) + k) * spacing
                            capsule(
                                scene,
                                [x, -0.6, ground + 0.0001],
                                [x, 0.6, ground + 0.0001],
                                0.001,
                                [0.37, 0.43, 0.48, 1],
                            )
                        panels.append(Image.fromarray(renderer.render()))
                    canvas = Image.new("RGB", (1120, 462), (24, 32, 39))
                    canvas.paste(panels[0], (4, 53))
                    canvas.paste(panels[1], (564, 53))
                    draw = ImageDraw.Draw(canvas)
                    draw.text((16, 12), "CMU  /  Human motion capture", font=title, fill="white")
                    draw.text((576, 12), "Roboyi  /  10-DoF reference", font=title, fill="white")
                    draw.text(
                        (16, 410), f"{name}   |   Source frame {frame + 1}", font=font, fill="#dce4e8"
                    )
                    draw.text(
                        (576, 410), f"Kinematic replay   |   {i / 50:.2f} s", font=font, fill="#dce4e8"
                    )
                    proc.stdin.write(canvas.tobytes())
    finally:
        proc.stdin.close()
        result = proc.wait()
    if result:
        raise RuntimeError(f"ffmpeg returned {result}")
