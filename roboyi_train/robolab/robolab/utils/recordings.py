from pathlib import Path


VIDEO_ROOT = Path(__file__).resolve().parents[3] / "videos"


def run_video_dir(experiment_name, log_dir, mode):
    return VIDEO_ROOT / "rsl_rl" / experiment_name / Path(log_dir).name / mode


def mujoco_video_path(script):
    directory = VIDEO_ROOT / "mujoco"
    directory.mkdir(parents=True, exist_ok=True)
    return str(directory / (Path(script).stem + ".mp4"))
