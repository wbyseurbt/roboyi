"""Current model paths and metadata, shared by training and MuJoCo replay.

Both the older flat layout and the delivery layout with metadata/ are accepted.
Masses and inertias are used as authored, without an additional multiplier.
"""

import json
from pathlib import Path


ROBOYI_MODEL_DIR = Path(__file__).resolve().parents[3] / "model"


def metadata_path(name):
    path = ROBOYI_MODEL_DIR / "metadata" / name
    return path if path.is_file() else ROBOYI_MODEL_DIR / name


def read_metadata(name):
    return json.loads(metadata_path(name).read_text())


ROBOYI_MOTOR_PARAMETERS = read_metadata("actuator_parameters.json")
ROBOYI_STANDING_POSE = read_metadata("standing_pose.json")
ROBOYI_MASS_PROPERTIES = read_metadata("mass_properties.json")
ROBOYI_ROBOT_NAME = ROBOYI_STANDING_POSE["robot_name"]
ROBOYI_USD_PATH = ROBOYI_MODEL_DIR / "isaacsim" / f"{ROBOYI_ROBOT_NAME}.usda"
ROBOYI_MJCF_PATH = ROBOYI_MODEL_DIR / "mujoco" / f"{ROBOYI_ROBOT_NAME}.xml"
ROBOYI_TOTAL_MASS_KG = float(ROBOYI_MASS_PROPERTIES["total_mass_kg"])
ROBOYI_LINK_MASSES_KG = ROBOYI_MASS_PROPERTIES.get("link_masses_kg") or {
    name: link["mass_kg"] for name, link in ROBOYI_MASS_PROPERTIES["links"].items()
}
ROBOYI_JOINT_NAMES = list(ROBOYI_STANDING_POSE["new_zero_joint_positions_rad"])
ROBOYI_FOOT_HEIGHT = float(ROBOYI_STANDING_POSE.get("foot_link_origin_to_sole_m", 0.025))
