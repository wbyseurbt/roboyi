"""Keep the RSL-RL 3.x entry points usable with Isaac Lab 2.3 snapshots."""

from pathlib import Path

from packaging import version
import yaml

from isaaclab_rl import rsl_rl as lab_rsl_rl


def restore_roboyi_play_interface(env_cfg, checkpoint_path):
    """Use the selected run's policy interface without changing its model or PD."""
    config_path = Path(checkpoint_path).parent / "params" / "env.yaml"
    if not config_path.is_file():
        print(f"[WARNING] Missing {config_path}; using the current Roboyi policy interface.")
        return

    # BaseLoader treats Python-specific YAML tags as data and constructs no objects.
    saved = yaml.load(config_path.read_text(), Loader=yaml.BaseLoader)
    robot = saved["robot"]
    flag_value = str(robot.get("observe_stand_still", "false")).lower()
    if flag_value not in ("true", "false"):
        raise ValueError(f"Invalid observe_stand_still in {config_path}: {flag_value}")
    observe_stand_still = flag_value == "true"
    actor_history = int(robot["actor_obs_history_length"])
    critic_history = int(robot["critic_obs_history_length"])
    if actor_history <= 0 or critic_history <= 0:
        raise ValueError(f"Observation history lengths must be positive in {config_path}")
    single_actor_obs = 9 + 3 * env_cfg.action_space + int(observe_stand_still)
    single_critic_obs = single_actor_obs + 15 + 2 * env_cfg.action_space
    actor_size = single_actor_obs * actor_history
    critic_size = single_critic_obs * critic_history
    if (actor_size, critic_size) != (int(saved["observation_space"]), int(saved["state_space"])):
        raise ValueError(f"Unsupported Roboyi observation layout in {config_path}")

    env_cfg.robot.observe_stand_still = observe_stand_still
    env_cfg.robot.actor_obs_history_length = actor_history
    env_cfg.robot.critic_obs_history_length = critic_history
    env_cfg.observation_space = actor_size
    env_cfg.state_space = critic_size
    env_cfg.robot.action_scale = float(robot["action_scale"])
    print(
        f"[INFO] Restored Roboyi policy interface from {config_path}: "
        f"actor={actor_size}, critic={critic_size}, "
        f"stand_still={observe_stand_still}, action_scale={env_cfg.robot.action_scale}"
    )


def configure_roboyi_play_pd(env_cfg):
    """Use Kd=1 for Isaac Lab play independently of the MuJoCo setting."""
    kd = 1.0
    for asset in (env_cfg.scene.robot, env_cfg.scene_context.robot):
        asset.actuators["legs"].damping = kd
    env_cfg.events.scale_actuator_gains.params["damping_distribution_params"] = (1.0, 1.0)
    print(f"[INFO] Roboyi play Kd={kd} (sim2sim Kd is configured separately)")


def handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version):
    handler = getattr(lab_rsl_rl, "handle_deprecated_rsl_rl_cfg", None)
    if handler is not None:
        return handler(agent_cfg, installed_version)
    if version.parse(installed_version) >= version.parse("4.0.0"):
        raise RuntimeError("RSL-RL >=4 requires a newer Isaac Lab. Use this workspace's rsl_rl submodule.")
    # These Isaac Lab versions already use the native RSL-RL 3.x policy layout.
    return agent_cfg
