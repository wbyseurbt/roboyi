"""Training-configured randomization for the 10-DoF MuJoCo replay.

Parameter ranges and startup/reset lifecycles follow Isaac Lab events.
Actuator delay and periodic pushes are intentionally excluded from replay.
Contact friction uses a slip-speed switch and restitution uses a compliant
contact damping approximation; these are not identical PhysX contact laws.
"""

import math
import re

import numpy as np


AXES = ("x", "y", "z", "roll", "pitch", "yaw")


class TrainingDisturbances:
    def __init__(self, sim, enabled=True, seed=None):
        self.sim = sim
        self.enabled = enabled
        self.seed = int(sim.env.get("seed", 42) if seed is None else seed)
        if self.seed < 0:
            raise ValueError("Disturbance seed must be non-negative")
        streams = np.random.SeedSequence(self.seed).spawn(3)
        self.startup_rng, self.reset_rng, self.noise_rng = (
            np.random.default_rng(stream) for stream in streams
        )
        self.events = {name: event for name, event in sim.env.get("events", {}).items()
                       if name != "push_robot"} if enabled else {}
        supported = {
            "physics_material": ("startup", "randomize_rigid_body_material"),
            "add_base_mass": ("startup", "randomize_rigid_body_mass"),
            "scale_link_mass": ("startup", "randomize_rigid_body_mass"),
            "randomize_rigid_body_com": ("startup", "randomize_rigid_body_com"),
            "scale_actuator_gains": ("startup", "randomize_actuator_gains"),
            "scale_joint_parameters": ("startup", "randomize_joint_parameters"),
            "reset_base": ("reset", "reset_root_state_uniform"),
            "reset_robot_joints": ("reset", "reset_joints_by_offset"),
        }
        for name, event in self.events.items():
            if event is None:
                continue
            if name not in supported or (event["mode"], event["func"].split(":")[-1]) != supported[name]:
                raise ValueError(f"Unsupported training disturbance: {name}: {event}")
            params = event["params"]
            if params.get("distribution", "uniform") != "uniform":
                raise ValueError(f"Only uniform training randomization is supported: {name}")
            if event.get("is_global_time", False):
                raise ValueError(f"Global interval timers are unsupported: {name}")
        self.startup_samples = {}
        self.contact_updates = 0
        self.materials = None
        self.slip_threshold_m_s = 0.01
        self.last_noise = np.zeros(sim.history.shape[1], dtype=np.float32)

    def params(self, name):
        event = self.events.get(name)
        return event["params"] if event else None

    @staticmethod
    def sample(rng, bounds, size=None):
        low, high = bounds
        if not np.isfinite([low, high]).all() or low > high:
            raise ValueError(f"Invalid disturbance range: {bounds}")
        return rng.uniform(low, high, size)

    def vector(self, rng, ranges):
        return np.array([self.sample(rng, ranges.get(axis, (0.0, 0.0))) for axis in AXES])

    def indices(self, params, kind):
        patterns = params.get("asset_cfg", {}).get(kind + "_names") or ".*"
        if isinstance(patterns, str):
            patterns = [patterns]
        names = (self.sim.model.body(i).name for i in range(1, self.sim.model.nbody)) if kind == "body" else self.sim_joint_names
        offset = 1 if kind == "body" else 0
        return np.array([i + offset for i, name in enumerate(names)
                         if any(re.fullmatch(pattern, name) for pattern in patterns)], dtype=int)

    @property
    def sim_joint_names(self):
        return [self.sim.model.joint(int(i)).name for i in self.sim.joints]

    def randomize(self, values, params, field):
        sampled = self.sample(self.startup_rng, params[field], np.shape(values))
        operation = params.get("operation", "scale")
        if operation == "scale":
            return values * sampled
        if operation == "add":
            return values + sampled
        if operation == "abs":
            return sampled
        raise ValueError(f"Unsupported randomization operation: {operation}")

    def startup(self):
        s, m = self.sim, self.sim.model
        for name in ("add_base_mass", "scale_link_mass"):
            p = self.params(name)
            if p:
                ids = self.indices(p, "body")
                previous = m.body_mass[ids].copy()
                changed = self.randomize(previous, p, "mass_distribution_params")
                changed = np.maximum(changed, p.get("min_mass", 1e-6))
                m.body_mass[ids] = changed
                if p.get("recompute_inertia", True):
                    m.body_inertia[ids] *= (changed / previous)[:, None]
        p = self.params("randomize_rigid_body_com")
        if p:
            offset = self.vector(self.startup_rng, p["com_range"])[:3]
            m.body_ipos[self.indices(p, "body")] += offset
            self.startup_samples["com_offset_m"] = offset.tolist()
        p = self.params("scale_actuator_gains")
        if p:
            ids = self.indices(p, "joint")
            for attr, field in (("kp", "stiffness_distribution_params"), ("kd", "damping_distribution_params")):
                if p.get(field) is not None:
                    values = getattr(s, attr)
                    values[ids] = self.randomize(values[ids], p, field)
        p = self.params("scale_joint_parameters")
        if p:
            ids = self.indices(p, "joint")
            dofs = s.vadr[ids]
            if p.get("armature_distribution_params") is not None:
                m.dof_armature[dofs] = self.randomize(m.dof_armature[dofs], p, "armature_distribution_params")
            # MuJoCo frictionloss represents joint dry-friction effort;
            # viscous damping is a separate property. Use the saved multiplier.
            if p.get("friction_distribution_params") is not None:
                m.dof_frictionloss[dofs] = self.randomize(m.dof_frictionloss[dofs], p, "friction_distribution_params")
            if any(p.get(key) is not None for key in ("lower_limit_distribution_params", "upper_limit_distribution_params")):
                raise ValueError("Randomized joint limits are unsupported")
        self._sample_materials()
        if self.enabled:
            s.mj.mj_setConst(m, s.data)
        self.startup_samples.update({
            "body_names": [m.body(i).name for i in range(1, m.nbody)],
            "body_masses_kg": m.body_mass[1:].tolist(),
            "body_inertias_kg_m2": m.body_inertia[1:].tolist(),
            "kp": s.kp.tolist(), "kd": s.kd.tolist(),
            "armature": m.dof_armature[s.vadr].tolist(),
        })

    def _sample_materials(self):
        p = self.params("physics_material")
        if not p:
            return
        s, m = self.sim, self.sim.model
        buckets = np.column_stack([self.sample(self.startup_rng, p[field], p["num_buckets"])
                                   for field in ("static_friction_range", "dynamic_friction_range", "restitution_range")])
        if p.get("make_consistent", False):
            buckets[:, 1] = np.minimum(buckets[:, 0], buckets[:, 1])
        ground = s.env["scene"]["terrain"]["physics_material"]
        self.materials = np.tile([ground["static_friction"], ground["dynamic_friction"], ground["restitution"]], (m.ngeom, 1))
        body_ids = self.indices(p, "body")
        ids = np.flatnonzero(np.isin(m.geom_bodyid, body_ids) & ((m.geom_contype | m.geom_conaffinity) != 0))
        samples = buckets[self.startup_rng.integers(0, len(buckets), len(ids))]
        if np.any(samples < 0) or np.any(samples[:, 2] > 1):
            raise ValueError("Material friction must be non-negative and restitution within [0, 1]")
        self.materials[ids] = samples
        self.combine_modes = [ground["friction_combine_mode"], ground["restitution_combine_mode"]]
        self.startup_samples["materials"] = {m.geom(int(i)).name: self.materials[i].tolist() for i in ids}

    def reset(self):
        s, d = self.sim, self.sim.data
        adr = s.model.jnt_qposadr[s.root_joint]
        vadr = s.model.jnt_dofadr[s.root_joint]
        p = self.params("reset_base")
        if p:
            delta = self.vector(self.reset_rng, p["pose_range"])
            d.qpos[adr:adr + 3] += delta[:3]
            r, p_angle, y = delta[3:] / 2
            cr, cp, cy, sr, sp, sy = math.cos(r), math.cos(p_angle), math.cos(y), math.sin(r), math.sin(p_angle), math.sin(y)
            quaternion = np.array([cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy,
                                   cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy])
            s.mj.mju_mulQuat(d.qpos[adr + 3:adr + 7], np.array(s.initial["rot"]), quaternion)
            velocity = self.vector(self.reset_rng, p["velocity_range"])
            velocity += np.r_[s.initial.get("lin_vel", [0., 0., 0.]), s.initial.get("ang_vel", [0., 0., 0.])]
            rotation = np.empty(9)
            s.mj.mju_quat2Mat(rotation, d.qpos[adr + 3:adr + 7])
            d.qvel[vadr:vadr + 3] = velocity[:3]
            d.qvel[vadr + 3:vadr + 6] = rotation.reshape(3, 3).T @ velocity[3:]
        p = self.params("reset_robot_joints")
        if p:
            ids = self.indices(p, "joint")
            d.qpos[s.qadr[ids]] = np.clip(s.q0[ids] + self.sample(self.reset_rng, p["position_range"], len(ids)), s.lower[ids], s.upper[ids])
            d.qvel[s.vadr[ids]] = np.clip(s.dq0[ids] + self.sample(self.reset_rng, p["velocity_range"], len(ids)), -s.velocity_limit[ids], s.velocity_limit[ids])
        self.last_noise[:] = 0

    def observation(self, frame):
        self.last_noise[:] = 0
        cfg = self.sim.env.get("noise", {})
        if self.enabled and cfg.get("add_noise", False):
            scales = cfg["noise_scales"]
            amplitude = np.r_[np.full(3, scales["ang_vel"]), np.full(3, scales["projected_gravity"]),
                              np.zeros(3), np.full(10, scales["joint_pos"]), np.full(10, scales["joint_vel"]), np.zeros(10)]
            amplitude *= self.sim.scales
            self.last_noise[:39] = self.noise_rng.uniform(-1, 1, 39) * amplitude
            frame = frame + self.last_noise
        return frame

    @staticmethod
    def combine(a, b, mode):
        if mode == "multiply":
            return a * b
        if mode == "average":
            return (a + b) / 2
        if mode == "min":
            return min(a, b)
        if mode == "max":
            return max(a, b)
        raise ValueError(f"Unsupported material combine mode: {mode}")

    def contacts(self):
        """Override contacts before rebuilding constraints, preserving integrator."""
        s, d, m = self.sim, self.sim.data, self.sim.model
        if self.materials is None:
            return
        for contact in d.contact:
            g1, g2 = contact.geom1, contact.geom2
            if g1 < 0 or g2 < 0:
                continue
            jac1, jac2 = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            s.mj.mj_jac(m, d, jac1, None, contact.pos, int(m.geom_bodyid[g1]))
            s.mj.mj_jac(m, d, jac2, None, contact.pos, int(m.geom_bodyid[g2]))
            relative_velocity = (jac1 - jac2) @ d.qvel
            normal = contact.frame[:3]
            slip = np.linalg.norm(relative_velocity - normal * np.dot(normal, relative_velocity))
            index = 0 if slip < self.slip_threshold_m_s else 1
            a, b = self.materials[g1], self.materials[g2]
            contact.friction[:2] = self.combine(a[index], b[index], self.combine_modes[0])
            restitution = self.combine(a[2], b[2], self.combine_modes[1])
            log_e = math.log(max(restitution, 1e-8))
            damping_ratio = 1.0 if restitution == 0 else -log_e / math.sqrt(math.pi**2 + log_e**2)
            contact.solref[:] = [max(2 * s.dt, abs(contact.solref[0])), max(0.001, damping_ratio)]
            self.contact_updates += 1
        # mj_step1 has already constructed constraints using the original
        # contact parameters. Rebuild all dependent arrays before mj_step2.
        s.mj.mj_makeConstraint(m, d)
        if m.opt.enableflags & s.mj.mjtEnableBit.mjENBL_ISLAND:
            s.mj.mj_island(m, d)
        s.mj.mj_projectConstraint(m, d)
        s.mj.mj_referenceConstraint(m, d)

    def summary(self):
        return {
            "enabled": self.enabled, "seed": self.seed,
            "event_config": self.events, "observation_noise_config": self.sim.env.get("noise", {}),
            "startup_samples": self.startup_samples,
            "actuator_delay_enabled": False, "periodic_pushes_enabled": False,
            "contact_updates": self.contact_updates,
            "contact_mapping": "static/dynamic friction switched at 0.01 m/s; restitution mapped to compliant contact damping",
            "physics_limitation": "Matching ranges and event lifecycles; MuJoCo and PhysX contact responses and RNG sequences differ",
        }
