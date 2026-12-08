"""The simulator side: our seated driver in mjlab (MuJoCo Warp), used only as a physics stepper - no reward /
termination / command managers, auto_reset off (supermimic_paket/supermimic/simenv.py). The training loop ends
episodes itself (core.Task) and writes the reference start state.

Control: 4 ms physics x 5 = 50 Hz, the rate of the motion clips. Actions are raw muscle actions; the env's action term
maps them to excitations (sigmoid, myo_core/common/action.py). No domain randomization yet (the paper's sim context
xi is left out).
"""
from __future__ import annotations

import torch

from mjlab.actuator import XmlActuatorCfg
from mjlab.actuator.actuator import TransmissionType
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.viewer.viewer_config import ViewerConfig

import myo_core.common as myo

from .core import LEG_JOINTS, MODEL, Layout, MotionLib, load_model

ENTITY = "driver"
TIMESTEP, DECIMATION = 0.004, 5
JOINT_NOISE = 0.05  # rad, uniform start-state noise on the body joints (BeyondMimic: 0.1 on a robot)
# a start foot deeper than this in the car (floor, firewall, pedal pads) gets its leg back without noise: the
# reference start pose already has the left heel ~2 cm in car_floor, the noise made it ~3 cm in some starts and the
# foot stayed wedged for the whole clip, leg muscles at full activation, knee 4-10 deg where the clip moves 35
# (R4/R5/R7 of fahren_abbiegen_links_mit_halt, v13-v18); at <= 2.2 cm it freed itself within ~1 s
FOOT_PEN_MAX = 0.025


def make_cfg(num_envs: int, spec_fn, muscles: list[str]) -> ManagerBasedRlEnvCfg:
    cfg = ManagerBasedRlEnvCfg(decimation=DECIMATION, scene=SceneCfg(num_envs=num_envs),
                               sim=SimulationCfg(mujoco=MujocoCfg(timestep=TIMESTEP)), episode_length_s=1e6)
    cfg.sim.nconmax = 96  # two hands gripping the rim need ~67 contact candidates per env (driver_touch)
    cfg.auto_reset = False
    cfg.scene.entities[ENTITY] = EntityCfg(
        spec_fn=spec_fn,
        articulation=EntityArticulationInfoCfg(actuators=(
            XmlActuatorCfg(target_names_expr=tuple(muscles), transmission_type=TransmissionType.TENDON),)))
    cfg.actions["muscles"] = myo.MyoMuscleActivationActionCfg(entity_name=ENTITY, actuator_names=muscles)
    cfg.observations = {"actor": ObservationGroupCfg(terms={"t": ObservationTermCfg(
        func=lambda env: torch.zeros(env.num_envs, 1, device=env.device))})}
    cfg.viewer = ViewerConfig(origin_type=ViewerConfig.OriginType.WORLD, lookat=(0.3, 0.0, 0.6), distance=1.7,
                              elevation=-15.0, azimuth=215.0)
    return cfg


class SimEnv:
    def __init__(self, num_envs: int, device: str = "cuda:0", model: str = MODEL, body: str = "mobl"):
        spec, m = load_model(model, body)
        for k in list(spec.keys):  # the start state is written by reset(); mjlab adds its own key
            spec.delete(k)
        if body == "fullbody":  # built in Python (fullbody.py); its XML does not load back (myo_sim's duplicate
            def spec_fn():      # default class names), so mjlab gets a factory instead of the zipped XML
                s = load_model(model, body)[0]
                for k in list(s.keys):
                    s.delete(k)
                return s
        else:
            payload = myo.mjspec_to_string(spec, model)
            spec_fn = lambda: myo.mjspec_from_string(payload)  # noqa: E731
        self.lay = Layout(m)
        self.muscles = [m.tendon(m.actuator_trnid[i, 0]).name for i in range(m.nu)]  # model actuator order
        self.env = ManagerBasedRlEnv(make_cfg(num_envs, spec_fn, self.muscles), device=device)
        self.n, self.device = num_envs, device
        self.robot = self.env.scene[ENTITY]
        ix = self.robot.indexing
        ids, _ = self.robot.find_joints(self.lay.ind, preserve_order=True)
        self.jq, self.jv = ix.joint_q_adr[ids].long(), ix.joint_v_adr[ids].long()
        self.body_ids = torch.tensor(self.robot.find_joints(self.lay.body_ind, preserve_order=True)[0], device=device)
        self.dt = self.env.step_dt
        self.n_sub, self.dt_sub = DECIMATION, TIMESTEP
        mjm = self.env.sim.mj_model
        assert [mjm.tendon(mjm.actuator_trnid[i, 0]).name.split("/")[-1] for i in range(mjm.nu)] == self.muscles
        gname = lambda g: mjm.geom(g).name.split("/")[-1]  # noqa: E731
        bname = lambda g: mjm.body(mjm.geom_bodyid[g]).name.split("/")[-1]  # noqa: E731
        self.foot_g = torch.tensor([bname(g).rsplit("_", 1)[0] in ("toes", "calcn", "talus") for g in range(mjm.ngeom)],
                                   device=device)
        self.car_g = torch.tensor([gname(g).startswith("car_") or "pedal" in gname(g) for g in range(mjm.ngeom)],
                                  device=device)
        self.unstick = False  # train --unstick: FOOT_PEN_MAX check at reset (off: evaluations as before)
        self.n_unstuck = 0  # starts whose leg noise was dropped (FOOT_PEN_MAX)

    def foot_pen(self):
        """Per env: deepest penetration (m, >= 0) of a foot geom into the car, from the last forward."""
        d = self.env.sim.data
        n = int(d.nacon[0])
        c = d.contact
        g, dist, w = c.geom[:n].long(), c.dist[:n], c.worldid[:n].long()
        hit = (self.foot_g[g[:, 0]] & self.car_g[g[:, 1]]) | (self.foot_g[g[:, 1]] & self.car_g[g[:, 0]])
        pen = torch.zeros(self.n, device=self.device)
        return pen.scatter_reduce(0, w[hit], (-dist[hit]).clamp(min=0), "amax")

    @property
    def mj_model(self):
        return self.env.sim.mj_model

    def state(self):
        d = self.env.sim.data
        # d.act[:] not d.act: mjlab's TorchArray only unwraps top-level args, inside a list torch.cat recurses forever
        return torch.cat([d.qpos[:, self.jq], d.qvel[:, self.jv], d.act[:]], -1).float()

    def step(self, action):
        self.env.step(action)
        return self.state()

    def kick(self, ids, vel: float):
        """A push: uniform noise of +-vel rad/s on the body joint velocities of envs ids."""
        if ids.numel() == 0:
            return
        qv = self.robot.data.joint_vel[ids][:, self.body_ids]
        qv = qv + torch.empty_like(qv).uniform_(-vel, vel)
        self.robot.write_joint_velocity_to_sim(qv, joint_ids=self.body_ids, env_ids=ids)
        self.env.sim.forward()

    def reset(self, ids, lib: MotionLib, idx, rsi: bool = True, noise: float = JOINT_NOISE):
        """Episode start at global reference frame idx[ids]: all joints (dependent ones as converted) and their
        velocities from the clip, muscles relaxed (act 0), start-state noise (+-noise rad) on the independent body
        joints."""
        if ids.numel() == 0:
            return
        self.env.reset(env_ids=ids)
        i = idx[ids]
        names = lib.joint_names
        jid = torch.tensor(self.robot.find_joints(names, preserve_order=True)[0], device=self.device)
        qp, qv = lib.q_all[i].clone(), lib.qd_all[i].clone()
        if rsi:
            body = torch.tensor([names.index(n) for n in self.lay.body_ind], device=self.device)
            qp[:, body] += torch.empty(len(ids), len(body), device=self.device).uniform_(-noise, noise)
        lim = self.robot.data.soft_joint_pos_limits[ids][:, jid]
        qp = torch.clip(qp, lim[..., 0], lim[..., 1])
        self._write(ids, qp, qv, jid)
        if rsi and self.unstick:
            stuck = self.foot_pen()[ids] > FOOT_PEN_MAX
            if stuck.any():
                leg = torch.tensor([n.rsplit("_", 1)[0] in LEG_JOINTS for n in names], device=self.device)
                q0 = torch.clip(lib.q_all[i], lim[..., 0], lim[..., 1])
                qp = torch.where(stuck[:, None] & leg, q0, qp)
                self._write(ids, qp, qv, jid)
                self.n_unstuck += int(stuck.sum())

    def _write(self, ids, qp, qv, jid):
        self.robot.write_joint_state_to_sim(qp, qv, joint_ids=jid, env_ids=ids)
        self.robot.reset(env_ids=ids)
        self.env.scene.write_data_to_sim()
        self.env.sim.data.act[ids] = 0.0
        self.env.sim.forward()


class CpuSimEnv:
    """SimEnv's interface on plain MuJoCo (CPU), one env: the game / demo without the GPU. Same model (keys removed)
    and options as mjlab's (MujocoCfg with TIMESTEP), same action mapping (sigmoid(5 (a - 0.5)) held over the
    DECIMATION substeps). Not bit-equal to MuJoCo Warp; ~0.7 ms per physics step on one core (2026-11-30)."""

    def __init__(self, num_envs: int = 1, device: str = "cpu", model: str = MODEL, body: str = "mobl"):
        import mujoco
        import numpy as np
        assert num_envs == 1, "CpuSimEnv: one env"
        torch.set_num_threads(1)  # one env of tiny tensors: 15 ms per control step on 1 thread, 21 ms on 14
        spec, _ = load_model(model, body)
        for k in list(spec.keys):
            spec.delete(k)
        self.m = spec.compile()
        MujocoCfg(timestep=TIMESTEP).apply(self.m)
        self.d = mujoco.MjData(self.m)
        self._mj, self._np = mujoco, np
        self.lay = Layout(self.m)
        self.n, self.device = 1, device
        self.jq = np.array([self.m.joint(n).qposadr[0] for n in self.lay.ind])
        self.jv = np.array([self.m.joint(n).dofadr[0] for n in self.lay.ind])
        self.dt = TIMESTEP * DECIMATION
        self.n_sub, self.dt_sub = DECIMATION, TIMESTEP
        self.unstick, self.n_unstuck = False, 0

    @property
    def mj_model(self):
        return self.m

    def state(self):
        d = self.d
        s = self._np.concatenate([d.qpos[self.jq], d.qvel[self.jv], d.act])
        return torch.as_tensor(s, dtype=torch.float32, device=self.device)[None]

    def step(self, action):
        a = action[0].detach().double().cpu().numpy()
        self.d.ctrl[:] = 1.0 / (1.0 + self._np.exp(-5.0 * (a - 0.5)))
        for _ in range(DECIMATION):
            self._mj.mj_step(self.m, self.d)
        return self.state()

    def reset(self, ids, lib: MotionLib, idx, rsi: bool = True, noise: float = JOINT_NOISE):
        if ids.numel() == 0:
            return
        m, d, np = self.m, self.d, self._np
        i = int(idx[ids][0])
        names = lib.joint_names
        qp, qv = lib.q_all[i].double().cpu().numpy().copy(), lib.qd_all[i].double().cpu().numpy()
        if rsi:
            body = [names.index(n) for n in self.lay.body_ind]
            qp[body] += np.random.uniform(-noise, noise, len(body))
        self._mj.mj_resetData(m, d)
        for k, n in enumerate(names):
            j = m.joint(n)
            v = np.clip(qp[k], *j.range) if m.jnt_limited[j.id] else qp[k]
            d.qpos[j.qposadr[0]], d.qvel[j.dofadr[0]] = v, qv[k]
        d.act[:] = 0.0
        self._mj.mj_forward(m, d)
