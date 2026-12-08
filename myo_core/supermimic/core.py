"""SuperMimic (arXiv 2610.28480) for the seated Myo driver: the pieces shared by the simulator and the imagination.
Adapted from supermimic_paket/supermimic/core.py (G1 / K1 robots) to a fixed-base, muscle-driven model:

    state s (2 NQ + NU)   q (NQ independent joints: 68 body + 7 car controls) | qd (NQ) | muscle activation (NU = 206)
    action                raw policy output a; muscle excitation u = sigmoid(5 (a - 0.5)) (myo_core/common/action.py)

* no root / anchor: the pelvis and thorax are welded to the seat, the world frame is the model's
* ``Kin``: differentiable forward kinematics of MuJoCo's tree (several hinge / slide joints per body, all at the body
  origin with qpos0 = 0 in this model - asserted), dependent joints from their polynomial couplings
* ``muscle_act``: MuJoCo's muscle activation dynamics (dyntype muscle, Euler), exact - the world model only learns
  the joints
* ``MotionLib``: the converted studio clips (myo_user/simhive/driver/convert_studio_clips.py, 50 Hz = control rate)
* ``Task``: observation, goal (K future reference frames), reward (BeyondMimic terms without root / anchor, joint
  velocity instead of body velocities), failure (mean tracked-body distance, the analogue of the fall test)
"""
from __future__ import annotations

import glob
import os

import mujoco
import numpy as np
import torch

MODEL = "myo_user/envs/myo/assets/arm/mobl_arms_hand_driver_myouser.xml"
CAR_JOINTS = ("steering", "clutch_pedal", "brake_pedal", "gas_pedal", "shifter_select", "shifter_gear", "handbrake")
VISUAL_ONLY = ("car_interior_ref", "car_driver_seat")
_ARM = ("humerus", "ulna", "lunate", "thirdmc", "distph3", "distal_thumb")
_CONTROLS = ("steering_wheel", "clutch_pedal", "brake_pedal", "gas_pedal", "shifter", "handbrake")
_LEGS = ("tibia_r", "calcn_r", "toes_r", "tibia_l", "calcn_l", "toes_l")
LEG_JOINTS = ("hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle", "subtalar_angle", "mtp_angle")
TRACKED = (*_ARM, *(b + "_l" for b in _ARM), *_LEGS, *_CONTROLS)
# the studio skeleton (fullbody.py): myo_sim names (right arm "_r"), plus the now movable torso and head
# all five fingertips: with only distph3 + thumb tracked, fingers 2/4/5 had no target, the hand never closed around
# knob and wheel (knob contact 60 % while the clip shifts, hands off the wheel 39 % of a 3-point turn, ckpt it10000)
_FINGERS = ("distph2", "distph4", "distph5")
TRACKED_FULLBODY = (*(b + s for s in ("_r", "_l") for b in (*_ARM, *_FINGERS)), *_LEGS, "torso", "head", *_CONTROLS)
BODIES = ("mobl", "fullbody")


def tracked(body: str = "mobl"):
    return TRACKED_FULLBODY if body == "fullbody" else TRACKED
SLOPE = 5.0  # excitation = sigmoid(SLOPE (a - 0.5)), as MyoMuscleActivationAction


def excitation(a):
    return torch.sigmoid(SLOPE * (a - 0.5))


# --------------------------------------------------------------------------------------------------- quaternion utils
def qmul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def qconj(q):
    return q * q.new_tensor([1.0, -1.0, -1.0, -1.0])


def qrot(q, v):
    w, u = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def q_from_axis_angle(axis, angle):
    h = 0.5 * angle.unsqueeze(-1)
    return torch.cat([torch.cos(h), axis * torch.sin(h)], -1)


def q_log(q):
    q = torch.where(q[..., :1] < 0, -q, q)
    s = q[..., 1:].norm(dim=-1, keepdim=True)
    th = 2.0 * torch.atan2(s, q[..., :1])
    k = torch.where(s > 1e-6, th / s.clamp(min=1e-6), 2.0 + s * s / 3.0)
    return q[..., 1:] * k


def q_err(a, b):
    """Rotation angle between a and b, smooth."""
    return (q_log(qmul(a, qconj(b))).square().sum(-1) + 1e-12).sqrt()


# --------------------------------------------------------------------------------------------------------- the model
def load_model(path: str = MODEL, body: str = "mobl"):
    """(spec, model) of the driver without the visual-only interior and the arm reach planes. body "mobl": our MoBL
    driver (keyframe "seated"); "fullbody": the studio skeleton in our cockpit (fullbody.py, no keyframes)."""
    assert body in BODIES, body
    if body == "fullbody":
        from .fullbody import build_spec  # noqa: PLC0415
        spec = build_spec()
    else:
        spec = mujoco.MjSpec.from_file(path)
    for n in VISUAL_ONLY:
        if spec.geom(n) is not None:
            spec.delete(spec.geom(n))
        spec.delete(spec.mesh(n))
    # the arm planes are crude reach limits of the driver_touch task, not car geometry: the studio clips (recorded in
    # the real interior) reach over the passenger seat above the roof plane (up to 15 cm) and past door / dash
    for n in ("door", "passenger", "dash", "roof"):
        spec.delete(spec.geom(f"arm_plane_{n}"))
    return spec, spec.compile()



def rest_pose(m: mujoco.MjModel, lay, lib, ck=None) -> list[float]:
    """Centre of the joint observation (q - q0): the checkpoint's own (saved since v14; the clip mean moves when clips
    are added or excluded, and a policy fed another centre drives badly), the MoBL keyframe "seated", else the mean
    reference pose."""
    if ck is not None and "q0" in ck:
        return [float(x) for x in ck["q0"]]
    if m.nkey and "seated" in [m.key(k).name for k in range(m.nkey)]:
        key = m.key("seated").qpos
        return [float(key[m.joint(n).qposadr[0]]) for n in lay.ind]
    return lib.q.mean(0).tolist()


class Layout:
    """Joint / actuator bookkeeping: independent joints (body + car, model order), couplings, muscles."""

    def __init__(self, m: mujoco.MjModel):
        dep = {}
        for e in range(m.neq):
            if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and m.eq_active0[e]:
                dep[int(m.eq_obj1id[e])] = (int(m.eq_obj2id[e]), m.eq_data[e, :5].copy())
        self.ind = [m.joint(j).name for j in range(m.njnt) if j not in dep]
        self.dep = {m.joint(j).name: (m.joint(i).name if i >= 0 else None, c) for j, (i, c) in dep.items()}
        self.body_ind = [n for n in self.ind if n not in CAR_JOINTS]
        self.nq, self.nu = len(self.ind), m.nu
        self.s_dim = 2 * self.nq + self.nu
        assert all(m.actuator_dyntype[i] == mujoco.mjtDyn.mjDYN_MUSCLE for i in range(m.nu))
        self.tau = m.actuator_dynprm[:, :2].copy()          # (NU, 2) activation / deactivation time constants
        assert np.all(m.actuator_dynprm[:, 2] == 0), "tausmooth > 0 not implemented"
        self.lim = np.array([m.jnt_range[m.joint(n).id] for n in self.ind])
        self.limited = np.array([bool(m.jnt_limited[m.joint(n).id]) for n in self.ind])

    def split(self, s):
        n = self.nq
        return s[..., :n], s[..., n:2 * n], s[..., 2 * n:]


def muscle_act(act, u, tau, dt: float, n: int):
    """MuJoCo's muscle activation dynamics (mju_muscleDynamics, tausmooth 0), n Euler substeps of dt at constant
    excitation u. tau (NU, 2) tensor."""
    u = u.clamp(0.0, 1.0)
    for _ in range(n):
        ac = act.clamp(0.0, 1.0)
        t_act = tau[:, 0] * (0.5 + 1.5 * ac)
        t_deact = tau[:, 1] / (0.5 + 1.5 * ac)
        du = u - act
        act = act + dt * du / torch.where(du > 0, t_act, t_deact).clamp(min=1e-10)
    return act


# ------------------------------------------------------------------------------------------------------ kinematics
class Kin:
    """Positions / orientations of selected bodies from the independent joint angles, differentiable. Only the bodies
    on the paths to the selected ones are evaluated, all bodies of one tree depth at once (body by body was ~1.5 ms
    of kernel launches per body); the joints of a body are slots, applied in MuJoCo's order (a missing slot is a
    zero-angle hinge = identity)."""

    def __init__(self, m: mujoco.MjModel, lay: Layout, bodies=TRACKED, device="cpu"):
        sel = [m.body(b).id for b in bodies]
        need = set()
        for b in sel:
            while b > 0:
                need.add(b)
                b = int(m.body_parentid[b])
        depth = {}
        for b in sorted(need):  # MuJoCo bodies are numbered parents first
            p = int(m.body_parentid[b])
            depth[b] = depth[p] + 1 if p in depth else 0
        order = sorted(need, key=lambda b: (depth[b], b))  # level by level
        pos_of = {b: i for i, b in enumerate(order)}
        f = lambda a, dt=torch.float32: torch.tensor(np.asarray(a), dtype=dt, device=device)  # noqa: E731
        # joint values: independent ones, then the dependent ones as polynomials of an independent one (or constant)
        ind = {n: i for i, n in enumerate(lay.ind)}
        dep = list(lay.dep)
        self.dep_src = f([ind[lay.dep[n][0]] if lay.dep[n][0] is not None else 0 for n in dep], torch.long)
        self.dep_on = f([lay.dep[n][0] is not None for n in dep])
        self.dep_c = f([lay.dep[n][1] for n in dep])                              # (ND, 5)
        col = {**ind, **{n: lay.nq + k for k, n in enumerate(dep)}}
        nj = max(int(m.body_jntnum[b]) for b in order)
        jcol, jaxis, jhinge = [], [], []                                          # (nb, nj) slots
        for b in order:
            c, ax, h = [], [], []
            for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
                t = m.jnt_type[j]
                assert t in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE), m.joint(j).name
                assert np.allclose(m.jnt_pos[j], 0) and m.qpos0[m.jnt_qposadr[j]] == 0, m.joint(j).name
                c.append(col[m.joint(j).name])
                ax.append(m.jnt_axis[j])
                h.append(t == mujoco.mjtJoint.mjJNT_HINGE)
            pad = nj - len(c)
            jcol.append(c + [lay.nq + len(dep)] * pad)                           # padding column: always 0
            jaxis.append(ax + [np.array([1.0, 0, 0])] * pad)
            jhinge.append(h + [True] * pad)
        jaxis = np.array(jaxis)
        K = np.zeros((*jaxis.shape[:2], 3, 3))                                   # cross-product matrices of the axes
        K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -jaxis[..., 2], jaxis[..., 1], -jaxis[..., 0]
        K -= np.swapaxes(K, -1, -2)
        self.jcol, self.jaxis, self.jhinge = f(jcol, torch.long), f(jaxis), f(jhinge)
        self.K, self.K2 = f(K), f(K @ K)
        self.pos = f(m.body_pos[order])
        R0 = np.zeros((len(order), 9))
        for i, b in enumerate(order):
            mujoco.mju_quat2Mat(R0[i], m.body_quat[b])
        self.rot = f(R0.reshape(-1, 3, 3))
        self.levels = []  # (start, end, parent positions in `order` or None, joint slots used on this level)
        for dlev in range(max(depth.values()) + 1):
            ids = [i for i, b in enumerate(order) if depth[b] == dlev]
            par = [pos_of.get(int(m.body_parentid[order[i]]), -1) for i in ids]
            assert dlev > 0 or all(p == -1 for p in par)
            used = max(int(m.body_jntnum[order[i]]) for i in ids)
            self.levels.append((ids[0], ids[-1] + 1, f(par, torch.long) if dlev > 0 else None, used))
        self.out = f([pos_of[b] for b in sel], torch.long)
        self.names = list(bodies)

    def __call__(self, q):
        """q (..., NQ) -> pos (..., nb, 3), rotation matrix (..., nb, 3, 3) of the selected bodies, world frame."""
        sh = q.shape[:-1]
        x = q[..., self.dep_src] * self.dep_on
        c = self.dep_c
        qd = c[:, 0] + c[:, 1] * x + c[:, 2] * x ** 2 + c[:, 3] * x ** 3 + c[:, 4] * x ** 4
        qf = torch.cat([q, qd, torch.zeros_like(q[..., :1])], -1)
        eye = torch.eye(3, device=q.device)
        P = R = None
        for a, b, par, used in self.levels:
            if par is None:
                p, r = self.pos[a:b].expand(*sh, -1, 3), self.rot[a:b].expand(*sh, -1, 3, 3)
            else:
                Rp = R[..., par, :, :]
                p = P[..., par, :] + (Rp @ self.pos[a:b, :, None])[..., 0]
                r = Rp @ self.rot[a:b]
            v = qf[..., self.jcol[a:b]]                                           # (..., n, nj)
            for k in range(used):
                vk, h = v[..., k], self.jhinge[a:b, k]
                slide = vk * (1 - h)
                p = p + (r @ self.jaxis[a:b, k, :, None])[..., 0] * slide[..., None]   # along the current axis
                th = (vk * h)[..., None, None]
                r = r @ (eye + torch.sin(th) * self.K[a:b, k] + (1 - torch.cos(th)) * self.K2[a:b, k])  # Rodrigues
            P = p if P is None else torch.cat([P, p], -2)
            R = r if R is None else torch.cat([R, r], -3)
        return P[..., self.out, :], R[..., self.out, :, :]


def rot_err2(Ra, Rb):
    """Squared rotation angle between rotation matrices, smooth: |Ra^T Rb - I|_F^2 / 2 = 4 sin^2(theta / 2)."""
    return 0.5 * ((Ra.transpose(-1, -2) @ Rb) - torch.eye(3, device=Ra.device)).square().sum((-1, -2))


# --------------------------------------------------------------------------------------------------- motion library
class MotionLib:
    """All npz clips of a directory (minus `exclude`) concatenated; frames are addressed by a global index."""

    def __init__(self, folder: str, lay: Layout, kin: Kin, fps: float, exclude=(), device="cpu"):
        files = [f for f in sorted(glob.glob(os.path.join(folder, "*.npz")))
                 if os.path.basename(f)[:-4] not in exclude]
        assert files, folder
        self.names = [os.path.basename(f)[:-4] for f in files]
        q, qd, qall, qdall, lens = [], [], [], [], []
        for f in files:
            d = np.load(f)
            assert abs(float(d["fps"][0]) - fps) < 1e-6, (f, d["fps"], fps)
            jn = [str(x) for x in d["joint_names"]]
            ii = [jn.index(n) for n in lay.ind]
            q.append(d["joint_pos"][:, ii])
            qd.append(d["joint_vel"][:, ii])
            qall.append(d["joint_pos"])
            qdall.append(d["joint_vel"])
            lens.append(len(d["joint_pos"]))
        self.joint_names = jn  # all joints, npz order (= model order), for writing the simulator state
        t = lambda a: torch.tensor(np.concatenate(a), dtype=torch.float32, device=device)  # noqa: E731
        self.q, self.qd, self.q_all, self.qd_all = t(q), t(qd), t(qall), t(qdall)
        with torch.no_grad():
            self.bp, self.bq = kin(self.q)  # tracked bodies (pos, rotation matrix) from our own FK
        if torch.cuda.is_available():  # the FK over all frames leaves ~40 MB/1000 frames cached (6.8 GB at 164k frames):
            torch.cuda.empty_cache()   # on Windows that spilled into shared memory, collect 150x slower
        self.lens = torch.tensor(lens, device=device)
        self.start = torch.cumsum(self.lens, 0) - self.lens
        self.end = self.start + self.lens
        self.clip_of = torch.repeat_interleave(torch.arange(len(lens), device=device), self.lens)
        self.total = int(self.lens.sum())

    def last(self, idx):
        return self.end[self.clip_of[idx]] - 1


# ------------------------------------------------------------------------------------- observation / goal / reward
K_GOAL = 10


class Task:
    """Analytic heads: observation, goal, reward, termination from a state (+ reference)."""

    W = dict(body_pos=1.0, body_ori=1.0, joint_vel=1.0, car=1.0, clutch=1.0, gear=1.0, steer=0.5, hbrake=0.5, gas=1.0,
             action_rate=-1.0, effort=-1.0, joint_limit=-2.0)
    SIG = dict(body_pos=0.05, body_ori=0.25, joint_vel=3.0)    # m, rad, rad/s; ori 0.4 left elbow / shoulder
    # swivel nearly free (elv_angle 28 deg RMS off, ckpt it10000); pos 0.1: the left palm slipped over the wheel rim
    # (5 cm towards the dash) mid-clip and stayed there, 7 cm on one hand cost ~2 % of the reward (ckpt it28000)
    R_MAX = 8.0                                                # sum of the positive terms
    # operating the car as the car model (motion_studio car_dynamics.py) sees it: small mean control errors still
    # stalled the engine (clutch 2-7 % off, abbiegen / stop_and_go / wenden, it50000), the mean error hid the bite.
    # clutch: engagement ((0.65 - pedal) / 0.4)^2 sim vs ref (only differs around the bite point); gear: the lever
    # in the reference's gate (>= 85 % in, side within 0.3) or in neutral like it; steer: wheel within ~6 deg.
    CTRL_SCALE = dict(clutch_pedal=-0.26229, shifter_gear=0.3, shifter_select=-0.22, handbrake=-0.4, gas_pedal=0.37127)  # joint at control 1 (eval_car)
    CLUTCH_FREE, CLUTCH_FULL, CLUTCH_SIG = 0.65, 0.25, 0.1
    GEAR_FORE, GEAR_SIDE, GEAR_SOFT = 0.85, 0.3, 0.03
    STEER_SIG, HBRAKE_SIG = 0.1, 0.1                           # rad, handbrake control (0..1)
    # gas (control 0..1): pulling away the policy gave 0.04-0.07 where the clip gives 0.12-0.14, clutch on time, so
    # the engine fell from 800 to 260 rpm at the bite point (stop_and_go stall, it54000); 8 % was 1 CAR_SIG
    GAS_SIG = 0.04
    # car controls (CAR_JOINTS order): error scale = 10 % of the travel, steering 0.2 rad. The control bodies sit
    # on their pivots, so body_pos never saw them and body_ori only weakly: the policy left the clutch untouched,
    # never shifted and turned the wheel 80 deg where the clip turns 450 (it14000 of driver_vae_v3).
    CAR_SIG = dict(steering=0.2, clutch_pedal=0.027, brake_pedal=0.022, gas_pedal=0.03, shifter_select=0.066,
                   shifter_gear=0.06, handbrake=0.04)
    CAR_FAIL = 3.0                                             # RMS car error (in CAR_SIG units) that ends an episode
    # a palm further than this from its reference ends an episode: the left palm drifted ~2 cm/s off the wheel rim
    # from ~5 s into a clip and came to rest behind it, 7 cm off, for the rest of the clip (training episodes last
    # ~2.5 s, the drift was never seen; ckpt it33000). Not in the reversing clips (pelvis turns, hands far off).
    PALM_FAIL = 0.06
    PALM_LAG, PALM_WIN, PALM_MAX = 0.1, 0.5, 0.15              # s, s, m: wider while the reference hand moves
    PALMS = ("thirdmc_l", "thirdmc_r")
    PALM_EXEMPT = ("fahren_rueckwaerts_flache_hand", "fahren_rueckwaerts_rangieren")
    # the handbrake does not end an episode in the belt clips: the right hand reached the grip but never pulled it
    # (abschnallen at 2.5 s, 10 CAR_SIG off), every episode ended there and the rest of the clip (hands off the
    # wheel to the belt) was never practised, the hands stayed on the wheel (it61000). The hbrake reward still asks.
    HBRAKE_FAIL_EXEMPT = ("fahren_ende_abschnallen", "fahren_vorbereitung_anschnallen_starten")
    # a foot further than its tolerance (as the palms, in the world frame) ends an episode: under start noise the left
    # foot sank off the clutch pad onto the floor (toes 12 cm below, 8 cm aside), the press went past it and the
    # engine stalled - 11 of 15 stalls, the body itself at 25 % of fail_dist (driver_fb_v13_robust it86000)
    # The feet track looser than the palms (median 4-5 cm off on the pedals, it86000), hence 10 cm, up to 20 cm while
    # the reference foot moves.
    FEET, FOOT_FAIL, FOOT_MAX = ("toes_l", "toes_r"), 0.10, 0.20
    # feet reward (W["feet"], off by default): exp(-(d/FOOT_SIG)^2) per toe, mean of the two; body_pos averages 32
    # bodies, a left foot 15-20 cm off the clutch pad hardly showed there. 8 cm: still a pull from 12-15 cm away.
    FOOT_SIG = 0.08

    def __init__(self, lay: Layout, kin: Kin, lib: MotionLib, q0, dt: float, fail_dist: float = 0.15, device="cpu"):
        self.lay, self.kin, self.lib, self.dt, self.fail_dist = lay, kin, lib, dt, fail_dist
        self.q0 = torch.as_tensor(q0, dtype=torch.float32, device=device)
        # joint-limit penalty beyond the hard limits only, body joints only: the studio clips sit on the limits
        # (shoulder_rot in most frames, IK-clipped; an engaged gear is the shifter's stop), a 0.95 soft range
        # penalised the reference itself (-1.2 / s)
        lim = torch.tensor(lay.lim, dtype=torch.float32, device=device)
        on = torch.tensor(lay.limited & np.isin(lay.ind, lay.body_ind), device=device)
        self.lim = torch.where(on[:, None], lim, torch.tensor([-1e6, 1e6], device=device))
        self.tau = torch.tensor(lay.tau, dtype=torch.float32, device=device)
        nq, nu = lay.nq, lay.nu
        self.obs_dim = 2 * nq + nu
        self.goal_frame = 2 * nq
        self.goal_dim = K_GOAL * self.goal_frame
        self.noise = torch.tensor([0.01] * nq + [0.5] * nq + [0.01] * nu, device=device)  # Table A.1 style
        self.car_i = torch.tensor([lay.ind.index(n) for n in CAR_JOINTS], device=device)
        self.car_sig = torch.tensor([self.CAR_SIG[n] for n in CAR_JOINTS], device=device)
        self.car_fail_w = torch.tensor([[float(not (j == "handbrake" and n in self.HBRAKE_FAIL_EXEMPT)) for j in CAR_JOINTS]
                                        for n in lib.names], device=device)
        self.palm_i = torch.tensor([kin.names.index(b) for b in self.PALMS if b in kin.names], dtype=torch.long,
                                   device=device)
        self.palm_on = torch.tensor([float(n not in self.PALM_EXEMPT) for n in lib.names], device=device)
        self.palm_tol = self._palm_tol(lib, dt, self.palm_i) if len(self.palm_i) else None
        # leg anchor (train --leg_free): leg_w fades the legs out of the body tracking (pos, ori, joint velocity, the
        # foot failure) so the pedal terms (clutch, gas, car) alone steer the legs; 1 = full tracking (eval)
        self.leg_w = torch.ones((), device=device)
        self.leg_b = torch.tensor([b in _LEGS for b in kin.names], device=device)
        self.leg_j = torch.tensor([n.rsplit("_", 1)[0] in LEG_JOINTS for n in lay.ind], device=device)
        self.foot_i = torch.tensor([kin.names.index(b) for b in self.FEET if b in kin.names], dtype=torch.long,
                                   device=device)
        self.foot_tol = self._palm_tol(lib, dt, self.foot_i, wheel=False,
                                                                   base=self.FOOT_FAIL, cap=self.FOOT_MAX) if len(self.foot_i) else None
        ci = {n: lay.ind.index(n) for n in ("steering", "clutch_pedal", "shifter_gear", "shifter_select", "handbrake", "gas_pedal")}
        self.ci = ci
        fore = lib.q[:, ci["shifter_gear"]] / self.CTRL_SCALE["shifter_gear"]
        side = lib.q[:, ci["shifter_select"]] / self.CTRL_SCALE["shifter_select"]
        gs = side.round().clamp(-2, 1)                         # reference gate: -2 R, -1 1/2, 0 3/4, 1 5/6
        self.ref_in_gear = (fore.abs() >= self.GEAR_FORE).float()
        self.ref_gate, self.ref_dir = gs, torch.sign(fore)
        self.ref_eng = self.engagement(lib.q[:, ci["clutch_pedal"]])

    def engagement(self, q_clutch):
        e = ((self.CLUTCH_FREE - q_clutch / self.CTRL_SCALE["clutch_pedal"]) / (self.CLUTCH_FREE - self.CLUTCH_FULL))
        return e.clamp(0, 1).square()

    def car_op(self, q, idx):
        """Car operation terms (0..1): clutch engagement, gear, steering, handbrake, gas as the car model sees them."""
        c = self.ci
        clutch = torch.exp(-((self.engagement(q[..., c["clutch_pedal"]]) - self.ref_eng[idx]) / self.CLUTCH_SIG) ** 2)
        fore = q[..., c["shifter_gear"]] / self.CTRL_SCALE["shifter_gear"]
        side = q[..., c["shifter_select"]] / self.CTRL_SCALE["shifter_select"]
        sg = lambda x: torch.sigmoid(x / self.GEAR_SOFT)  # noqa: E731
        in_gate = sg(fore * self.ref_dir[idx] - self.GEAR_FORE) * sg(self.GEAR_SIDE - (side - self.ref_gate[idx]).abs())
        neutral = sg(self.GEAR_FORE - fore.abs())
        g = self.ref_in_gear[idx]
        gear = g * in_gate + (1 - g) * neutral
        steer = torch.exp(-((q[..., c["steering"]] - self.lib.q[idx][..., c["steering"]]) / self.STEER_SIG) ** 2)
        hb = (q[..., c["handbrake"]] - self.lib.q[idx][..., c["handbrake"]]) / self.CTRL_SCALE["handbrake"]
        gas = (q[..., c["gas_pedal"]] - self.lib.q[idx][..., c["gas_pedal"]]) / self.CTRL_SCALE["gas_pedal"]
        return clutch, gear, steer, torch.exp(-(hb / self.HBRAKE_SIG) ** 2), torch.exp(-(gas / self.GAS_SIG) ** 2)

    def _palm_tol(self, lib, dt, bi, wheel=True, base=None, cap=None):
        """(frames, bodies bi) palm fail distance: PALM_FAIL at rest (the slow drift off the wheel), wider while the
        reference hand moves (PALM_LAG times its peak speed within +-PALM_WIN, up to PALM_MAX): reaches for the belt
        and hand-over-hand turns ended most episodes at 6 cm (wenden 72 %, anschnallen 69 % of frames off, it37000)."""
        v = torch.zeros(lib.bp.shape[0], len(bi), device=lib.bp.device)
        p = lib.bp[:, bi]
        if wheel and "steering_wheel" in self.kin.names:  # in the wheel frame: a hand turning the wheel counts as at rest
            w = self.kin.names.index("steering_wheel")
            p = torch.einsum("tji,tpj->tpi", lib.bq[:, w], p - lib.bp[:, w, None])
        for s, e in zip(lib.start.tolist(), lib.end.tolist()):
            sp = (p[s + 1:e] - p[s:e - 1]).norm(dim=-1) / dt
            v[s:e] = torch.cat([sp[:1], sp])
        w = round(self.PALM_WIN / dt)
        vmax = torch.zeros_like(v)
        for s, e in zip(lib.start.tolist(), lib.end.tolist()):  # running max, within the clip
            vmax[s:e] = torch.nn.functional.max_pool1d(v[s:e].T[None], 2 * w + 1, 1, w, ceil_mode=False)[0].T[:e - s]
        return ((base or self.PALM_FAIL) + self.PALM_LAG * vmax).clamp(max=cap or self.PALM_MAX)

    def obs(self, s):
        q, qd, act = self.lay.split(s)
        return torch.cat([q - self.q0, qd, 2 * act - 1], -1)

    def obs_noise(self, shape, device):
        return (torch.rand(*shape, self.obs_dim, device=device) * 2 - 1) * self.noise

    def goal(self, s, idx):
        """K future reference frames from global frame idx (clamped to the clip): joint positions relative to the
        current ones, joint velocities."""
        lib = self.lib
        k = torch.arange(K_GOAL, device=idx.device)
        fi = torch.minimum(idx[..., None] + k, lib.last(idx)[..., None])
        q = self.lay.split(s)[0]
        return torch.cat([lib.q[fi] - q[..., None, :], lib.qd[fi]], -1).flatten(-2)

    def tracking(self, s, idx, fk=None):
        lib = self.lib
        P, Q = fk if fk is not None else self.kin(self.lay.split(s)[0])
        d2 = (lib.bp[idx] - P).square().sum(-1)
        bw = torch.where(self.leg_b, self.leg_w, torch.ones_like(self.leg_w))
        jw = torch.where(self.leg_j, self.leg_w, torch.ones_like(self.leg_w))
        wmean = lambda x, w: (x * w).sum(-1) / w.sum()  # noqa: E731
        q = self.lay.split(s)[0]
        z2 = ((lib.q[idx][..., self.car_i] - q[..., self.car_i]) / self.car_sig).square()
        e_car = z2.mean(-1)
        fw = self.car_fail_w[lib.clip_of[idx]]  # car joints that count for the failure, per clip
        car_rms = ((z2 * fw).sum(-1) / fw.sum(-1) + 1e-12).sqrt()
        # palm: largest palm distance in units of its fail distance (1 = fail)
        palm = (((d2[..., self.palm_i] + 1e-12).sqrt() / self.palm_tol[idx]).amax(-1) * self.palm_on[lib.clip_of[idx]]
                if len(self.palm_i) else torch.zeros_like(e_car))
        if len(self.foot_i):  # feet count as palms (same ratio, same failure, same exempt clips: reversing, the left
            # foot off the clutch reference as the pelvis turns, 8 of 9 stalls there, driver_fb_v19_unstick it93000)
            palm = torch.maximum(palm, ((d2[..., self.foot_i] + 1e-12).sqrt() / self.foot_tol[idx]).amax(-1) * self.leg_w
                                 * self.palm_on[lib.clip_of[idx]])
        return dict(e_bp=wmean(d2, bw), e_bq=wmean(rot_err2(lib.bq[idx], Q), bw),
                    e_jv=wmean((lib.qd[idx] - self.lay.split(s)[1]).square(), jw),
                    dist=wmean((d2 + 1e-12).sqrt(), bw), e_car=e_car, car_rms=car_rms, palm=palm,
                    feet=torch.exp(-d2[..., self.foot_i] / self.FOOT_SIG ** 2).mean(-1) if len(self.foot_i)
                    else torch.zeros_like(e_car))

    def reward(self, s, u, last_u, idx, parts=False, fk=None):
        """u, last_u: excitations (0..1)."""
        t = self.tracking(s, idx, fk)
        q = self.lay.split(s)[0]
        lim = (q - self.lim[:, 1]).clamp(min=0).sum(-1) + (self.lim[:, 0] - q).clamp(min=0).sum(-1)
        W, S = self.W, self.SIG
        clutch, gear, steer, hbrake, gas = self.car_op(q, idx)
        terms = dict(clutch=W["clutch"] * clutch, gear=W["gear"] * gear, steer=W["steer"] * steer, hbrake=W["hbrake"] * hbrake,
                     gas=W["gas"] * gas,
                     body_pos=W["body_pos"] * torch.exp(-t["e_bp"] / S["body_pos"] ** 2),
                     body_ori=W["body_ori"] * torch.exp(-t["e_bq"] / S["body_ori"] ** 2),
                     joint_vel=W["joint_vel"] * torch.exp(-t["e_jv"] / S["joint_vel"] ** 2),
                     car=W["car"] * torch.exp(-t["e_car"]),
                     action_rate=W["action_rate"] * (u - last_u).square().mean(-1),
                     effort=W["effort"] * u.square().mean(-1),
                     joint_limit=W["joint_limit"] * lim)
        if W.get("feet"):
            terms["feet"] = W["feet"] * t["feet"]
        r = sum(terms.values()) * self.dt
        return (r, terms, t) if parts else r

    def failed(self, t, soft: float = 0.0, scale: float = 1.0):
        """Mean tracked-body distance above fail_dist, RMS car-control error above CAR_FAIL or a palm above PALM_FAIL; soft > 0:
        differentiable probability (sigmoid of the larger ratio, temperature soft). scale > 1: body and palm thresholds
        that much wider (train --fail_scale: room to recover from a push). Not the car: scaled too, the clutch got
        sloppy, stalls 10 -> 17.5 %, gear without clutch 0 -> 10 of 80 drives (driver_fb_v12_robust it74000-76000)."""
        ratio = torch.maximum(torch.maximum(t["dist"] / self.fail_dist, t["palm"]) / scale, t["car_rms"] / self.CAR_FAIL)
        if soft <= 0:
            return ratio > 1
        return torch.sigmoid((ratio - 1) / soft)
