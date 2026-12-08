"""Myo Driver Studio clips (myofullbody in the studio's BMW rig, 50 Hz) -> motion npz on our driver model
(mobl_arms_hand_driver_myouser.xml: rigid thorax + pelvis, MoBL arms, myoLegs, our cockpit).

Our cockpit and seated driver are built from the studio rig (same car frame, pivots, travels, pelvis, mean
shoulder-girdle pose), but our upper body is rigid (no spine), so joints are not just copied:
  * joints copied by name (myo_sim right-arm names carry "_r") = warm start + posture prior of the IK
  * cockpit joints from the studio controls (fraction of travel -> our joint range; steering in rad, unclipped)
  * palm orientation: the studio palm frame (FK of its myofullbody, same bone-landmark construction)
  * hand palm / foot ball+heel targets: the studio's effector positions, moved by the displacement of the
    control they are near (wheel rim, shifter knob, handbrake grip, pedal pads; all evaluated at the current
    control values in both rigs), else by the seat (H-point) displacement; smooth distance weights
  * damped least squares with posture regularisation, warm-started from the previous frame; couplings applied
Output keys (SuperMimic MotionLib names, fixed base so no root_*): fps, joint_names, joint_pos, joint_vel,
body_names, body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w, car_controls, car_control_names, ik_err.

Run: .venv/Scripts/python.exe -I myo_user/simhive/driver/convert_studio_clips.py \
        --src supermimic_paket/motion_studio/exports/driver --rig supermimic_paket/motion_studio/assets/car/bmw_m3_e92/rig.json \
        --dst data/myo_driver_npz --myo_sim <myo_sim v0.2.5 checkout>
"""
import argparse
import glob
import json
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seated_keyframe import ARM, LEG, MODEL, apply_couplings  # noqa: E402

SIGMA = 0.06       # m, width of the control-attachment weights
W_BASE = 0.05      # weight of the seat displacement (fallback for free limbs)
DAMP = 1e-3        # DLS step damping (m^2 per rad^2)
LAM = 1e-5         # posture weight towards the prior: 1 rad deviation costs as much as ~3 mm of target error
PEN_TOL = 0.002     # m of hand-in-car penetration tolerated (pushed out beyond that, like the sim contacts)
HAND = ["cmc_abduction", "cmc_flexion", "mp_flexion", "ip_flexion"] + [f"{j}{k}_flexion" for k in (2, 3, 4, 5)
                                                                     for j in ("mcp", "pm", "md")]
FINGER_ITERS = 20  # finger/thumb-only push-out iterations after the IK
POS_ONLY = 10      # extra position-only IK iterations when a hand is still > 1 cm off
DAMP_ROT = 1e-2    # DLS damping of the palm-orientation step (rad^2), solved in the null space of the position targets


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def palm_frame(P, wrist, prox):
    """Palm frame from bone origins (same construction on both skeletons): x wrist -> mean MCP, y index -> little
    side (orthogonalised), z = x cross y. P(name) -> position; prox(k) -> name of the k-th proximal phalanx."""
    f = unit(np.mean([P(prox(k)) for k in (2, 3, 4, 5)], 0) - P(wrist))
    a = P(prox(2)) - P(prox(5))
    a = unit(a - (a @ f) * f)
    return np.stack([f, a, np.cross(f, a)], 1)


def rotvec(R):
    """Rotation matrix -> rotation vector (axis * angle)."""
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    ang = np.arccos(c)
    return w * (0.5 if ang < 1e-6 else ang / (2 * np.sin(ang)))


class StudioHands:
    """Palm frames of the studio skeleton (myo_sim 0.2.5 myofullbody) in the car frame, from the clip qpos."""

    def __init__(self, myo_sim_dir):
        sys.path.insert(0, myo_sim_dir)
        import myo_sim
        self.m = myo_sim.load_spec("myofullbody").compile()
        self.d = mujoco.MjData(self.m)

    def frames(self, qpos):
        self.d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, self.d)
        P = lambda n: self.d.body(n).xpos  # noqa: E731
        return {s: palm_frame(P, f"capitate_{s}", lambda k: f"{k}proxph_{s}") for s in ("r", "l")}


def rot(axis, a):
    """Rotation matrix about unit axis by a."""
    x, y, z = unit(axis)
    c, s, C = np.cos(a), np.sin(a), 1 - np.cos(a)
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


class StudioRig:
    """Control points of the studio car (its car frame) at given controls, as myo_driver.py builds them."""

    def __init__(self, path):
        self.C = json.load(open(path))["controls"]
        st = self.C["steering"]
        self.wc, self.wn, self.wr = np.array(st["center"]), unit(st["axis"]), st["rim_radius"]
        self.pedal_sign = {}
        for k in ("pedal_gas", "pedal_brake", "pedal_clutch"):
            P = self.C[k]
            pad = np.array(P["pad"]) - P["pivot"]
            self.pedal_sign[k] = -1.0 if np.dot(np.cross(unit(P["axis"]), pad), -unit(P["pad_normal"])) < 0 else 1.0
        H = self.C["handbrake"]
        self.hb_sign = 1.0 if np.cross(unit(H["axis"]), np.array(H["grip"]) - H["pivot"])[2] > 0 else -1.0
        # full pedal stroke of the pad [m] (arc length): our pedals are mapped by stroke, not by range fraction
        self.stroke = {k.split("_")[1]: self.C[k]["travel"] * np.linalg.norm(np.array(self.C[k]["pad"]) - self.C[k]["pivot"])
                       for k in ("pedal_gas", "pedal_brake", "pedal_clutch")}

    def rim_dist(self, p):
        v = p - self.wc
        a = v @ self.wn
        return np.hypot(a, np.linalg.norm(v - a * self.wn) - self.wr)

    def points(self, c):
        """c = dict of controls -> {anchor: position}."""
        C, out = self.C, {}
        for k, key in (("pedal_gas", "gas"), ("pedal_brake", "brake"), ("pedal_clutch", "clutch")):
            P = C[k]
            R = rot(np.array(P["axis"]) * self.pedal_sign[k], c[key] * P["travel"])
            out[k] = P["pivot"] + R @ (np.array(P["pad"]) - P["pivot"])
        G = C["gear"]
        R = rot([0, 1, 0], c["gear_fore"] * G["fore_angle"]) @ rot([-1, 0, 0], c["gear_side"] * G["gate_angle"])
        out["shifter"] = G["pivot"] + R @ (np.array(G["knob"]) - G["pivot"])
        H = C["handbrake"]
        out["handbrake"] = H["pivot"] + rot(np.array(H["axis"]) * self.hb_sign, c["handbrake"] * H["travel"]) @ (
            np.array(H["grip"]) - H["pivot"])
        return out


class Ours:
    def __init__(self):
        spec = mujoco.MjSpec.from_file(str(MODEL))
        self.m = m = spec.compile()
        self.d = d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, m.key("seated").id)
        mujoco.mj_kinematics(m, d)
        self.qpos_seated = d.qpos.copy()
        self.jnames = [m.joint(j).name for j in range(m.njnt)]
        self.qadr = {n: m.jnt_qposadr[m.joint(n).id] for n in self.jnames}
        self.ik = ([j + s for s in ("_r", "_l") for j in LEG] + [j + s for s in ("", "_l") for j in ARM]
                   + [j + s for s in ("", "_l") for j in HAND])  # thumb + finger flexion: studio grip, opened where it cuts into the car
        # collidable hand/forearm geoms (subtrees of ulna / ulna_l) and the car geoms they must not penetrate
        sub = lambda root: {b for b in range(m.nbody) if any(  # noqa: E731
            a == m.body(root).id for a in self._ancestors(b))}
        arm_b, car_b = sub("ulna") | sub("ulna_l"), sub("car")
        coll = lambda g: m.geom_contype[g] or m.geom_conaffinity[g]  # noqa: E731
        self.hand_g = {g for g in range(m.ngeom) if coll(g) and m.geom_bodyid[g] in arm_b}
        self.car_g = {g for g in range(m.ngeom) if coll(g) and m.geom_bodyid[g] in car_b
                      and not m.geom(g).name.startswith("arm_plane_")}  # reach limits, not geometry (not in SuperMimic)
        self.ik_q = np.array([self.qadr[n] for n in self.ik])
        self.ik_v = np.array([m.joint(n).dofadr[0] for n in self.ik])
        self.hand_cols = np.array([i for i, n in enumerate(self.ik) if n.removesuffix("_l") in HAND])
        self.ik_rng = np.array([m.jnt_range[m.joint(n).id] for n in self.ik])
        self.arm_q = [np.array([self.qadr[j + s] for j in ARM]) for s in ("", "_l")]  # per arm
        self.arm_rng = [np.array([m.jnt_range[m.joint(j + s).id] for j in ARM]).T for s in ("", "_l")]
        # effector points, defined on the bones exactly like the studio's sites (at qpos0)
        d.qpos[:] = m.qpos0
        mujoco.mj_kinematics(m, d)
        self.eff = {}  # name -> (body id, local offset)
        self.palm = {}  # side -> (body id, palm frame in the body frame); MCs 2-5 are rigid with thirdmc
        for s, sfx in (("r", ""), ("l", "_l")):
            P = lambda n: d.body(n + sfx).xpos.copy()  # noqa: E731
            b = m.body("thirdmc" + sfx).id
            self.palm[s] = (b, d.xmat[b].reshape(3, 3).T @ palm_frame(P, "capitate", lambda k: f"proxph{k}"))
            wrist, mcps = P("capitate"), np.array([P(f"proxph{k}") for k in (2, 3, 4, 5)])
            f = unit(mcps.mean(0) - wrist)
            a = unit(P("proxph2") - P("proxph5"))
            z = unit(np.cross(a - (a @ f) * f, f))
            tip0 = P("distph3")
            for j in ("mcp3_flexion", "pm3_flexion", "md3_flexion"):
                d.qpos[self.qadr[j + sfx]] = 1.0
            mujoco.mj_kinematics(m, d)
            z = z if (P("distph3") - tip0) @ z > 0 else -z  # palm normal = direction the fingers curl to
            d.qpos[:] = m.qpos0
            mujoco.mj_kinematics(m, d)
            self._site(f"grip_{s}", "thirdmc" + sfx, wrist + 0.6 * (mcps.mean(0) - wrist) + 0.03 * z)
            toes, calcn = m.body(f"toes_{s}").id, m.body(f"calcn_{s}").id
            sole = min(d.geom_xpos[g][2] - m.geom_size[g][0] for g in range(m.ngeom)
                       if m.geom_bodyid[g] in (toes, calcn) and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE)
            for nm, b in ((f"ball_{s}", toes), (f"heel_{s}", calcn)):
                p = d.xpos[b].copy()
                p[2] = sole
                self._site(nm, m.body(b).name, p)

    def _ancestors(self, b):
        while True:
            yield b
            if b == 0:
                return
            b = self.m.body_parentid[b]

    def contact_rows(self, jp):
        """Hand geoms inside car geoms -> rows (normal Jacobian, push-out distance) for the IK."""
        m, d = self.m, self.d
        mujoco.mj_collision(m, d)
        J, e = [], []
        for c in d.contact[:d.ncon]:
            g1, g2 = c.geom
            if c.dist >= -PEN_TOL:
                continue
            if g1 in self.hand_g and g2 in self.car_g:
                g, sgn = g1, -1.0  # normal points from geom1 to geom2: the hand (geom1) moves along -n
            elif g2 in self.hand_g and g1 in self.car_g:
                g, sgn = g2, 1.0
            else:
                continue
            n = c.frame[:3]
            mujoco.mj_jac(m, d, jp, None, c.pos, m.geom_bodyid[g])
            J.append(sgn * n @ jp[:, self.ik_v])
            e.append(-c.dist - PEN_TOL)
        return J, e

    def _site(self, name, body, p):
        b = self.m.body(body).id
        self.eff[name] = (b, self.d.xmat[b].reshape(3, 3).T @ (p - self.d.xpos[b]))

    def eff_pos(self, name):
        b, off = self.eff[name]
        return self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ off

    def set_controls(self, c, stroke):
        q, a, rng = self.d.qpos, self.qadr, lambda n: self.m.jnt_range[self.m.joint(n).id]
        q[a["steering"]] = c["steer"]
        for k in ("gas", "brake", "clutch"):  # same pad travel as in the studio, within our range
            j, (lo, hi) = f"{k}_pedal", rng(f"{k}_pedal")
            off = self.d.site(f"grip_{k}_pedal").xpos - self.d.xpos[self.m.joint(j).bodyid]  # pivot -> pad
            ax = self.d.xaxis[self.m.joint(j).id]
            lever = np.linalg.norm(off - (off @ ax) * ax)
            full = hi if hi > 0 else lo  # pressing direction = the non-zero end of the range
            q[a[j]] = np.clip(np.sign(full) * c[k] * stroke[k] / lever, lo, hi)
        q[a["shifter_gear"]] = c["gear_fore"] * rng("shifter_gear")[1]
        q[a["shifter_select"]] = -c["gear_side"] * rng("shifter_select")[1] / 2  # side -2 (R) .. 1 -> 0.4 .. -0.2
        q[a["handbrake"]] = c["handbrake"] * rng("handbrake")[0]

    def anchors(self):
        d = self.d
        return {"wheel": d.body("steering_wheel").xpos.copy(), "shifter": d.site("grip_shifter").xpos.copy(),
                "handbrake": d.site("grip_handbrake").xpos.copy(), "pedal_gas": d.site("grip_gas_pedal").xpos.copy(),
                "pedal_brake": d.site("grip_brake_pedal").xpos.copy(),
                "pedal_clutch": d.site("grip_clutch_pedal").xpos.copy(),
                "seat": 0.5 * (d.body("femur_r").xpos + d.body("femur_l").xpos)}


def name_map(ours, theirs):
    """our joint -> index into the studio qpos (after the 7 free-joint values)."""
    idx = {n: i for i, n in enumerate(theirs[1:])}  # theirs[0] = 'root'
    out = {}
    for n in ours:
        for cand in (n, n + "_r"):
            if cand in idx:
                out[n] = 7 + idx[cand]
                break
    return out


def displacement(p, their_pts, rig, delta, keys):
    """Weighted displacement for a studio point p near the controls `keys` (+ the seat)."""
    w = {"seat": W_BASE}
    for k in keys:
        dist = rig.rim_dist(p) if k == "wheel" else np.linalg.norm(p - their_pts[k])
        w[k] = np.exp(-(dist / SIGMA) ** 2)
    tot = sum(w.values())
    return sum(w[k] * delta[k] for k in w) / tot


def convert(path, rig, o, jmap, hands, iters=30, warm=True, lam=LAM, damp=DAMP, arm_prior="seated"):
    s = np.load(path, allow_pickle=True)
    n, fps = len(s["t"]), float(s["fps"])
    cn = [str(x) for x in s["car_control_names"]]
    m, d = o.m, o.d
    copy_ours = np.array([o.qadr[k] for k in jmap])
    copy_theirs = np.array(list(jmap.values()))
    rng = np.array([m.jnt_range[m.joint(k).id] if m.jnt_limited[m.joint(k).id] else (-np.inf, np.inf) for k in jmap])
    lo, hi = rng[:, 0], rng[:, 1]

    d.qpos[:] = o.qpos_seated
    Q, err, pen = np.zeros((n, m.nq)), np.zeros((n, 8)), np.zeros(n)
    names = ["grip_r", "grip_l", "ball_r", "heel_r", "ball_l", "heel_l"]
    for t in range(n):
        c = dict(zip(cn, s["car_controls"][t]))
        prior = o.qpos_seated.copy()
        prior[copy_ours] = s["qpos"][t, copy_theirs]
        # myofullbody's ranges are wider than ours (e.g. shoulder_rot up to 1.74 vs 0.35): clip
        prior[copy_ours] = np.clip(prior[copy_ours], lo, hi)
        if arm_prior == "seated":
            for aq in o.arm_q:
                prior[aq] = o.qpos_seated[aq]
        elif arm_prior == "hybrid":  # studio arm unless it sits on one of our limits (its twisted branch)
            for aq, (alo, ahi) in zip(o.arm_q, o.arm_rng):
                if np.any(prior[aq] <= alo + 1e-3) or np.any(prior[aq] >= ahi - 1e-3):
                    prior[aq] = o.qpos_seated[aq]
        d.qpos[:] = prior
        if t > 0 and warm:
            d.qpos[o.ik_q] = Q[t - 1][o.ik_q]
        o.set_controls(c, rig.stroke)
        apply_couplings(m, d)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        ours_pts, their_pts = o.anchors(), rig.points(c)
        their_pts["wheel"] = rig.wc
        their_pts["seat"] = s["hpoint_pos"][t]
        delta = {k: ours_pts[k] - their_pts[k] for k in ours_pts}
        tgt = {}
        for side in ("r", "l"):
            p = s[f"site_grip_{side}"][t]
            tgt[f"grip_{side}"] = p + displacement(p, their_pts, rig, delta, ("wheel", "shifter", "handbrake"))
            pb, ph = s[f"site_ball_{side}"][t], s[f"site_heel_{side}"][t]
            dv = displacement(pb, their_pts, rig, delta, ("pedal_gas", "pedal_brake", "pedal_clutch"))
            tgt[f"ball_{side}"], tgt[f"heel_{side}"] = pb + dv, ph + dv  # foot moved rigidly
        Rc = d.body("car").xmat.reshape(3, 3)
        rtgt = {k: Rc @ R for k, R in hands.frames(s["qpos"][t]).items()}  # same car frame in both rigs
        qp = prior[o.ik_q]
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for it in range(iters + POS_ONLY):
            J, e = [], []
            for k in names:
                b, off = o.eff[k]
                x = o.eff_pos(k)
                mujoco.mj_jac(m, d, jp, None, x, b)
                J.append(jp[:, o.ik_v].copy())
                e.append(tgt[k] - x)
            Jr, er = [], []
            for side, (b, Roff) in o.palm.items():
                mujoco.mj_jacBody(m, d, None, jr, b)
                Jr.append(jr[:, o.ik_v].copy())
                er.append(rotvec(rtgt[side] @ (d.xmat[b].reshape(3, 3) @ Roff).T))
            J, e, Jr, er = np.vstack(J), np.concatenate(e), np.vstack(Jr), np.concatenate(er)
            if it == iters and max(np.linalg.norm(e[:3]), np.linalg.norm(e[3:6])) < 0.01:
                break  # hands on target: no position-only fallback needed
            # positions first (DLS + posture prior); palm orientation only in their null space, so it never pulls a
            # hand off the rim (our shoulder_rot stops at 0.35 rad, the studio arm turns to 1.7 at full lock)
            I = np.eye(len(o.ik))
            dq = np.linalg.solve(J.T @ J + (damp + lam) * I, J.T @ e + lam * (qp - d.qpos[o.ik_q]))
            N = I - J.T @ np.linalg.solve(J @ J.T + damp * np.eye(len(e)), J)
            JrN = Jr @ N
            if it < iters:  # last POS_ONLY iterations: positions only (where the studio palm pose is out of reach)
                dq += N @ np.linalg.solve(JrN.T @ JrN + DAMP_ROT * I, JrN.T @ (er - Jr @ dq))
            d.qpos[o.ik_q] = np.clip(d.qpos[o.ik_q] + dq, o.ik_rng[:, 0], o.ik_rng[:, 1])
            apply_couplings(m, d)
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
        # finger/thumb clean-up: open them out of the car (they move neither the grip point nor the palm frame)
        for _ in range(FINGER_ITERS):
            Jc, ec = o.contact_rows(jp)
            if not Jc:
                break
            Jc = np.array(Jc)[:, o.hand_cols]
            dq = np.linalg.solve(Jc.T @ Jc + damp * np.eye(Jc.shape[1]), Jc.T @ np.array(ec))
            hq = o.ik_q[o.hand_cols]
            d.qpos[hq] = np.clip(d.qpos[hq] + dq, o.ik_rng[o.hand_cols, 0], o.ik_rng[o.hand_cols, 1])
            apply_couplings(m, d)
            mujoco.mj_kinematics(m, d)
        Q[t] = d.qpos
        Jc, ec = o.contact_rows(jp)
        pen[t] = max(ec, default=-PEN_TOL) + PEN_TOL
        err[t, :6] = [np.linalg.norm(o.eff_pos(k) - tgt[k]) for k in names]
        err[t, 6:] = [np.linalg.norm(rotvec(rtgt[sd] @ (d.xmat[b].reshape(3, 3) @ Ro).T)) for sd, (b, Ro) in o.palm.items()]
    st = body_states(m, d, Q, fps)
    f32 = lambda a: a.astype(np.float32)  # noqa: E731
    return dict(fps=[fps], joint_names=np.array(o.jnames), **st, car_controls=f32(s["car_controls"]),
                car_control_names=np.array(cn), ik_err=f32(err), ik_err_names=np.array(names + ["palm_rot_r", "palm_rot_l"]),
                hand_pen=f32(pen))


def body_states(m, d, Q, fps):
    """Joint velocities and world body states of a joint trajectory (fixed base: world frame = the model's)."""
    n, nb = len(Q), m.nbody
    V = np.gradient(Q, 1.0 / fps, axis=0)
    bp, bq, bv, bw = (np.zeros((n, nb, 3)), np.zeros((n, nb, 4)), np.zeros((n, nb, 3)), np.zeros((n, nb, 3)))
    vel = np.zeros(6)
    for t in range(n):
        d.qpos[:], d.qvel[:] = Q[t], V[t]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_comVel(m, d)
        bp[t], bq[t] = d.xpos, d.xquat
        for b in range(nb):
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, vel, 0)  # world-aligned, [ang, lin]
            bw[t, b], bv[t, b] = vel[:3], vel[3:]
    f32 = lambda a: a.astype(np.float32)  # noqa: E731
    return dict(joint_pos=f32(Q), joint_vel=f32(V), body_names=np.array([m.body(b).name for b in range(nb)]),
                body_pos_w=f32(bp), body_quat_w=f32(bq), body_lin_vel_w=f32(bv), body_ang_vel_w=f32(bw))


class Fullbody:
    """The studio skeleton in our cockpit (myo_core/supermimic/fullbody.py): no retargeting, joints copied by name."""

    def __init__(self):
        sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
        from myo_core.supermimic.fullbody import build_spec  # noqa: PLC0415
        self.m = build_spec().compile()
        self.d = mujoco.MjData(self.m)
        self.jnames = [self.m.joint(j).name for j in range(self.m.njnt)]
        self.qadr = {n: self.m.jnt_qposadr[self.m.joint(n).id] for n in self.jnames}

    set_controls = Ours.set_controls


def convert_fullbody(path, rig, fb):
    s = np.load(path, allow_pickle=True)
    n, fps = len(s["t"]), float(s["fps"])
    cn = [str(x) for x in s["car_control_names"]]
    jmap = name_map(fb.jnames, [str(x) for x in s["joint_names"]])
    ours, theirs = np.array([fb.qadr[k] for k in jmap]), np.array(list(jmap.values()))
    Q = np.zeros((n, fb.m.nq))
    for t in range(n):
        fb.d.qpos[:] = 0
        fb.d.qpos[ours] = s["qpos"][t, theirs]
        mujoco.mj_kinematics(fb.m, fb.d)  # pedal sites at the current pose
        fb.set_controls(dict(zip(cn, s["car_controls"][t])), rig.stroke)
        Q[t] = fb.d.qpos
    return dict(fps=[fps], joint_names=np.array(fb.jnames), **body_states(fb.m, fb.d, Q, fps),
                car_controls=s["car_controls"].astype(np.float32), car_control_names=np.array(cn))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--rig", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--body", default="mobl", choices=("mobl", "fullbody"),
                   help="mobl: our MoBL driver (IK retargeting); fullbody: the studio skeleton (joints copied)")
    p.add_argument("--myo_sim", default="", help="mobl only: myo_sim v0.2.5 checkout (the studio skeleton), e.g. "
                   "git -C myo_user/simhive/myo_sim archive v0.2.5 | tar -x -C <dir>")
    p.add_argument("--names", default="", help="comma-separated clip names (default: all)")
    a = p.parse_args()
    rig = StudioRig(a.rig)
    files = sorted(glob.glob(os.path.join(a.src, "*.npz")))
    if a.names:
        files = [f for f in files if os.path.basename(f)[:-4] in a.names.split(",")]
    os.makedirs(a.dst, exist_ok=True)
    if a.body == "fullbody":
        fb = Fullbody()
        theirs = [str(x) for x in np.load(files[0], allow_pickle=True)["joint_names"]]
        print("not in the clips:", [k for k in fb.jnames if k not in name_map(fb.jnames, theirs)])
        for f in files:
            np.savez(os.path.join(a.dst, os.path.basename(f)), **convert_fullbody(f, rig, fb))
            print(os.path.basename(f)[:-4], flush=True)
        return
    o, hands = Ours(), StudioHands(a.myo_sim)
    jmap = name_map(o.jnames, [str(x) for x in np.load(files[0], allow_pickle=True)["joint_names"]])
    print(f"{len(jmap)} of {len(o.jnames)} joints copied by name; unmapped: "
          f"{[n for n in o.jnames if n not in jmap]}")
    os.makedirs(a.dst, exist_ok=True)
    smax = o.m.jnt_range[o.m.joint("steering").id][1]
    for f in files:
        out = convert(f, rig, o, jmap, hands)
        np.savez(os.path.join(a.dst, os.path.basename(f)), **out)
        e, st = out["ik_err"] * 100, np.abs(out["car_controls"][:, 0])
        print(f"{os.path.basename(f)[:-4]:42s} {len(e):5d} fr  IK err cm: hands mean {e[:, :2].mean():.1f} "
              f"p95 {np.percentile(e[:, :2], 95):.1f} | feet mean {e[:, 2:6].mean():.1f} p95 {np.percentile(e[:, 2:6], 95):.1f}"
              f" | palm rot deg mean {np.degrees(out['ik_err'][:, 6:]).mean():.0f} p95 {np.degrees(np.percentile(out['ik_err'][:, 6:], 95)):.0f}"
              f" | hand in car mm p95 {1000 * np.percentile(out['hand_pen'], 95):.0f} max {1000 * out['hand_pen'].max():.0f}"
              f"  steer>range {(st > smax).mean() * 100:.0f}%", flush=True)


if __name__ == "__main__":
    main()
