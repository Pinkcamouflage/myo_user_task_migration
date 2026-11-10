"""Find a steering grip pose (joint angles) for both hands by optimisation, offline.

Run:  .venv/Scripts/python.exe -m myo_core.task.driver_touch.grip_pose [--out grip_pose.json] [--png DIR]

Right hand just above 3 o'clock, left hand just above 9 o'clock (HAND_UP): palm on the outer front of the rim, fingers
round the outer edge to the back, thumb over the front to the inner edge. Each skin capsule of
the hand gets a target angle round the rim tube and has to touch it without sinking in; the arm
and hand joints are solved by least squares. The result is scored with the training criterion
(_power_grip on real MuJoCo contacts) and written as {joint: angle}.
"""
import json
from argparse import ArgumentParser
from pathlib import Path

import mujoco
import numpy as np
import torch
from scipy.optimize import least_squares

from .driver_touch_task_component import _HAND, HAND_UP, _power_grip

MODEL = "myo_user/envs/myo/assets/arm/mobl_arms_hand_driver_myouser.xml"
ARM = ["elv_angle", "shoulder_elv", "shoulder_rot", "elbow_flexion", "pro_sup", "deviation", "flexion"]
HAND_J = ["cmc_abduction", "cmc_flexion", "mp_flexion", "ip_flexion"] + [
    f"{j}{k}_{a}" for k in (2, 3, 4, 5) for j, a in (("mcp", "flexion"), ("mcp", "abduction"), ("pm", "flexion"), ("md", "flexion"))]
# target angle round the tube per body, deg (0 outer edge, 90 driver face, 180 inner edge, -90 back);
# finger steps follow from capsule lengths tangent to the tube
PHI = {"mc": 50.0, "proxph": -36.0, "midph": -102.0, "distph": -148.0,
       "firstmc": 110.0, "proximal_thumb": 160.0, "distal_thumb": 205.0}   # thumb through the wheel


def target_phi(body: str) -> float:
    return next(v for k, v in PHI.items() if body.startswith(k) or (k == "mc" and body.endswith("mc") and body != "firstmc"))


def solve(m, d, side_sign: float, sfx: str, seed=None):
    """side_sign -1: right hand (3 o'clock), +1: left hand (9 o'clock). Returns {joint: q}, score."""
    sid = m.site("steering_rim").id
    c, X = d.site_xpos[sid].copy(), d.site_xmat[sid].reshape(3, 3)
    a = X[:, 2] * np.sign((d.xpos[m.body("fixed-eye").id] - c) @ X[:, 2])     # rim axis toward the driver
    R = float(m.site_size[sid, 0])
    rt = float(m.geom_size[m.geom("steering_rim0").id, 0])
    left = np.array([0.0, 1.0, 0.0]) - a[1] * a
    out = side_sign * left / np.linalg.norm(left)                             # radial direction at the hand
    up = np.cross(a, out) * np.sign(np.cross(a, out)[2])                      # rim tangent, upward

    bodies = [b + sfx for b in _HAND]
    geoms = [(b, g) for b in bodies for g in range(m.ngeom)
             if m.geom_bodyid[g] == m.body(b).id and m.geom_contype[g] and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE]
    joints = [j + sfx for j in ARM + HAND_J]
    adr = [m.joint(j).qposadr[0] for j in joints]
    lo, hi = np.array([m.joint(j).range for j in joints]).T
    eqs = [(m.joint(m.eq_obj1id[i]).qposadr[0], m.joint(m.eq_obj2id[i]).qposadr[0], m.eq_data[i, :5].copy())
           for i in range(m.neq) if m.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT and m.eq_obj2id[i] >= 0]
    q_key = d.qpos.copy()

    def tube(p):                       # -> phi, distance from the tube centre line, position along the rim
        rel = p - c
        h = rel @ a
        rad = rel - h * a
        r = np.linalg.norm(rad)
        return np.arctan2(h, r - R), np.hypot(h, r - R), R * np.arctan2(rad @ up, rad @ out)

    def put(x):
        d.qpos[:] = q_key
        d.qpos[adr] = x
        for dep, ind, cs in eqs:
            d.qpos[dep] = m.qpos0[dep] + sum(cf * (d.qpos[ind] - m.qpos0[ind]) ** k for k, cf in enumerate(cs))
        mujoco.mj_kinematics(m, d)

    def residuals(x):
        put(x)
        res = []
        for b, g in geoms:
            name = b[:-len(sfx)] if sfx else b
            rg, half = m.geom_size[g, 0], m.geom_size[g, 1]
            ctr, ax = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3)[:, 2]
            phi, dist, along = tube(ctr)
            w = 0.7 if "thumb" in name or name == "firstmc" else 1.0
            res.append(w * (dist - (rt + rg)) / 0.004)                                   # touch
            res.append(w * ((phi - np.deg2rad(target_phi(name)) + np.pi) % (2 * np.pi) - np.pi) / 0.35)
            for end in (ctr + half * ax, ctr - half * ax):                               # no end inside the tube
                res.append(min(0.0, tube(end)[1] - (rt + rg)) / 0.002)
            if name[-1] in "2345" and name.startswith("proxph"):                         # index on top, hand centred
                res.append((along - HAND_UP - (3.5 - int(name[-1])) * 0.02) / 0.02)
        res += list(0.05 * (x[:len(ARM)] - x0[:len(ARM)]))                              # stay near the seated arm
        return np.array(res)

    best = None
    for pro in (-1.0, 0.0, 1.0, None):  # the forearm rotation decides which way the hand goes round
        x0 = np.clip(np.array([q_key[i] for i in adr]), lo, hi)
        if pro is None:                # the other hand's solution (the model is mirrored joint by joint)
            if seed is None:
                continue
            x0 = np.clip(np.array(seed), lo, hi)
        else:
            x0[ARM.index("pro_sup")] = pro
            x0[len(ARM) + 4:] = np.clip(np.tile([0.9, 0.0, 0.9, 0.5], 4), lo[len(ARM) + 4:], hi[len(ARM) + 4:])
        sol = least_squares(residuals, x0, bounds=(lo, hi), x_scale=0.3, max_nfev=300)
        if best is None or sol.cost < best.cost:
            best = sol
    put(best.x)
    mujoco.mj_forward(m, d)

    # score with the training criterion on real contacts
    rim = {g for g in range(m.ngeom) if m.geom(g).name.startswith("steering_rim")}
    phi = torch.zeros(1, len(_HAND))
    found = torch.zeros(1, len(_HAND), dtype=torch.bool)
    depth = 0.0
    for con in d.contact[:d.ncon]:
        g1, g2 = con.geom1, con.geom2
        hand_g = g2 if g1 in rim else g1 if g2 in rim else None
        b = m.body(m.geom_bodyid[hand_g]).name if hand_g is not None else ""
        if b in bodies:
            i = bodies.index(b)
            phi[0, i], found[0, i] = float(tube(con.pos)[0]), True
            depth = min(depth, con.dist)
    score = float(_power_grip(phi, found))
    k_phi = np.degrees(tube((d.xpos[m.body("thirdmc" + sfx).id] + d.xpos[m.body("proxph3" + sfx).id]) / 2)[0])
    print(f"{'left' if sfx else 'right'} hand: cost {best.cost:.2f}  power grip {score:.2f}  "
          f"contacts {int(found.sum())}/{len(_HAND)}  deepest {depth * 1000:.1f} mm  knuckles at {k_phi:.0f} deg")
    print("  contact angles:", {b: round(float(torch.rad2deg(phi[0, i]))) for i, b in enumerate(_HAND) if found[0, i]})
    return {j: float(v) for j, v in zip(joints, best.x)}, score


def main() -> None:
    ap = ArgumentParser()
    ap.add_argument("--out", default="myo_core/task/driver_touch/grip_pose.json")
    ap.add_argument("--png", help="folder for preview images")
    args = ap.parse_args()
    m = mujoco.MjModel.from_xml_path(MODEL)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("seated").id)
    mujoco.mj_forward(m, d)
    pose, seed = {}, None
    for sign, sfx in ((-1.0, ""), (1.0, "_l")):
        q, _ = solve(m, d, sign, sfx, seed)
        pose.update(q)
        seed = list(q.values())
    Path(args.out).write_text(json.dumps(pose, indent=1))
    print("wrote", args.out)

    if args.png:
        mujoco.mj_resetDataKeyframe(m, d, m.key("seated").id)
        for j, v in pose.items():
            d.qpos[m.joint(j).qposadr[0]] = v
        for i in range(m.neq):
            if m.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT and m.eq_obj2id[i] >= 0:
                dep, ind = m.joint(m.eq_obj1id[i]).qposadr[0], m.joint(m.eq_obj2id[i]).qposadr[0]
                d.qpos[dep] = m.qpos0[dep] + sum(cf * (d.qpos[ind] - m.qpos0[ind]) ** k for k, cf in enumerate(m.eq_data[i, :5]))
        mujoco.mj_forward(m, d)
        m.tendon_rgba[:, 3] = 0.0
        m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 960
        from PIL import Image
        r = mujoco.Renderer(m, 960, 1280)
        c = d.site_xpos[m.site("steering_rim").id]
        eye = d.xpos[m.body("fixed-eye").id]
        v = c - eye
        views = {"driver": (np.degrees(np.arctan2(v[1], v[0])), np.degrees(np.arcsin(v[2] / np.linalg.norm(v))), np.linalg.norm(v)),
                 "right": (90.0, -10.0, 0.7), "left": (-90.0, -10.0, 0.7), "top": (180.0, -80.0, 0.8), "behind": (0.0, -20.0, 0.8)}
        Path(args.png).mkdir(parents=True, exist_ok=True)
        for name, (az, el, dist) in views.items():
            cam = mujoco.MjvCamera()
            cam.lookat[:], cam.azimuth, cam.elevation, cam.distance = c, az, el, dist
            r.update_scene(d, cam)
            Image.fromarray(r.render()).save(Path(args.png) / f"grip_{name}.png")
        print("wrote previews to", args.png)


if __name__ == "__main__":
    main()
