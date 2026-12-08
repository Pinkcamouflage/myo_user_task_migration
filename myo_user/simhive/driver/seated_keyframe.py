"""Solve a seated driving pose (feet on pedals, hands on the wheel) by IK and write it as
keyframe "seated" to driver_keyframe.xml. Prints residuals so seat/pelvis placement can be checked.

Run:  .venv/Scripts/python.exe myo_user/simhive/driver/seated_keyframe.py
"""
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).parent
MODEL = HERE.parents[1] / "envs/myo/assets/arm/mobl_arms_hand_driver_myouser.xml"
OUT = HERE / "driver_keyframe.xml"

ARM = ["elv_angle", "shoulder_elv", "shoulder_rot", "elbow_flexion", "pro_sup", "deviation", "flexion"]
# Fixed power grip around the rim (rad); IK only places the palm.
GRIP = {f"{j}{f}_flexion": a for f in (2, 3, 4, 5) for j, a in (("mcp", 1.0), ("pm", 1.4), ("md", 0.9))}
GRIP.update(cmc_abduction=0.3, cmc_flexion=0.3, mp_flexion=0.4, ip_flexion=0.3)
LEG = ["hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle"]


def pedal_point(m, d, geom, back=0.05):
    """Centre of a pedal pad's driver-facing surface, `back` metres in front of it (toward the seat)."""
    i = m.geom(geom).id
    a, n = m.mesh_vertadr[m.geom_dataid[i]], m.mesh_vertnum[m.geom_dataid[i]]
    v = m.mesh_vert[a:a + n] @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i]
    pad = v[v[:, 2] < v[:, 2].min() + 0.06] if geom != "gas_pedal" else v
    p = pad.mean(0)
    p[0] = pad[:, 0].min() - back
    return p


def rim_frame(m, d, side):
    """Rim point at 3 (side=-1, right) or 9 o'clock (side=+1, left), its outward radial and the column axis."""
    c = d.body("steering_wheel").xpos
    axis = d.xaxis[m.joint("steering").id]                        # points toward the driver
    u = np.cross(axis, [0, 0, 1.0])                               # horizontal, in the wheel plane
    u *= np.sign(u[1]) / np.linalg.norm(u)                        # point to the driver's left
    r = m.site("steering_rim").size[0]                            # rim radius from extract_cockpit.py
    return c + side * r * u, side * u, axis


def grip_targets(m, d, side):
    """Palm on the rim: knuckles just past it, wrist toward the driver; contacts settle the fingers."""
    p, _, axis = rim_frame(m, d, side)
    return p - 0.01 * axis, p + 0.07 * axis


def apply_couplings(m, d):
    """Set equality-coupled joints (shoulder rhythm, knee kinematics) from their drivers."""
    for e in range(m.neq):
        if m.eq_type[e] != mujoco.mjtEq.mjEQ_JOINT or not m.eq_active0[e]:
            continue
        j1, j2 = m.eq_obj1id[e], m.eq_obj2id[e]
        c = m.eq_data[e][:5]
        x = d.qpos[m.jnt_qposadr[j2]] if j2 >= 0 else 0.0
        d.qpos[m.jnt_qposadr[j1]] = np.polyval(c[::-1], x)


def solve(m, d, tasks, joints, iters=400, damp=1e-2):
    """Damped least squares on `joints`; tasks = [(body or site name, target, weight)]."""
    dofs = [m.joint(j).dofadr[0] for j in joints]
    qadr = [m.jnt_qposadr[m.joint(j).id] for j in joints]
    rng = np.array([m.jnt_range[m.joint(j).id] for j in joints])
    for _ in range(iters):
        apply_couplings(m, d)
        mujoco.mj_forward(m, d)
        J, err = [], []
        for name, target, w in tasks:
            jp = np.zeros((3, m.nv))
            if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, name) >= 0:
                mujoco.mj_jacSite(m, d, jp, None, m.site(name).id)
                x = d.site(name).xpos
            else:
                mujoco.mj_jacBody(m, d, jp, None, m.body(name).id)
                x = d.body(name).xpos
            mask = np.isfinite(target)
            J.append(w * jp[mask][:, dofs])
            err.append(w * (target - x)[mask])
        J, err = np.vstack(J), np.concatenate(err)
        dq = J.T @ np.linalg.solve(J @ J.T + damp * np.eye(len(err)), err)
        d.qpos[qadr] = np.clip(d.qpos[qadr] + 0.5 * dq, rng[:, 0], rng[:, 1])
    apply_couplings(m, d)
    mujoco.mj_forward(m, d)


def main():
    spec = mujoco.MjSpec.from_file(str(MODEL))
    for k in list(spec.keys):  # ignore a stale keyframe (nq may have changed)
        spec.delete(k)
    m = spec.compile()
    d = mujoco.MjData(m)
    # start from a plausible seated guess so DLS stays in the right branch
    for s in ("r", "l"):
        d.qpos[m.jnt_qposadr[m.joint(f"hip_flexion_{s}").id]] = 1.2
        d.qpos[m.jnt_qposadr[m.joint(f"knee_angle_{s}").id]] = 1.0
    for s in ("", "_l"):
        d.qpos[m.jnt_qposadr[m.joint("shoulder_elv" + s).id]] = 0.8
        d.qpos[m.jnt_qposadr[m.joint("elv_angle" + s).id]] = 0.6
        d.qpos[m.jnt_qposadr[m.joint("elbow_flexion" + s).id]] = 0.8
    for s in ("", "_l"):
        for j, a in GRIP.items():
            d.qpos[m.jnt_qposadr[m.joint(j + s).id]] = a
    mujoco.mj_forward(m, d)

    floor_z = d.geom("car_floor").xpos[2] + m.geom("car_floor").size[2] + 0.03  # heel skin/shoe
    nan = np.nan
    tasks = {
        "toes_r": pedal_point(m, d, "gas_pedal"), "toes_l": pedal_point(m, d, "clutch_pedal"),
    }
    (tasks["proxph3"], tasks["thirdmc"]), (tasks["proxph3_l"], tasks["thirdmc_l"]) = grip_targets(m, d, -1), grip_targets(m, d, +1)
    solve(m, d, [("toes_r", tasks["toes_r"], 1.0), ("calcn_r", np.array([nan, nan, floor_z]), 0.3),
                 ("toes_l", tasks["toes_l"], 1.0), ("calcn_l", np.array([nan, nan, floor_z + 0.08]), 0.1),
                 *[(b, tasks[b], 1.0) for b in ("proxph3", "thirdmc", "proxph3_l", "thirdmc_l")]],
          [j + s for s in ("_r", "_l") for j in LEG] + [j + s for s in ("", "_l") for j in ARM])

    print("residuals [cm]:")
    for name, target in tasks.items():
        print(f"  {name:9s} {100 * np.linalg.norm(d.body(name).xpos - target):5.1f}")
    for j in [j + s for s in ("_r", "_l") for j in LEG] + [j + s for s in ("", "_l") for j in ARM]:
        q, (lo, hi) = d.qpos[m.jnt_qposadr[m.joint(j).id]], m.jnt_range[m.joint(j).id]
        flag = "  <- at limit" if min(q - lo, hi - q) < 1e-3 else ""
        print(f"  {j:16s} {np.degrees(q):7.1f} deg{flag}")
    pen = [(m.geom(c.geom1).name, m.geom(c.geom2).name, round(-c.dist * 100, 1)) for c in d.contact[:d.ncon] if c.dist < -0.005]
    print("penetrations > 5 mm after IK [cm]:", pen or "none")

    # Collision capsules overhang the IK points by 1-2 cm; let contacts push them out
    # (0.05 s, no gravity, muscles off). Changes the pose by ~1-2 deg.
    m.opt.gravity[:] = 0
    for _ in range(25):
        mujoco.mj_step(m, d)
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    pen = [round(-c.dist * 100, 1) for c in d.contact[:d.ncon] if c.dist < -0.005]
    print("penetrations > 5 mm after relax [cm]:", pen or "none")

    OUT.write_text("<!-- generated by seated_keyframe.py -->\n<mujocoinclude>\n  <keyframe>\n"
                   f'    <key name="seated" qpos="{" ".join(f"{x:.6g}" for x in d.qpos)}"/>\n'
                   "  </keyframe>\n</mujocoinclude>\n")
    return d


if __name__ == "__main__":
    main()
