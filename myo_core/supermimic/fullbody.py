"""The Myo Driver Studio's own skeleton in our cockpit: myo_sim ``myofullbody`` (416 muscles, muscle-driven lumbar
spine with 3 independent joints, MyoArm arms, myoLegs), the model the studio clips were authored on, so the clips need
no retargeting (only the car controls are mapped, myo_user/simhive/driver/convert_studio_clips.py --body fullbody).

* world = car frame of the studio rig (x forward, y left, z up, origin on the ground between the axles); our cockpit
  (myo_user/simhive/car, built from the same rig: pivots, travels, pedal springs, shifter gates) sits at the origin
* the free joint ``root`` is removed and "Full Body" welded at the studio's seated root pose (constant in 17 of the 20
  clips; the reversing clips turn the pelvis by ~3 deg, the seat-belt clips shift it by ~2 mm)
* myo_sim's floor is dropped; its 75 limb self-collision pairs and the body's contact geoms (contype 1) stay, so
  hands, feet, thighs, pelvis, torso and head touch the cockpit (conaffinity 1)
* myo_sim models are identical in v0.2.4 (our submodule) and v0.2.5 (the studio's pip package)
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
MYO_SIM = REPO / "myo_user" / "simhive" / "myo_sim"
COCKPIT = REPO / "myo_user" / "simhive" / "driver" / "cockpit_scene.xml"
# studio root pose (qpos[:7] of every fahren_* clip): hip-joint centre on the rig's H-point incl. the 0.20 m seat rail
ROOT_POS = (0.0757, 0.3642, 0.5742)
ROOT_QUAT = (0.6992, -0.1057, -0.1057, 0.6992)


# Contact proxies of the controls, as the studio's DriverModel builds them from rig.json (car frame): our cockpit's
# control meshes collide as convex hulls, ~4-5 cm bigger than pad / knob / grip (studio feet sat 4 cm inside the clutch
# hull, fingers 4-5 cm inside the shifter's). The meshes stay visual.
PEDAL_PADS = {  # body: (pivot, pad centre, pad normal towards the driver); box 6 x 35 x 40 mm (half sizes)
    "gas_pedal": ((0.815, 0.2589, 0.2185), (0.8123, 0.2589, 0.3369), (-0.999, 0.0, 0.039)),
    "brake_pedal": ((0.8195, 0.3753, 0.7012), (0.7511, 0.3753, 0.3844), (-0.939, 0.0, 0.343)),
    "clutch_pedal": ((0.8195, 0.4922, 0.7012), (0.8559, 0.4922, 0.3825), (-1.0, 0.0, 0.0)),
}
SHIFTER_KNOB = ((0.2459, -0.0097, 0.4735), (0.234, -0.0097, 0.6122), 0.028)                  # pivot, knob, radius
HANDBRAKE_GRIP = ((-0.0911, 0.0637, 0.4553), (0.0719, 0.0664, 0.5244), (0.96, 0.0, 0.28), 0.018)  # + axis, radius


def _proxy(body, name, type_, size, pos, **kw):
    g = body.add_geom()
    g.name, g.type, g.size, g.pos = name, type_, list(size), list(pos)
    g.contype, g.conaffinity, g.condim, g.group, g.rgba = 0, 1, 3, 4, [0.9, 0.6, 0.2, 0.5]
    for k, v in kw.items():
        setattr(g, k, v)


def _control_proxies(spec):
    for name in (*PEDAL_PADS, "shifter", "handbrake"):
        g = spec.geom(name)
        g.contype = g.conaffinity = 0
    for name, (piv, pad, nrm) in PEDAL_PADS.items():
        n = -np.array(nrm) / np.linalg.norm(nrm)
        R = np.column_stack([n, [0, 1, 0], np.cross(n, [0, 1, 0])])
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, R.ravel())
        _proxy(spec.body(name), f"{name}_pad", mujoco.mjtGeom.mjGEOM_BOX, (0.006, 0.035, 0.04),
               np.subtract(pad, piv), quat=list(q))
    piv, knob, r = SHIFTER_KNOB
    _proxy(spec.body("shifter"), "shifter_knob", mujoco.mjtGeom.mjGEOM_SPHERE, (r, 0, 0), np.subtract(knob, piv))
    piv, grip, ax, r = HANDBRAKE_GRIP
    c, a = np.subtract(grip, piv), 0.06 * np.array(ax) / np.linalg.norm(ax)
    _proxy(spec.body("handbrake"), "handbrake_grip", mujoco.mjtGeom.mjGEOM_CAPSULE, (r, 0, 0), (0, 0, 0),
           fromto=list(np.concatenate([c - a, c + a])))


def build_spec() -> mujoco.MjSpec:
    if str(MYO_SIM) not in sys.path:
        sys.path.insert(0, str(MYO_SIM))
    import myo_sim  # noqa: PLC0415
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec = myo_sim.load_spec("myofullbody")
    for g in list(spec.worldbody.geoms):  # floor
        spec.delete(g)
    for k in list(spec.keys):
        spec.delete(k)
    spec.delete(spec.joint("root"))
    fb = spec.body("Full Body")
    fb.pos, fb.quat = list(ROOT_POS), list(ROOT_QUAT)
    cockpit = mujoco.MjSpec.from_file(str(COCKPIT))
    for me in cockpit.meshes:  # absolute: after attaching they would resolve against myo_sim's meshdir
        me.file = str((COCKPIT.parent / cockpit.compiler.meshdir / me.file).resolve())
    spec.worldbody.add_frame().attach_body(cockpit.body("car"), "", "")
    _control_proxies(spec)
    light = spec.worldbody.add_light()
    light.name, light.type, light.pos = "scene_light", mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, [0.5, 0.5, 3.0]
    light.dir, light.castshadow = [0, 0, -1], False
    return spec


if __name__ == "__main__":  # quick look: sizes and contacts at the seated pose
    m = build_spec().compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    print(f"nq {m.nq} nv {m.nv} nu {m.nu} nbody {m.nbody} ngeom {m.ngeom} npair {m.npair} ncon(qpos0) {d.ncon}")
