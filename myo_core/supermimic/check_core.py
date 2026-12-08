"""Self-check of core.py against MuJoCo (CPU): forward kinematics at random poses, muscle activation dynamics.

Run: .venv/Scripts/python.exe -m myo_core.supermimic.check_core [mobl|fullbody]
"""
import sys

import mujoco
import numpy as np
import torch

from .core import Kin, Layout, load_model, muscle_act, tracked

BODY = sys.argv[1] if len(sys.argv) > 1 else "mobl"
TRACKED = tracked(BODY)
_, m = load_model(body=BODY)
d = mujoco.MjData(m)
lay = Layout(m)
kin = Kin(m, lay, bodies=TRACKED)
rng = np.random.default_rng(0)

# --- kinematics: random independent joints inside their ranges, dependent ones from the couplings (MuJoCo's own
# equality constraints are soft, so they are set exactly here, as Kin does)
err_p, err_q = 0.0, 0.0
for _ in range(20):
    d.qpos[:] = 0
    for n in lay.ind:
        j = m.joint(n)
        lo, hi = j.range if m.jnt_limited[j.id] else (-1.0, 1.0)
        d.qpos[j.qposadr[0]] = rng.uniform(lo, hi)
    for n, (par, c) in lay.dep.items():
        x = d.qpos[m.joint(par).qposadr[0]] if par is not None else 0.0
        d.qpos[m.joint(n).qposadr[0]] = np.polyval(c[::-1], x)
    mujoco.mj_kinematics(m, d)
    q = torch.tensor([d.qpos[m.joint(n).qposadr[0]] for n in lay.ind], dtype=torch.float32)
    P, Q = kin(q[None])
    for i, b in enumerate(TRACKED):
        err_p = max(err_p, float(np.linalg.norm(P[0, i].numpy() - d.body(b).xpos)))
        err_q = max(err_q, float(np.abs(Q[0, i].numpy() - d.body(b).xmat.reshape(3, 3)).max()))  # ~ angle, rad
print(f"FK: max position error {err_p * 1000:.3f} mm, max orientation error {np.degrees(err_q):.4f} deg")
assert err_p < 1e-4 and err_q < 1e-3

# --- activation dynamics: random excitation held for 5 x 4 ms (one control step), from random activations
m.opt.timestep = 0.004
mujoco.mj_resetData(m, d)
mujoco.mj_forward(m, d)
d.act[:] = rng.uniform(0, 1, m.na)
act0 = d.act.copy()
u = rng.uniform(0, 1, m.nu)
d.ctrl[:] = u
for _ in range(5):
    mujoco.mj_step(m, d)
pred = muscle_act(torch.tensor(act0)[None], torch.tensor(u)[None], torch.tensor(lay.tau), 0.004, 5)[0].numpy()
e = np.abs(pred - d.act).max()
print(f"activation dynamics: max error {e:.2e} (act moved by up to {np.abs(d.act - act0).max():.2f})")
assert e < 1e-5
print("ok")
