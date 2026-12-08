"""Evaluate a SuperMimic checkpoint: track whole clips from their first frame in the simulator (deterministic policy,
mean latent, no start noise) and render simulation | reference side by side.

    .venv/Scripts/python.exe -m myo_core.supermimic.video --ckpt logs/supermimic/<run>/last.pt \
        [--clips fahren_slalom,anfahren_1_2] [--out <dir>]      (default: a new folder on the Desktop)
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import imageio.v3 as iio
import mujoco
import numpy as np
import torch

from .core import Kin, MotionLib, Task, load_model, rest_pose, tracked
from .models import make_policy
from .simenv import SimEnv


def full_qpos(m, lay, q):
    """Independent joints -> MuJoCo qpos (dependent joints from their couplings)."""
    qpos = np.zeros(m.nq)
    for n, v in zip(lay.ind, q):
        qpos[m.joint(n).qposadr[0]] = v
    for n, (par, c) in lay.dep.items():
        x = qpos[m.joint(par).qposadr[0]] if par is not None else 0.0
        qpos[m.joint(n).qposadr[0]] = np.polyval(c[::-1], x)
    return qpos


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", default="", help="default: the run's")
    p.add_argument("--clips", default="fahren_slalom,anfahren_1_2,fahren_wenden_drei_zuege")
    p.add_argument("--out", default="")
    p.add_argument("--seconds", type=float, default=0.0, help="0: whole clips")
    a = p.parse_args()
    dev = "cuda:0"
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    ta = ck["args"]
    names = a.clips.split(",")
    body = ta.get("body", "mobl")
    env = SimEnv(len(names), dev, body=body)
    lay = env.lay
    _, m = load_model(body=body)
    kin = Kin(m, lay, bodies=tracked(body), device=dev)
    data = a.data or ta.get("data") or "data/myo_driver_npz"
    # rest pose = the training's: the mean over its clips (fullbody) - load them all, as the run did
    full = MotionLib(data, lay, kin, fps=round(1 / env.dt), exclude=[x for x in (ta.get("exclude") or "").split(",") if x],
                     device=dev)
    q0 = rest_pose(m, lay, full, ck)
    lib = MotionLib(data, lay, kin, fps=round(1 / env.dt), device=dev)
    task = Task(lay, kin, lib, q0, env.dt, fail_dist=ta["fail_dist"], device=dev)
    pi = make_policy(task.obs_dim, task.goal_dim, lay.nu, ta).to(dev)
    pi.load_state_dict(ck["pi"])
    pi.eval()

    c = torch.tensor([lib.names.index(n) for n in names], device=dev)
    idx = lib.start[c].clone()
    env.reset(torch.arange(len(names), device=dev), lib, idx, rsi=False)
    s = env.state()
    hist = task.obs(s)[:, None].repeat(1, ta["hist"], 1)
    steps = int((lib.lens[c].max() - 1) if a.seconds <= 0 else a.seconds / env.dt)
    Q, R, D = [s[:, :lay.nq].cpu().numpy()], [lib.q[idx].cpu().numpy()], []
    with torch.no_grad():
        for _ in range(steps):
            act = pi(hist, task.goal(s, idx))
            s = env.step(act)
            idx = torch.minimum(idx + 1, lib.last(idx))
            D.append(task.tracking(s, idx)["dist"].cpu().numpy())
            hist = torch.cat([hist[:, 1:], task.obs(s)[:, None]], 1)
            Q.append(s[:, :lay.nq].cpu().numpy())
            R.append(lib.q[idx].cpu().numpy())
    Q, R, D = np.stack(Q, 1), np.stack(R, 1), np.stack(D, 1)

    out = Path(a.out or Path.home() / "Desktop" / f"supermimic_{Path(a.ckpt).parent.name}_{datetime.now():%Y%m%d-%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)
    d = mujoco.MjData(m)
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, 720), max(m.vis.global_.offheight, 544)
    r = mujoco.Renderer(m, 544, 720)
    opt = mujoco.MjvOption()
    opt.geomgroup[1] = 0  # hide the visual interior (not in this model anyway)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.elevation, cam.azimuth = (0.3, 0.0, 0.6), 1.6, -15, 135
    if body == "fullbody":  # world = car frame: driver at y = 0.36
        cam.lookat[:] = (0.15, 0.36, 0.7)
    for k, n in enumerate(names):
        T = int(lib.lens[c[k]])
        T = min(T, Q.shape[1])
        frames = []
        for t in range(0, T, 2):  # 25 fps
            imgs = []
            for q in (Q[k, t], R[k, t]):
                d.qpos[:] = full_qpos(m, lay, q)
                mujoco.mj_forward(m, d)
                r.update_scene(d, cam, opt)
                imgs.append(r.render())
            frames.append(np.concatenate(imgs, 1))
        iio.imwrite(out / f"{n}.mp4", np.stack(frames), fps=25, codec="libx264", macro_block_size=8)
        dk = D[k, :T - 1]
        print(f"{n}: {T / 50:.1f} s, mean tracked-body distance {100 * dk.mean():.1f} cm (max {100 * dk.max():.1f}), "
              f"above fail_dist {100 * (dk > ta['fail_dist']).mean():.0f} % of the time", flush=True)
    print("videos (left simulation, right reference):", out)


if __name__ == "__main__":
    main()
