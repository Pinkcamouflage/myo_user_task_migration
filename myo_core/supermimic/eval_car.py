"""Does the car do what the clip does? Roll out a checkpoint on whole clips (deterministic, from the first frame, as
video.py), read the 7 control joints, map them back to the studio's control values and drive the Myo Driver Studio's
car model (motion_studio/backend/car_dynamics.py: engine, clutch, gearbox, tyres, 1655 kg) with the simulated and with
the reference controls.

    .venv/Scripts/python.exe -m myo_core.supermimic.eval_car --ckpt logs/supermimic/<run>/last.pt [--clips a,b]

Per clip: control errors (steering deg, others % of travel), then the drive: mean |speed difference|, gear agreement,
distance driven and end-position gap, and car events (stall, gear without clutch, ...) only one of the two had.
--check: no policy, the converted reference joints instead (tests the joint <-> control mapping; should match).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .core import CAR_JOINTS, Kin, MotionLib, Task, load_model, rest_pose, tracked
from .models import make_policy
from .simenv import SimEnv

STUDIO = Path("supermimic_paket/motion_studio")
KEYS = ("steer", "gas", "brake", "clutch", "gear_fore", "gear_side", "handbrake")  # car_dynamics / export order


def control_scale(m, rig_controls):
    """Joint value of each control at control value 1 (the inverse of convert_studio_clips.Ours.set_controls: pedals
    by pad stroke over our lever, levers by range)."""
    import mujoco  # noqa: PLC0415
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    rng = lambda n: m.jnt_range[m.joint(n).id]  # noqa: E731
    s = {"steering": 1.0}
    for k in ("gas", "brake", "clutch"):
        P = rig_controls[f"pedal_{k}"]
        stroke = P["travel"] * np.linalg.norm(np.subtract(P["pad"], P["pivot"]))
        j = m.joint(f"{k}_pedal")
        off = d.site(f"grip_{k}_pedal").xpos - d.xpos[j.bodyid]
        ax = d.xaxis[j.id]
        lever = np.linalg.norm(off - (off @ ax) * ax)
        lo, hi = rng(f"{k}_pedal")
        s[f"{k}_pedal"] = (hi if hi > 0 else lo) / abs(hi if hi > 0 else lo) * stroke / lever
    s["shifter_gear"] = rng("shifter_gear")[1]
    s["shifter_select"] = -rng("shifter_select")[1] / 2
    s["handbrake"] = rng("handbrake")[0]
    return np.array([s[n] for n in CAR_JOINTS])


def to_controls(q_car, scale):
    """(T, 7) control joints (CAR_JOINTS order) -> (T, 7) studio controls (KEYS order), clipped to their ranges."""
    c = q_car / scale  # steering, clutch, brake, gas, select, gear, handbrake
    out = np.stack([c[:, 0], c[:, 3], c[:, 2], c[:, 1], c[:, 5], c[:, 4], c[:, 6]], 1)
    lo = np.array([-7.85, 0, 0, 0, -1, -2, 0])
    hi = np.array([7.85, 1, 1, 1, 1, 1, 1])
    return np.clip(out, lo, hi)


def drive(CD, controls, rig, start, fps=50):
    t = np.arange(len(controls)) / fps
    return CD.simulate(t, controls, KEYS, rig["controls"]["gear"]["gears"], rig.get("vehicle"), start=start)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="")
    p.add_argument("--clips", default="", help="default: all clips of the run's data")
    p.add_argument("--studio", default=str(STUDIO))
    p.add_argument("--check", action="store_true", help="reference joints instead of a rollout")
    a = p.parse_args()
    sys.path.insert(0, str(Path(a.studio) / "backend"))
    import car_dynamics as CD  # noqa: PLC0415
    rig = json.load(open(Path(a.studio) / "assets/car/bmw_m3_e92/rig.json"))
    dev = "cuda:0"
    ta = torch.load(a.ckpt, map_location=dev, weights_only=False)["args"] if a.ckpt else {"body": "fullbody"}
    body = ta.get("body", "mobl")
    data = ta.get("data") or ("data/myo_driver_fullbody_npz" if body == "fullbody" else "data/myo_driver_npz")
    _, m = load_model(body=body)
    env = SimEnv(1, dev, body=body)  # layout + dt; re-created with one env per clip below
    lay = env.lay
    kin = Kin(m, lay, bodies=tracked(body), device=dev)
    excl = [x for x in (ta.get("exclude") or "").split(",") if x]
    full = MotionLib(data, lay, kin, fps=round(1 / env.dt), exclude=excl, device=dev)
    names = a.clips.split(",") if a.clips else full.names
    lib = MotionLib(data, lay, kin, fps=round(1 / env.dt), device=dev)
    ci = [lay.ind.index(n) for n in CAR_JOINTS]
    c = torch.tensor([lib.names.index(n) for n in names], device=dev)
    T = int(lib.lens[c].max() - 1)
    if a.check:
        Q = None
    else:
        ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
        del env
        env = SimEnv(len(names), dev, body=body)
        task = Task(lay, kin, lib, rest_pose(m, lay, full, ck), env.dt, fail_dist=ta["fail_dist"], device=dev)
        pi = make_policy(task.obs_dim, task.goal_dim, lay.nu, ta).to(dev)
        pi.load_state_dict(ck["pi"])
        pi.eval()
        idx = lib.start[c].clone()
        env.reset(torch.arange(len(names), device=dev), lib, idx, rsi=False)
        s = env.state()
        hist = task.obs(s)[:, None].repeat(1, ta["hist"], 1)
        Q = [s[:, ci].cpu().numpy()]
        with torch.no_grad():
            for _ in range(T):
                s = env.step(pi(hist, task.goal(s, idx)))
                idx = torch.minimum(idx + 1, lib.last(idx))
                hist = torch.cat([hist[:, 1:], task.obs(s)[:, None]], 1)
                Q.append(s[:, ci].cpu().numpy())
        Q = np.stack(Q, 1)
    scale = control_scale(m, rig["controls"])
    span = np.array([m.jnt_range[m.joint(n).id][1] - m.jnt_range[m.joint(n).id][0] for n in CAR_JOINTS])
    print(f"{'clip':38s} {'steer':>6s} {'clutch':>6s} {'brake':>6s} {'gas':>6s} {'select':>6s} {'gear':>6s} {'hbrake':>6s}"
          f" | {'|dv| km/h':>9s} {'gear ok':>7s} {'dist ref/sim m':>14s} {'end gap m':>9s}  events only in sim / only in ref")
    for k, n in enumerate(names):
        L = int(lib.lens[c[k]])
        R = lib.q[lib.start[c[k]]:lib.start[c[k]] + L][:, ci].cpu().numpy()
        S = R if Q is None else Q[k, :L]
        e = np.abs(S - R).mean(0)
        cells = [f"{np.degrees(e[0]):5.1f}°"] + [f"{100 * e[j] / span[j]:5.0f}%" for j in range(1, 7)]
        z = np.load(f"{data}/{n}.npz")
        studio = np.load(Path(a.studio) / "exports/driver" / f"{n}.npz", allow_pickle=True)
        st = {"x": float(studio["car_x"][0]), "y": float(studio["car_y"][0]), "yaw": float(studio["car_yaw"][0]),
              "v": float(studio["car_v"][0]), "rpm": float(studio["car_rpm"][0]),
              "running": bool(studio["car_rpm"][0] > 400)}
        ref = drive(CD, to_controls(R, scale), rig, st)
        sim = drive(CD, to_controls(S, scale), rig, st)
        dv = 3.6 * np.abs(sim["v"] - ref["v"]).mean()
        gear_ok = 100 * np.mean([g1 == g2 for g1, g2 in zip(sim["gear"], ref["gear"])])
        dist = lambda o: float(np.hypot(np.diff(o["x"]), np.diff(o["y"])).sum())  # noqa: E731
        gap = float(np.hypot(sim["x"][-1] - ref["x"][-1], sim["y"][-1] - ref["y"][-1]))
        ev = lambda o: {x["code"] for x in o["events"]}  # noqa: E731
        print(f"{n[:38]:38s} " + " ".join(f"{x:>6s}" for x in cells) +
              f" | {dv:9.1f} {gear_ok:6.0f}% {dist(ref):6.1f}/{dist(sim):<7.1f} {gap:9.1f}  "
              f"{sorted(ev(sim) - ev(ref))} / {sorted(ev(ref) - ev(sim))}", flush=True)
        if a.check:  # also against the studio's own drive of its original controls
            orig = drive(CD, np.asarray(studio["car_controls"], float), rig, st)
            print(f"{'':38s} mapping check: |v - studio v| max {3.6 * np.abs(ref['v'] - orig['v']).max():.2f} km/h, "
                  f"end gap {np.hypot(ref['x'][-1] - orig['x'][-1], ref['y'][-1] - orig['y'][-1]):.2f} m")


if __name__ == "__main__":
    main()
