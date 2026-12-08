"""Drive the Myo driver live with the keyboard: W faster, S slower (to a stop), S + space reverse, A / D left / right,
no key = keep the speed and go straight. R resets, Esc quits. The high-level controller (hl.py / hl_rl.py) turns the
command into the latent z of the frozen SuperMimic policy; the car is the studio car model (car_torch).

    .venv/Scripts/python.exe -m myo_core.supermimic.hl_demo --hl logs/supermimic/hl_v5_gear/last.pt
    ... --script="-:2,W:4,-:3,A:3,S:4,S_:4" --record out.mp4     (scripted keys, no window: a video)

Keys are read with GetAsyncKeyState (Windows) while the demo window has the focus. Top: driver | footwell, right:
speed / target, gear / target gear, rpm, pedals, keys and the car's track from above.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import time

import cv2
import imageio.v3 as iio
import mujoco
import numpy as np
import torch

from .car_torch import GEARS, Car
from .core import load_model
from .eval_car import STUDIO
from .hl import CAR_DIM, NEUTRAL, FiLMPolicy, command, curvature, gear_schedule, hl_input, ref_gear_target, setup
from .hl_rl import WARM_S, integrate
from .hl_shift import CLUTCH_UP, ON_WHEEL, teacher_command
from .video import full_qpos

TITLE = "Myo Driver - WASD"
VK = dict(W=0x57, A=0x41, S=0x53, D=0x44, _=0x20, R=0x52, ESC=0x1B)
W_, H_ = 480, 360
CONTROL_KEYS = ("steer", "gas", "brake", "clutch", "gear_fore", "gear_side", "handbrake")  # studio = car_torch order
STUDIO_Q = list(json.load(open(STUDIO / "motions/driver/fahren_anfahren_zufall_001.json"))["keyframes"][0]["q"])


def gear_name(g):
    g = int(g)
    return GEARS[g] if 0 <= g < len(GEARS) else "N"


class Driver:
    """The drive loop without any window: HL drive policy + optional shift teacher on the frozen tracker, car model.
    step(keys) advances 0.02 s; keys a string of W S A D _ (space)."""

    def __init__(self, hl_path, shift_path="", clip="anfahren_1_2", t=0.0, shift_s=2.0, dev="cuda:0", cmd_rate=1.0, vstep=0.0):
        # cmd_rate: the keys move the speed / curvature targets this many times faster than in training (game)
        # vstep > 0 (km/h): W / S presses move the speed target in steps (fixed targets, hl_rl.Targets); A / D still bend
        self.dev, self.shift_s, self.cmd_rate, self.vstep = dev, shift_s, cmd_rate, vstep
        self.rpm_shift = vstep > 0  # fixed-target policies (hl_rl v11+) were trained with the rpm-based gear targets
        hk = torch.load(hl_path, map_location=dev, weights_only=False)
        self.ta, self.env, self.lay, self.lib, self.task, self.pi, self.ctl, self.ref, self.car, self.veh = (
            setup(hk["args"]["ckpt"], 1, dev))
        ta, task, lib = self.ta, self.task, self.lib
        self.hl = FiLMPolicy(ta["hist"] * task.obs_dim + CAR_DIM).to(dev)
        self.hl.load_state_dict(hk["hl"])
        self.hl.eval()
        self.sh = None
        self.rest_ok = True  # the teacher may also start a shift at rest (pull away from N; works with teacher_command)
        if shift_path:
            self.sh = FiLMPolicy(ta["hist"] * task.obs_dim + CAR_DIM).to(dev)
            self.sh.load_state_dict(torch.load(shift_path, map_location=dev, weights_only=False)["hl"])
            self.sh.eval()
        # hand-on-wheel check on the CPU (MuJoCo kinematics, ~1 ms): task.kin on one env is ~20 ms of tiny GPU ops
        self.m = load_model(body=ta["body"])[1]
        self.d = mujoco.MjData(self.m)
        self.wheel_i, self.palm_i = self.m.body("steering_wheel").id, self.m.body("thirdmc_r").id
        self.dt = self.env.dt
        self.ids = torch.zeros(1, dtype=torch.long, device=dev)
        self.i0 = lib.start[lib.names.index(clip)] + int(t / self.dt)
        self.st = {}
        self.reset()

    def reset(self):
        st, car, ref, lib, task = self.st, self.car, self.ref, self.lib, self.task
        idx = self.i0.view(1).clone()
        self.env.reset(self.ids, lib, idx, rsi=False)
        car.set(self.ids, {k: ref[k][idx] for k in Car.FIELDS})
        car.eng[:] = 0.0
        s = self.env.state()
        st.clear()
        st.update(s=s, hist=task.obs(s)[:, None].repeat(1, self.ta["hist"], 1), idx=idx, t=0,
                  v_tgt=ref["v"][idx].clone(), k_tgt=curvature(ref["steer"][idx], self.veh),
                  g_tgt=ref_gear_target(lib, ref, idx), track=[], stalled=False, shifting=False, in_t=0)
        self.q = self.lay.split(s)[0]
        self.c = self.ctl(self.q)

    def step(self, keys, presses=0):
        st, car, task, lay, ctl, lib, dt = self.st, self.car, self.task, self.lay, self.ctl, self.lib, self.dt
        kt = torch.tensor([[c in keys for c in "WSAD_"]], device=self.dev)
        s, hist, idx = st["s"], st["hist"], st["idx"]
        with torch.no_grad():
            x, cmd = hl_input(self.pi, hist, car), command(st["v_tgt"], st["k_tgt"], car.v, st["g_tgt"])
            if self.sh is not None:
                gc = NEUTRAL if int(car.gear[0]) < 0 else int(car.gear[0])
                wrong = gc != int(st["g_tgt"][0])
                # same window as hl_rl's imitation: only rolling (> 1 m/s) and 1st..6th -> 1st..6th. The teacher only
                # continues a shift (its segments start 0.3 s before the hand leaves, clutch often already down): from
                # rest in N it never started one, it revved to 7000/min with the hand on the wheel (2026-12-07)
                # (N counts: the lever passes it in every shift)
                due = wrong and (gc <= 5 or gc == NEUTRAL) and int(st["g_tgt"][0]) <= 5 and (self.rest_ok or float(car.v[0]) > 1.0)
                if due:
                    st["shifting"], st["in_t"] = True, 0
                elif wrong:
                    st["shifting"] = False
                elif st["shifting"]:
                    st["in_t"] += 1
                    back = self.hand_dist(lay.split(s)[0]) < ON_WHEEL and float(ctl(lay.split(s)[0])[0, 3]) < CLUTCH_UP
                    st["shifting"] = not (back or st["in_t"] * dt > self.shift_s)
            z = self.sh(x, teacher_command(st["v_tgt"], st["k_tgt"], car, st["g_tgt"])) if st["shifting"] else self.hl(x, cmd)
            s = self.env.step(self.pi.decode(z, hist))
            q = lay.split(s)[0]
            c = ctl(q)
            cq = ctl(lib.q[idx]) if st["t"] < WARM_S / dt else c
            ev = car.step(cq)
            st["hist"] = torch.cat([hist[:, 1:], task.obs(s)[:, None]], 1)
            st["s"] = s
            st["idx"] = torch.minimum(idx + 1, lib.last(idx))
            st["t"] += 1
            if self.vstep > 0:  # fixed speed target: presses x vstep, -10 .. 250 km/h; only A / D drive the ramps
                st["v_tgt"] = (st["v_tgt"] + presses * self.vstep / 3.6).clamp(-10 / 3.6, 250 / 3.6)
                kt[:, :2] = False
                kt[:, 4] = False
                st["k_tgt"] = integrate(st["v_tgt"], st["k_tgt"], kt, car.v, dt * self.cmd_rate)[1]
            else:
                st["v_tgt"], st["k_tgt"] = integrate(st["v_tgt"], st["k_tgt"], kt, car.v, dt * self.cmd_rate)
            st["g_tgt"] = gear_schedule(st["g_tgt"], car.v, st["v_tgt"], car if self.rpm_shift else None)
        st["stalled"] |= bool(ev["stall"][0])
        st["track"].append((float(car.X[0]), float(car.Y[0])))
        self.q, self.c = q, c
        return q, c, ev

    def kinematics(self, q):
        """MuJoCo forward kinematics of q (CPU) into self.d."""
        self.d.qpos[:] = full_qpos(self.m, self.lay, q[0].cpu().numpy())
        mujoco.mj_kinematics(self.m, self.d)
        return self.d

    def hand_dist(self, q):
        d = self.kinematics(q)
        return float(np.linalg.norm(d.xpos[self.palm_i] - d.xpos[self.wheel_i]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hl", required=True)
    p.add_argument("--clip", default="anfahren_1_2", help="start pose / car state: this clip's frame --t")
    p.add_argument("--t", type=float, default=0.0)
    p.add_argument("--script", default="", help='scripted keys "keys:seconds,...", "-" = none, "_" = space')
    p.add_argument("--record", default="")
    p.add_argument("--studio", default="", help="also write the drive as a Driver Studio motion "
                   "(motions/driver/<name>.json): keyframes every 0.1 s, limbs free, controls from the cockpit joints")
    p.add_argument("--shift", default="", help="shift teacher (hl_shift.py): drives from a wrong gear (car gear != "
                   "target gear) until the target gear is in, the clutch up and the right hand back on the wheel")
    p.add_argument("--trace", action="store_true", help="print gear / target / teacher / clutch / hand every 0.2 s")
    p.add_argument("--shift_s", type=float, default=2.0, help="s after the gear is in: the teacher hands back at the latest")
    p.add_argument("--dev", default="cuda:0", help="cpu: plain MuJoCo on the CPU (simenv.CpuSimEnv)")
    p.add_argument("--vstep", type=float, default=0.0, help="km/h per W / S press (fixed-target policies, hl_rl v9+); "
                   "scripted: each W / S in a part's keys is one press at the part's start (WW:8 = +2 steps, then 8 s)")
    a = p.parse_args()
    D = Driver(a.hl, a.shift, a.clip, a.t, a.shift_s, vstep=a.vstep, dev=a.dev)
    ta, lay, car, st, dt, m = D.ta, D.lay, D.car, D.st, D.dt, D.m
    reset = D.reset
    # ---- rendering
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, W_), max(m.vis.global_.offheight, H_)
    rnd = mujoco.Renderer(m, H_, W_)
    d = mujoco.MjData(m)
    opt = mujoco.MjvOption()
    opt.geomgroup[1] = 0
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.elevation, cam.azimuth = (0.15, 0.36, 0.7), 1.6, -15, 135
    mujoco.mj_forward(m, d)
    ped = d.geom_xpos[[i for i in range(m.ngeom) if m.geom(i).name.endswith("clutch_pedal_pad")][0]].copy()
    foot = mujoco.MjvCamera()
    foot.lookat[:], foot.distance, foot.elevation, foot.azimuth = ped + np.array([0.0, 0, -0.05]), 0.95, -12, 120.0

    def view(q, c):
        d.qpos[:] = full_qpos(m, lay, q)
        mujoco.mj_forward(m, d)
        rnd.update_scene(d, c, opt)
        return rnd.render()

    script, presses = [], []
    for part in [x for x in a.script.split(",") if x]:
        k, sec = part.split(":")
        n = int(float(sec) / dt)
        script += [("" if k == "-" else k)] * n
        presses += [k.count("W") - k.count("S")] + [0] * (n - 1)
    interactive = not script
    user32 = ctypes.windll.user32
    if interactive:
        cv2.namedWindow(TITLE)

    def focused():
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(user32.GetForegroundWindow(), buf, 256)
        return buf.value == TITLE

    def down(k):
        return bool(user32.GetAsyncKeyState(VK[k]) & 0x8000)

    frames = []
    kfs = []
    car0 = {"v": float(car.v[0]), "rpm": float(car.rpm[0]), "running": bool(car.running[0])}
    t_wall = time.time()
    step = 0
    while True:
        if interactive:
            f = focused()
            keys = "".join(k for k in "WSAD_" if f and down(k))
            if f and down("ESC"):
                break
            if f and down("R"):
                reset()
        else:
            if step >= len(script):
                break
            keys = script[step]
        q, c, ev = D.step(keys, 0 if interactive else presses[step])
        if a.trace and step % 10 == 0:
            print(f"t {step * dt:5.1f} keys {keys or '-':2s} v {3.6 * float(car.v[0]):5.1f} gear {gear_name(car.gear[0])} "
                  f"tgt {gear_name(st['g_tgt'][0])} shift {int(st['shifting'])} clutch {float(c[0, 3]):.2f} "
                  f"lever {float(c[0, 4]):+.2f}/{float(c[0, 5]):+.2f} hand {D.hand_dist(q):.2f} "
                  f"rpm {float(car.rpm[0]):4.0f}", flush=True)
        step += 1
        if a.studio and step % 5 == 1:
            d.qpos[:] = full_qpos(m, lay, q[0].cpu().numpy())
            # lever side snapped to its gate: the studio routes every side change between two keyframes through
            # neutral, so the policy's +-0.2 wobble inside a gate became a full shift every 0.1 s
            c = c.clone()
            c[0, 5] = c[0, 5].round()
            kfs.append((round((step - 1) * dt, 3), {n: float(d.qpos[m.joint(n).qposadr[0]]) for n in STUDIO_Q},
                        dict(zip(CONTROL_KEYS, (float(x) for x in c[0].cpu())))))
        if step % 2:  # 25 frames per second
            continue
        qn = q[0].cpu().numpy()
        img = np.concatenate([view(qn, cam), view(qn, foot)], 1)
        # ---- panel
        pan = np.full((H_, 360, 3), 28, np.uint8)
        put = lambda txt, y, col=(230, 230, 230), sc=0.6: cv2.putText(pan, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, sc, col, 1, cv2.LINE_AA)  # noqa: E731
        cc = c[0].cpu().numpy()
        put(f"Tempo   {3.6 * float(car.v[0]):6.1f} km/h", 28, sc=0.7)
        put(f"Ziel    {3.6 * float(st['v_tgt'][0]):6.1f} km/h", 54, (120, 200, 255), 0.7)
        put(f"Gang {gear_name(car.gear[0])}   Ziel {gear_name(st['g_tgt'][0])}   {float(car.rpm[0]):5.0f}/min", 82)
        put(f"Kupplung {cc[3]:.2f}  Gas {cc[1]:.2f}  Bremse {cc[2]:.2f}", 106)
        put(f"Lenkrad {np.degrees(cc[0]):5.0f} deg  Ziel-Kruemmung {float(st['k_tgt'][0]):+.3f}", 130)
        put(f"Tasten [{keys.replace('_', ' Leer') or '-'}]   t {st['t'] * dt:5.1f} s", 154)
        if st["shifting"]:
            put("SCHALT-TEACHER", 206, (80, 220, 120), 0.65)
        if st["stalled"]:
            put("MOTOR ABGEWUERGT  (R = neu)", 180, (60, 60, 255), 0.65)
        # track from above (world x right, y up), around the car
        tr = np.array(st["track"])
        cx, cy, R_ = 180, 270, 80
        cv2.rectangle(pan, (cx - R_ - 10, cy - R_ - 10), (cx + R_ + 10, cy + R_ + 10), (70, 70, 70), 1)
        span = max(20.0, float(np.abs(tr - tr[-1]).max()) if len(tr) else 20.0)
        pts = [(int(cx + (x0 - tr[-1, 0]) / span * R_), int(cy - (y0 - tr[-1, 1]) / span * R_)) for x0, y0 in tr[::5]]
        for p0, p1 in zip(pts[:-1], pts[1:]):
            cv2.line(pan, p0, p1, (120, 200, 255), 1)
        psi = float(car.psi[0])
        cv2.arrowedLine(pan, (cx, cy), (int(cx + 15 * np.cos(psi)), int(cy - 15 * np.sin(psi))), (255, 255, 255), 2)
        frame = np.concatenate([img, pan], 1)
        if a.record:
            frames.append(frame)
        if interactive:
            cv2.imshow(TITLE, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            cv2.waitKey(1)
            lag = step * dt - (time.time() - t_wall)  # real time at most
            if lag > 0:
                time.sleep(lag)
    if a.record and frames:
        iio.imwrite(a.record, np.stack(frames), fps=25, codec="libx264", macro_block_size=8)
        print("video", a.record)
    if a.studio:
        base = json.load(open(STUDIO / "motions/driver/fahren_anfahren_zufall_001.json"))  # seated root, seat rail
        k0 = base["keyframes"][0]
        free = {limb: {"to": "free"} for limb in ("hand_l", "hand_r", "foot_l", "foot_r")}
        mo = {"profile": "myo_driver", "name": a.studio, "interp": "pchip", "hold_after": 0.5,
              "car": {**base["car"], "start": car0},
              "keyframes": [{"t": t, "root_pos": k0["root_pos"], "root_rpy": k0["root_rpy"], "q": qd, "grip": k0["grip"],
                             "controls": cd, "attach": free} for t, qd, cd in kfs]}
        out = STUDIO / "motions/driver" / f"{a.studio}.json"
        json.dump(mo, open(out, "w"), indent=1)
        print("studio", out, len(kfs), "keyframes")


if __name__ == "__main__":
    main()
