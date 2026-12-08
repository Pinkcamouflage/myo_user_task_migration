"""High-level controller over a frozen SuperMimic policy: driving command -> latent z -> frozen decoder -> muscles.

The command is what WASD will set (demo): a target speed (m/s, < 0 = reverse, S + space) and a target curvature (1/m,
> 0 = left, A / D); it enters every hidden layer by FiLM (gamma, beta from a small command net). Besides the decoder's
observation history the controller sees the car (car_torch, driven by the simulated pedals / lever / wheel).

Phase 1 (this file): DAgger imitation of the policy's own encoder. Teacher z = encoder(reference goal) on the simulator
state; the command comes from the reference car drive (speed CMD_V_LOOK s ahead, curvature of the steering angle
CMD_K_LOOK s ahead). Episodes run on the driving clips with the usual tracking failure; at first the teacher drives,
then more and more the student (beta).

    .venv/Scripts/python.exe -m myo_core.supermimic.hl --ckpt logs/supermimic/driver_fb_v13_robust/ckpt_86000.pt --run hl_v1
    .venv/Scripts/python.exe -m myo_core.supermimic.hl --eval logs/supermimic/hl_v1/last.pt [--R 4]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .car_torch import GEARS, Car
from .core import CAR_JOINTS, Kin, MotionLib, Task, load_model, rest_pose, tracked
from .eval_car import STUDIO, control_scale
from .models import Z_DIM, make_policy
from .simenv import CpuSimEnv, SimEnv

# no driving command describes these (seat belt, radio, ...)
NON_DRIVING = ("fahren_vorbereitung_anschnallen_starten", "fahren_ende_abschnallen", "fahren_cruisen_nebentaetigkeiten")
CMD_V_LOOK, CMD_K_LOOK = 1.0, 0.5  # s
CMD_DIM, CAR_DIM = 4 + len(GEARS) + 1, 6 + len(GEARS) + 1
NEUTRAL = len(GEARS)
# the target gear (a skill: when to shift / which gate) is part of the command: speed and curvature alone left the
# shift and clutch timing ambiguous, the imitation averaged it to a half-pressed clutch (0.35-0.45 at nearly every
# stall, hl_rl_v2). Imitation: the first gear engaged GEAR_LOOK s ahead (N if none); demo / PPO: gear_schedule.
GEAR_LOOK = (0.6, 1.6)
# upshift above / downshift below (km/h) for gear 1..5 -> next; the clips shift 1-2 at 23-46, 2-3 at 67, 3-4 at 75-89
# up-shift above / down-shift below (km/h) per gear 1..6; 6th in use since the targets go to 250 km/h (2026-11-29)
UP_KMH, DOWN_KMH = (28, 55, 80, 130, 190, 1e4), (0, 18, 40, 65, 110, 160)
# rpm-based shifting (gear_schedule with car, hl_rl since v11): up above UP_RPM (UP_RPM_FAR while the target is more
# than FAR_DV above the speed: accelerate hard), down below DOWN_RPM; rpm = wheel speed x ratio of the gear (not the
# engine, which is free while the clutch is open)
UP_RPM, UP_RPM_FAR, FAR_DV, DOWN_RPM = 2300.0, 4000.0, 30 / 3.6, 1200.0
BRAKE_DV = 1.0  # m/s: target this far below the speed = braking (no downshift, roll)


def studio_car():
    sys.path.insert(0, str(STUDIO / "backend"))
    import car_dynamics as CD  # noqa: PLC0415
    rig = json.load(open(STUDIO / "assets/car/bmw_m3_e92/rig.json"))
    return rig, dict(CD.DEFAULT_VEHICLE, **(rig.get("vehicle") or {}))


class Controls:
    """joint values (CAR_JOINTS) -> studio controls (car_torch order), torch version of eval_car.to_controls."""

    def __init__(self, m, lay, rig, dev):
        self.scale = torch.tensor(control_scale(m, rig["controls"]), dtype=torch.float32, device=dev)
        self.ci = torch.tensor([lay.ind.index(n) for n in CAR_JOINTS], device=dev)
        self.perm = torch.tensor([0, 3, 2, 1, 5, 4, 6], device=dev)
        self.lo = torch.tensor([-7.85, 0, 0, 0, -1, -2, 0], device=dev)
        self.hi = torch.tensor([7.85, 1, 1, 1, 1, 1, 1], device=dev)

    def __call__(self, q):
        c = (q[..., self.ci] / self.scale)[..., self.perm]
        return torch.maximum(torch.minimum(c, self.hi), self.lo)


def curvature(steer, veh):
    return torch.tan(steer / veh["steering_ratio"]) / veh["wheelbase"]


def ref_drive(lib, ctl, rig, veh, dev):
    """The car state of every reference frame (the studio's drive of the clip's own controls, from its start state)."""
    n = len(lib.names)
    car = Car(n, rig["controls"]["gear"]["gears"], veh, dev)
    st = [np.load(STUDIO / "exports/driver" / f"{x}.npz", allow_pickle=True) for x in lib.names]
    car.reset(torch.arange(n, device=dev), v=torch.tensor([float(z["car_v"][0]) for z in st]),
              rpm=torch.tensor([float(z["car_rpm"][0]) for z in st]),
              running=torch.tensor([bool(z["car_rpm"][0] > 400) for z in st]))
    out = {k: torch.zeros(lib.total, dtype=getattr(car, k).dtype, device=dev) for k in Car.FIELDS}
    C = ctl(lib.q)
    for t in range(int(lib.lens.max())):
        g = torch.minimum(lib.start + t, lib.end - 1)
        if t:
            car.step(C[g])
        ok = t < lib.lens
        for k in Car.FIELDS:
            out[k][g[ok]] = getattr(car, k)[ok]
    out["v"] = torch.where(torch.hypot(out["vx"], out["vy"]) > 1e-6, torch.copysign(torch.hypot(out["vx"], out["vy"]), out["vx"]), 0.0)
    out["steer"] = C[:, 0]
    return out


def car_feats(car):
    g = F.one_hot(torch.where(car.gear < 0, len(GEARS), car.gear), len(GEARS) + 1)  # -1 (just reset) = neutral
    return torch.cat([torch.stack([car.v / 10, car.rpm / 5000, car.eng, car.running.float(), car.locked.float(),
                                   car.rr], -1), g.float()], -1)


def command(v_tgt, k_tgt, v, g_tgt):
    """(target speed m/s, target curvature 1/m, current speed, target gear index (GEARS, NEUTRAL)) -> FiLM input."""
    # speed error clipped at +-15 m/s: fixed targets jump up to 100 km/h (2026-11-29); the WASD ramps stayed within 5
    return torch.cat([torch.stack([v_tgt / 10, ((v_tgt - v) / 5).clamp(-3, 3), k_tgt * 5, (v_tgt < -0.1).float()], -1),
                      F.one_hot(g_tgt, len(GEARS) + 1).float()], -1)


def ref_gear_target(lib, ref, idx):
    g = torch.full_like(idx, NEUTRAL)
    gear = torch.where(ref["gear"] < 0, NEUTRAL, ref["gear"])
    for off in range(int(GEAR_LOOK[1] * 50), int(GEAR_LOOK[0] * 50) - 1, -5):  # nearest engaged gear wins
        x = gear[torch.minimum(idx + off, lib.last(idx))]
        g = torch.where(x != NEUTRAL, x, g)
    return g


def gear_schedule(g, v, v_tgt, car=None):
    """The demo's / PPO's target gear from the current target gear, speed and target speed (m/s). Braking (target
    BRAKE_DV below the speed): no downshift, below the gear's band N (roll on the clutch / in neutral). Otherwise up /
    down by the speed bands; from N the band's gear (1 from a stop) once the target asks for at least the speed again;
    R for a reverse target from standstill. (Downshifting 2 -> 1 while braking to a stop stalled the engine: the shift
    took the clutch too late, demo with the shift teacher 2026-11-26.) With car: up / down by rpm (UP_RPM ...)
    instead of the speed bands; the bands still pick the gear from N / R."""
    R_ = GEARS.index("R")
    kmh = v * 3.6
    up = torch.tensor(UP_KMH, device=v.device)
    down = torch.tensor(DOWN_KMH, device=v.device)
    braking = v_tgt < v - BRAKE_DV
    band = (down[1:6] <= kmh[:, None]).sum(-1)  # gear index for this speed (0..5)
    fwd = g.clamp(max=5)  # 0..5 = gears 1..6
    fwd = torch.where((g == R_) | (g == NEUTRAL), band, fwd)
    if car is None:
        fwd = torch.where(kmh > up[fwd], fwd + 1, fwd)
        low = (fwd > 0) & (kmh < down[fwd])
    else:
        rpm = lambda f: car.wr.abs() * car.ratio[f] * 30 / math.pi  # noqa: E731
        up_rpm = torch.where(v_tgt - v > FAR_DV, UP_RPM_FAR, UP_RPM)
        fwd = torch.where((rpm(fwd) > up_rpm) & (fwd < 5), fwd + 1, fwd)
        low = (fwd > 0) & (rpm(fwd) < DOWN_RPM)
    out = torch.where(low & ~braking, fwd - 1, fwd)
    # rolling: braking below the band, or in N and not asked to speed up yet
    out = torch.where((braking & (kmh < down[fwd].clamp(min=8))) | ((g == NEUTRAL) & braking), NEUTRAL, out)
    stopped = v.abs() < 0.5
    out = torch.where(stopped & (v_tgt.abs() < 0.1), NEUTRAL, out)  # waiting: N, a gear goes in to pull away
    out = torch.where((v_tgt < -0.1) & (stopped | (g == R_)), R_, out)
    return torch.where((v_tgt >= 0) & (g == R_) & ~stopped, R_, out)  # stay in R until stopped


class FiLMPolicy(nn.Module):
    def __init__(self, in_dim, cmd_dim=CMD_DIM, z_dim=Z_DIM, hidden=(1024, 512, 256)):
        super().__init__()
        dims = (in_dim, *hidden)
        self.lin = nn.ModuleList(nn.Linear(i, o) for i, o in zip(dims[:-1], dims[1:]))
        self.ln = nn.ModuleList(nn.LayerNorm(o) for o in hidden)
        self.film = nn.Sequential(nn.Linear(cmd_dim, 256), nn.ELU(), nn.Linear(256, 2 * sum(hidden)))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        self.out = nn.Linear(hidden[-1], z_dim)
        self.hidden = hidden

    def pre(self, x, cmd):
        """output before the tanh (the PPO mean; the value net's value)."""
        gb = self.film(cmd).split([2 * h for h in self.hidden], -1)
        h = x
        for lin, ln, p in zip(self.lin, self.ln, gb):
            g, b = p.chunk(2, -1)
            h = F.elu(ln(lin(h)) * (1 + g) + b)
        return self.out(h)

    def forward(self, x, cmd):
        return torch.tanh(self.pre(x, cmd))


def hl_input(pi, hist, car):
    return torch.cat([pi.o_norm(hist).flatten(-2), car_feats(car)], -1)


def setup(ckpt, n, dev):
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    ta = ck["args"]
    _, m = load_model(body=ta["body"])
    env = CpuSimEnv(n, dev, body=ta["body"]) if dev == "cpu" else SimEnv(n, dev, body=ta["body"])
    env.unstick = True
    lay = env.lay
    kin = Kin(m, lay, bodies=tracked(ta["body"]), device=dev)
    lib = MotionLib(ta["data"], lay, kin, fps=round(1 / env.dt),
                    exclude=[x for x in ta["exclude"].split(",") if x] + list(NON_DRIVING), device=dev)
    task = Task(lay, kin, lib, rest_pose(m, lay, lib, ck), env.dt, fail_dist=ta["fail_dist"], device=dev)
    pi = make_policy(task.obs_dim, task.goal_dim, lay.nu, ta).to(dev)
    pi.load_state_dict(ck["pi"])
    pi.eval().requires_grad_(False)
    rig, veh = studio_car()
    ctl = Controls(m, lay, rig, dev)
    ref = ref_drive(lib, ctl, rig, veh, dev)
    car = Car(n, rig["controls"]["gear"]["gears"], veh, dev)
    return ta, env, lay, lib, task, pi, ctl, ref, car, veh


def fail_of(task, t, teach, scale, palm=False):
    """Teacher episodes: the training failure (body, palms, car controls). Student episodes: body and palms only,
    `scale` times wider - the student knows the command, not the reference's timing (when to shift, which hand
    regrips), a car-control mismatch with the reference is not a failure of the driving task; the palms (in the wheel
    frame vs the reference hand) only with palm=True: a regrip at another time ended 18 of 18 student failures
    (hl_v2 it2000) - the body distance still covers the hands (tracked bodies). why: the student's
    reasons (ratio > 1 under its own criterion; car = what the full criterion would add)."""
    rb, rp, rc = t["dist"] / task.fail_dist, t["palm"], t["car_rms"] / task.CAR_FAIL
    full = torch.maximum(torch.maximum(rb, rp), rc) > 1
    stud = (torch.maximum(rb, rp) if palm else rb) / scale > 1
    why = dict(body=rb / scale > 1, palm=rp / scale > 1, car=rc > 1)
    return torch.where(teach, full, stud), why


def ref_command(lib, ref, veh, idx, v):
    fps = 50
    fv = torch.minimum(idx + int(CMD_V_LOOK * fps), lib.last(idx))
    fk = torch.minimum(idx + int(CMD_K_LOOK * fps), lib.last(idx))
    return command(ref["v"][fv], curvature(ref["steer"][fk], veh), v, ref_gear_target(lib, ref, idx))


def train(a):
    dev = "cuda:0"
    out = os.path.join("logs", "supermimic", a.run)
    os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out, "args.json"), "w"), indent=1)
    logf = open(os.path.join(out, "log.jsonl"), "a")
    N = a.envs
    ta, env, lay, lib, task, pi, ctl, ref, car, veh = setup(a.ckpt, N, dev)
    H = ta["hist"]
    hl = FiLMPolicy(H * task.obs_dim + CAR_DIM).to(dev)
    opt = torch.optim.Adam(hl.parameters(), lr=a.lr)
    if a.init:  # continue an imitation run (weights + optimiser)
        hk = torch.load(a.init, map_location=dev, weights_only=False)
        hl.load_state_dict(hk["hl"])
        opt.load_state_dict(hk["opt"])
    # start frames: any frame of a clip at least 2 s before its end
    ok_start = torch.arange(lib.total, device=dev) <= lib.last(torch.arange(lib.total, device=dev)) - 100
    starts = ok_start.nonzero().squeeze(-1)
    ids = torch.arange(N, device=dev)
    idx = torch.zeros(N, dtype=torch.long, device=dev)
    teach = torch.ones(N, dtype=torch.bool, device=dev)
    ep_t = torch.zeros(N, dtype=torch.long, device=dev)
    hist = torch.zeros(N, H, task.obs_dim, device=dev)
    D = H * task.obs_dim + CAR_DIM
    B = a.buffer
    bx, bc, bz = (torch.zeros(B, D, device=dev), torch.zeros(B, CMD_DIM, device=dev), torch.zeros(B, Z_DIM, device=dev))
    nb, wp = 0, 0
    st = dict(ep=0, fail=0, stall=0, len=0.0, loss=0.0, n=0, ep_s=0, fail_s=0, stall_s=0, why_body=0, why_palm=0, why_car=0)

    def reset(r, beta):
        if r.numel() == 0:
            return
        idx[r] = starts[torch.randint(len(starts), (r.numel(),), device=dev)]
        env.reset(r, lib, idx, rsi=True, noise=a.rsi_noise)
        car.set(r, {k: ref[k][idx[r]] for k in Car.FIELDS})
        car.eng[r] = 0.0
        hist[r] = task.obs(env.state()[r])[:, None]
        teach[r] = torch.rand(r.numel(), device=dev) < beta
        ep_t[r] = 0

    reset(ids, 1.0)
    s = env.state()
    t0 = time.time()
    for it in range(a.iters):
        beta = max(a.beta_min, 1 - it / a.beta_iters)
        with torch.no_grad():
            x = hl_input(pi, hist, car)
            cmd = ref_command(lib, ref, veh, idx, car.v)
            zt = pi.latent(task.goal(s, idx))
            zs = hl(x, cmd)
            z = torch.where(teach[:, None], zt, zs)
            s = env.step(pi.decode(z, hist))
            ev = car.step(ctl(lay.split(s)[0]))
            idx = torch.minimum(idx + 1, lib.last(idx))
            hist = torch.cat([hist[:, 1:], task.obs(s)[:, None]], 1)
            ep_t += 1
            fail, why = fail_of(task, task.tracking(s, idx), teach, a.fail_scale, bool(a.palm))
            fail |= ~torch.isfinite(s).all(-1)
            done = fail | ev["stall"] | (idx >= lib.last(idx)) | (ep_t >= a.ep_len * 50)
            # ring buffer
            k = torch.arange(N, device=dev) + wp
            k = k % B
            bx[k], bc[k], bz[k] = x, cmd, zt
            wp, nb = (wp + N) % B, min(B, nb + N)
        for _ in range(a.updates):
            j = torch.randint(nb, (a.batch,), device=dev)
            loss = (hl(bx[j], bc[j]) - bz[j]).square().sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        st["loss"] += float(loss)
        st["n"] += 1
        d = done.nonzero().squeeze(-1)
        if d.numel():
            stu = ~teach[d]
            st["ep"] += d.numel()
            st["fail"] += int(fail[d].sum())
            st["stall"] += int(ev["stall"][d].sum())
            st["len"] += float(ep_t[d].sum()) / 50
            for k_, w_ in why.items():
                st[f"why_{k_}"] += int((w_[d] & fail[d] & stu).sum())
            st["ep_s"] += int(stu.sum())
            st["fail_s"] += int((fail[d] & stu).sum())
            st["stall_s"] += int((ev["stall"][d] & stu).sum())
            reset(d, beta)
            s = env.state()
        if (it + 1) % a.log_every == 0:
            e = max(st["ep"], 1)
            es = max(st["ep_s"], 1)
            rec = dict(it=it + 1, h=round((time.time() - t0) / 3600, 3), beta=round(beta, 3),
                       loss=round(st["loss"] / st["n"], 4), ep=st["ep"], ep_len_s=round(st["len"] / e, 2),
                       fail_rate=round(st["fail"] / e, 3), stall_rate=round(st["stall"] / e, 3),
                       student_eps=st["ep_s"], student_fail=round(st["fail_s"] / es, 3),
                       student_stall=round(st["stall_s"] / es, 3),
                       student_why={k[4:]: st[k] for k in st if k.startswith("why_")}, mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
            print(json.dumps(rec), flush=True)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            st = {k: 0 if isinstance(v, int) else 0.0 for k, v in st.items()}
        if (it + 1) % a.save_every == 0 or it + 1 == a.iters:
            ck = dict(hl=hl.state_dict(), opt=opt.state_dict(), it=it + 1, args=vars(a))
            torch.save(ck, os.path.join(out, f"ckpt_{it + 1}.pt"))
            torch.save(ck, os.path.join(out, "last.pt"))


def evaluate(a):
    """Whole driving clips from their first frame (R runs each, start noise), teacher (encoder) vs student: tracking
    ok, stalls, gear without clutch, |speed - reference speed|."""
    dev = "cuda:0"
    hk = torch.load(a.eval, map_location=dev, weights_only=False)
    ha = hk["args"]
    R = a.R
    ta0 = torch.load(ha["ckpt"], map_location="cpu", weights_only=False)["args"]
    skip = set(x for x in ta0["exclude"].split(",") if x) | set(NON_DRIVING)
    N = sum(f[:-4] not in skip for f in os.listdir(ta0["data"]) if f.endswith(".npz")) * R
    ta, env, lay, lib, task, pi, ctl, ref, car, veh = setup(ha["ckpt"], N, dev)
    H = ta["hist"]
    hl = FiLMPolicy(H * task.obs_dim + CAR_DIM).to(dev)
    hl.load_state_dict(hk["hl"])
    hl.eval()
    c = torch.arange(len(lib.names), device=dev).repeat_interleave(R)
    for mode in ("teacher", "student"):
        torch.manual_seed(0)
        ids = torch.arange(N, device=dev)
        idx = lib.start[c].clone()
        env.reset(ids, lib, idx, rsi=True, noise=0.05)
        car.set(ids, {k: ref[k][idx] for k in Car.FIELDS})
        s = env.state()
        hist = task.obs(s)[:, None].repeat(1, H, 1)
        alive = torch.ones(N, dtype=torch.bool, device=dev)
        drive_ok = torch.ones(N, dtype=torch.bool, device=dev)
        no = torch.zeros(N, dtype=torch.bool, device=dev)
        stall = torch.zeros(N, dtype=torch.bool, device=dev)
        gnc = torch.zeros(N, dtype=torch.bool, device=dev)
        dv, cnt = torch.zeros(N, device=dev), torch.zeros(N, device=dev)
        with torch.no_grad():
            for _ in range(int(lib.lens.max()) - 1):
                if mode == "teacher":
                    z = pi.latent(task.goal(s, idx))
                else:
                    z = hl(hl_input(pi, hist, car), ref_command(lib, ref, veh, idx, car.v))
                s = env.step(pi.decode(z, hist))
                ev = car.step(ctl(lay.split(s)[0]))
                run = idx < lib.last(idx)
                idx = torch.minimum(idx + 1, lib.last(idx))
                hist = torch.cat([hist[:, 1:], task.obs(s)[:, None]], 1)
                t = task.tracking(s, idx)
                alive &= ~(task.failed(t) & run)
                drive_ok &= ~(fail_of(task, t, no, ha.get("fail_scale", 1.5), bool(ha.get("palm", 0)))[0] & run)
                stall |= ev["stall"] & run
                gnc |= ev["gear_no_clutch"] & run
                dv += (car.v - ref["v"][idx]).abs() * run
                cnt += run
        print(f"{mode:8s} ok {int(alive.sum())}/{N}  ok ohne Autobedienung {int(drive_ok.sum())}/{N}  abgewürgt {int(stall.sum())}  Gang ohne Kupplung {int(gnc.sum())}  "
              f"|v - v_ref| {3.6 * float((dv / cnt.clamp(min=1)).mean()):.1f} km/h", flush=True)
        for k, n in enumerate(lib.names):
            m_ = c == k
            print(f"   {n[:40]:40s} ok {int(alive[m_].sum())}/{R} fahren ok {int(drive_ok[m_].sum())}/{R} stall {int(stall[m_].sum())} "
                  f"|dv| {3.6 * float((dv / cnt.clamp(min=1))[m_].mean()):5.1f} km/h")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="logs/supermimic/driver_fb_v13_robust/ckpt_86000.pt")
    p.add_argument("--run", default="hl_v1")
    p.add_argument("--envs", type=int, default=512)
    p.add_argument("--iters", type=int, default=20_000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--buffer", type=int, default=65_536)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--updates", type=int, default=2)
    p.add_argument("--beta_iters", type=int, default=5000, help="teacher share 1 -> beta_min over this many iterations")
    p.add_argument("--beta_min", type=float, default=0.0)
    p.add_argument("--ep_len", type=float, default=10.0)
    p.add_argument("--fail_scale", type=float, default=1.5, help="student episodes: body / palm fail thresholds this much wider")
    p.add_argument("--palm", type=int, default=0, help="student episodes: also the palm failure")
    p.add_argument("--rsi_noise", type=float, default=0.05)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--save_every", type=int, default=2000)
    p.add_argument("--init", default="", help="imitation checkpoint to continue from (use --beta_iters 1: student only)")
    p.add_argument("--eval", default="")
    p.add_argument("--R", type=int, default=4)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    evaluate(a) if a.eval else train(a)


if __name__ == "__main__":
    main()
