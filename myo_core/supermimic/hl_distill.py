"""DAgger: one driving controller from two teachers. The student drives the targets of hl_rl.py (fixed
targets that jump, launches from rest, gear_schedule); in every state it visits it learns the z the teachers would give there:
the shift teacher (hl_shift.py) while a gear change is due (car gear != target gear, then until the target gear is in,
the clutch up and the right hand back on the wheel, at most --shift_s), otherwise the driving controller it started
from (so driving / steering are kept). At first the teachers drive (beta), then more and more the student.

    .venv/Scripts/python.exe -m myo_core.supermimic.hl_distill --drive logs/supermimic/hl_rl_v7c_v14/ckpt_1100.pt \
        --shift logs/supermimic/hl_shift_v2/last.pt --run hl_dist_v1
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import time

import torch

from .car_torch import GEARS, Car
from .hl import CAR_DIM, CMD_DIM, NEUTRAL, FiLMPolicy, command, curvature, gear_schedule, hl_input, ref_gear_target, setup
from .hl_rl import HAND_R, HANDS_OFF_S, WARM_S, Targets
from .hl_shift import CLUTCH_UP, ON_WHEEL
from .models import Z_DIM


def load_hl(path, D, dev):
    hk = torch.load(path, map_location=dev, weights_only=False)
    net = FiLMPolicy(D).to(dev)
    net.load_state_dict(hk["hl"])
    return net, hk


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--drive", required=True, help="driving controller: teacher outside shifts and the student's start")
    p.add_argument("--shift", required=True, help="shift teacher (hl_shift.py)")
    p.add_argument("--run", default="hl_dist_v1")
    p.add_argument("--envs", type=int, default=512)
    p.add_argument("--iters", type=int, default=20_000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--buffer", type=int, default=131_072)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--updates", type=int, default=2)
    p.add_argument("--beta_iters", type=int, default=5000, help="teacher share 1 -> beta_min over this many iterations")
    p.add_argument("--beta_min", type=float, default=0.0)
    p.add_argument("--w_shift", type=float, default=3.0, help="loss weight of the shift samples (rarer, the new skill)")
    p.add_argument("--shift_s", type=float, default=2.0)
    p.add_argument("--ep_len", type=float, default=20.0)
    p.add_argument("--hold", default="4,10")
    p.add_argument("--level", type=float, default=0.2, help="target jump size (hl_rl.Targets level, fixed here)")
    p.add_argument("--launch", type=float, default=0.5)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--save_every", type=int, default=2000)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda:0"
    out = os.path.join("logs", "supermimic", a.run)
    os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out, "args.json"), "w"), indent=1)
    logf = open(os.path.join(out, "log.jsonl"), "a")
    ckpt = torch.load(a.drive, map_location="cpu", weights_only=False)["args"]["ckpt"]
    N = a.envs
    ta, env, lay, lib, task, pi, ctl, ref, car, veh = setup(ckpt, N, dev)
    H, dt = ta["hist"], env.dt
    D = H * task.obs_dim + CAR_DIM
    drive, _ = load_hl(a.drive, D, dev)
    shift, _ = load_hl(a.shift, D, dev)
    student, _ = load_hl(a.drive, D, dev)
    drive.eval().requires_grad_(False)
    shift.eval().requires_grad_(False)
    opt = torch.optim.Adam(student.parameters(), lr=a.lr)
    wheel = task.kin.names.index("steering_wheel")
    palm_r = task.kin.names.index("thirdmc_r")
    # episodes as in hl_rl.py
    starts = (torch.arange(lib.total, device=dev) <= lib.last(torch.arange(lib.total, device=dev)) - 100).nonzero().squeeze(-1)
    still = starts[ref["v"][starts].abs() < 0.3]
    g_ref = ref["gear"][still]
    still = still[(ctl(lib.q[still])[:, 3] >= 0.65) | (g_ref < 0) | (g_ref >= NEUTRAL)]
    w_idle = car.V["idle_rpm"] * 3.141592653589793 / 30
    Z = lambda *sh, **kw: torch.zeros(*sh, device=dev, **kw)  # noqa: E731
    lau, teach, shifting = Z(N, dtype=torch.bool), Z(N, dtype=torch.bool), Z(N, dtype=torch.bool)
    wrong0, got = Z(N, dtype=torch.bool), Z(N, dtype=torch.bool)
    idx, ep_t = Z(N, dtype=torch.long), Z(N, dtype=torch.long)
    off_t, in_t = Z(N), Z(N)
    g_tgt = Z(N, dtype=torch.long)
    TG = Targets(N, dev, tuple(float(x) for x in a.hold.split(",")), a.level)
    hist = Z(N, H, task.obs_dim)

    def reset(r, beta):
        if r.numel() == 0:
            return
        idx[r] = starts[torch.randint(len(starts), (r.numel(),), device=dev)]
        lau[r] = torch.rand(r.numel(), device=dev) < a.launch
        la = r[lau[r]]
        idx[la] = still[torch.randint(len(still), (la.numel(),), device=dev)]
        env.reset(r, lib, idx, rsi=True, noise=0.05)
        car.set(r, {k: ref[k][idx[r]] for k in Car.FIELDS})
        car.eng[r] = 0.0
        hist[r] = task.obs(env.state()[r])[:, None]
        TG.set(r, ref["v"][idx[r]], curvature(ref["steer"][idx[r]], veh))
        g_tgt[r] = ref_gear_target(lib, ref, idx[r])
        ep_t[r], off_t[r], in_t[r] = 0, 0.0, 0.0
        shifting[r], got[r] = False, False
        teach[r] = torch.rand(r.numel(), device=dev) < beta
        car.running[la] = True
        car.we[la] = car.we[la].clamp(min=w_idle)
        TG.wait(la)
        g_tgt[la] = NEUTRAL
        wrong0[r] = False
        wrong0[la] = car.gear[la] != 0  # launch stats: not in 1st at the start ... 1st within 5 s

    reset(torch.arange(N, device=dev), 1.0)
    s = env.state()
    B = a.buffer
    bx, bc, bz, bs = Z(B, D), Z(B, CMD_DIM), Z(B, Z_DIM), Z(B, dtype=torch.bool)
    nb, wp = 0, 0
    st = collections.Counter()
    t0 = time.time()
    for it in range(a.iters):
        beta = max(a.beta_min, 1 - it / a.beta_iters)
        with torch.no_grad():
            x = hl_input(pi, hist, car)
            c = command(TG.v, TG.k, car.v, g_tgt)
            zt = torch.where(shifting[:, None], shift(x, c), drive(x, c))
            z = torch.where(teach[:, None], zt, student(x, c))
            s = env.step(pi.decode(z, hist))
            q = lay.split(s)[0]
            cq = torch.where((ep_t < WARM_S / dt)[:, None], ctl(lib.q[idx]), ctl(q))
            ev = car.step(cq)
            hist = torch.cat([hist[:, 1:], task.obs(s)[:, None]], 1)
            idx = torch.minimum(idx + 1, lib.last(idx))
            ep_t += 1
            j = (torch.arange(N, device=dev) + wp) % B
            bx[j], bc[j], bz[j], bs[j] = x, c, zt, shifting
            wp, nb = (wp + N) % B, min(B, nb + N)
            st["n"] += N
            st["shift_steps"] += int(shifting.sum())
            # target process, then who teaches the next step
            TG.step(car.v, dt)
            g_tgt = gear_schedule(g_tgt, car.v, TG.v)
            P, _ = task.kin(q)
            back = ((P[:, palm_r] - P[:, wheel]).norm(dim=-1) < ON_WHEEL) & (ctl(q)[:, 3] < CLUTCH_UP)
            wrong = torch.where(car.gear < 0, NEUTRAL, car.gear) != g_tgt  # also to N: take the gear out
            in_t = torch.where(wrong, torch.zeros_like(in_t), in_t + dt)
            shifting = wrong | (shifting & ~back & (in_t <= a.shift_s))
            got |= (car.gear == 0) & (ep_t * dt <= 5.0)
            off = ((P[:, task.palm_i] - P[:, wheel:wheel + 1]).norm(dim=-1) > HAND_R).all(-1)
            off_t = torch.where(off, off_t + dt, torch.zeros_like(off_t))
            bad = ~torch.isfinite(s).all(-1)
            done = ev["stall"] | (off_t > HANDS_OFF_S) | bad | (ep_t >= a.ep_len / dt)
        for _ in range(a.updates):
            j = torch.randint(nb, (a.batch,), device=dev)
            err = (student(bx[j], bc[j]) - bz[j]).square().sum(-1)
            w = torch.where(bs[j], a.w_shift, 1.0)
            loss = (w * err).sum() / w.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            st["loss"] += float(loss)
            st["loss_shift"] += float(err[bs[j]].sum())
            st["n_shift"] += int(bs[j].sum())
            st["loss_drive"] += float(err[~bs[j]].sum())
            st["n_drive"] += int((~bs[j]).sum())
            st["upd"] += 1
        d = done.nonzero().squeeze(-1)
        if d.numel():
            for name, m_ in (("t", teach[d]), ("s", ~teach[d])):
                ld = m_ & lau[d]
                st[f"ep_{name}"] += int(m_.sum())
                st[f"stall_{name}"] += int((ev["stall"][d] & m_).sum())
                st[f"hands_{name}"] += int(((off_t[d] > HANDS_OFF_S) & m_).sum())
                st[f"l_{name}"] += int(ld.sum())
                st[f"l_go_{name}"] += int((ld & (car.v[d].abs() > 2.0)).sum())
                st[f"l_wrong_{name}"] += int((ld & wrong0[d]).sum())
                st[f"l_shift_{name}"] += int((ld & wrong0[d] & got[d]).sum())
            reset(d, beta)
            s = env.state()
        if (it + 1) % a.log_every == 0:
            rec = dict(it=it + 1, h=round((time.time() - t0) / 3600, 3), beta=round(beta, 3),
                       loss=round(st["loss"] / st["upd"], 4),
                       loss_shift=round(st["loss_shift"] / max(st["n_shift"], 1), 4),
                       loss_drive=round(st["loss_drive"] / max(st["n_drive"], 1), 4),
                       shift_share=round(st["shift_steps"] / max(st["n"], 1), 3),
                       reached=TG.curriculum(up=2.0, min_n=1))  # up > 1: share only, level stays
            for name in ("t", "s"):
                e, le = max(st[f"ep_{name}"], 1), max(st[f"l_{name}"], 1)
                rec.update({f"ep_{name}": st[f"ep_{name}"], f"stall_{name}": round(st[f"stall_{name}"] / e, 3),
                            f"hands_{name}": round(st[f"hands_{name}"] / e, 3),
                            f"launch_go_{name}": round(st[f"l_go_{name}"] / le, 3),
                            f"launch_shift_{name}": round(st[f"l_shift_{name}"] / max(st[f"l_wrong_{name}"], 1), 3)})
            rec["mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            print(json.dumps(rec), flush=True)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            st = collections.Counter()
        if (it + 1) % a.save_every == 0 or it + 1 == a.iters:
            ck = dict(hl=student.state_dict(), opt=opt.state_dict(), it=it + 1, args={**vars(a), "ckpt": ckpt})
            torch.save(ck, os.path.join(out, f"ckpt_{it + 1}.pt"))
            torch.save(ck, os.path.join(out, "last.pt"))


if __name__ == "__main__":
    main()
