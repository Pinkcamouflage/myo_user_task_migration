"""Shift teacher: a FiLM controller (hl.py architecture, same inputs) imitating the frozen SuperMimic encoder on the
shift segments of the clips only. A segment starts SHIFT_PRE s before the right hand leaves the wheel, the clutch goes
down, the lever into a new gear, the clutch comes back and it ends SHIFT_POST s after the hand is back on the wheel.
The command's gear slot holds that segment's target gear for the whole segment (hl.py: the first gear engaged 0.6-1.6
s ahead, so the timing of the shift was left to guess); speed / curvature as in hl.py.

Why: PPO from the driving controller never discovered the shift from neutral (hl_rl_v5..v7: lever stayed in N, hand
~25 cm off the knob, shaping did not help); the clips have ~150 wheel -> knob -> wheel cycles to imitate.

    .venv/Scripts/python.exe -m myo_core.supermimic.hl_shift --run hl_shift_v1 --init logs/supermimic/hl_rl_v6_v14/ckpt_1000.pt
    .venv/Scripts/python.exe -m myo_core.supermimic.hl_shift --eval logs/supermimic/hl_shift_v1/last.pt
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import time

import torch

from .car_torch import GEARS, Car
from .hl import CAR_DIM, CMD_DIM, CMD_K_LOOK, CMD_V_LOOK, NEUTRAL, FiLMPolicy, command, curvature, fail_of, hl_input, setup
from .models import Z_DIM

SHIFT_PRE, SHIFT_POST, SHIFT_MAX = 0.3, 0.2, 5.0  # s
CLUTCH_LEAD = 2.0  # s, how far back a clutch press before the hand leaves the wheel moves the segment start
ON_WHEEL = 0.26  # m, right palm - wheel centre (on the rim ~0.20, at the knob > 0.4)
CLUTCH_UP = 0.35  # released: below the bite point (0.5) with margin
CLUTCH_WAIT = 1.5  # s after the hand is back: the end waits this long at most for the clutch to come up (reverse creeps
# on a slipping clutch for 4-20 s in the clips, pulling away often takes longer too); success then asks for the clutch
# no higher than the reference's at the end + CLUTCH_TOL (the reference itself is below the bite point at 61 of 129 ends)
CLUTCH_TOL = 0.15


def gear_name(g):
    return GEARS[g] if 0 <= g < len(GEARS) else "N"


def segments(lib, ref, task, ctl):
    """(start, end, target gear, start gear) of every shift with the right hand from and back to the wheel; the end
    waits up to CLUTCH_WAIT for the clutch to come back up too (pulling away: released ~1 s after the hand is back)."""
    wheel, palm = task.kin.names.index("steering_wheel"), task.kin.names.index("thirdmc_r")
    on = ((lib.bp[:, palm] - lib.bp[:, wheel]).norm(dim=-1) < ON_WHEEL).tolist()
    up = (ctl(lib.q)[:, 3] < CLUTCH_UP).tolist()
    gear = torch.where(ref["gear"] < 0, NEUTRAL, ref["gear"]).tolist()
    clip = lib.clip_of.tolist()
    st, en = lib.start.tolist(), lib.end.tolist()
    out = []
    for i in range(1, lib.total):
        if clip[i] != clip[i - 1] or gear[i] == gear[i - 1] or on[i]:  # on: lever not moved by hand
            continue
        c = clip[i]
        f0 = i
        while f0 > st[c] and not on[f0]:
            f0 -= 1
        f1 = i
        while f1 < en[c] - 1 and not on[f1]:
            f1 += 1
        if not (on[f0] and on[f1]):  # hand began / ended elsewhere (knob at the clip start, clip end)
            continue
        w = f1
        while w < min(en[c] - 1, f1 + int(CLUTCH_WAIT * 50)) and not up[w]:
            w += 1
        f1 = w
        # start before the clutch goes down too (pulling away: clutch first, then the hand), so the teacher learns to
        # begin a shift from rest, clutch up (v9 only continued one: in the game it revved in N, 2026-12-07); a clutch
        # held down longer than CLUTCH_LEAD (waiting) keeps the hand-based start
        c0 = f0
        while c0 > max(st[c], f0 - int(CLUTCH_LEAD * 50)) and not up[c0]:
            c0 -= 1
        f0 = c0 if up[c0] else f0
        s, e = max(st[c], f0 - int(SHIFT_PRE * 50)), min(en[c] - 1, f1 + int(SHIFT_POST * 50))
        if e - s > SHIFT_MAX * 50 or gear[s] == gear[i]:
            continue
        # to N: only a gear taken out (rolling while braking, waiting) - not the neutral passed through within a shift
        if gear[i] == NEUTRAL and any(x != NEUTRAL for x in gear[i:e + 1]):
            continue
        out.append((s, e, gear[i], gear[s]))
    return torch.tensor(out, dtype=torch.long, device=lib.q.device)


def teacher_command(v_tgt, k_tgt, car, g, lead=5.0):
    """The teacher's command outside the clips: its own speed until the target gear is in, then the target speed at
    most `lead` m/s away. In the clips the look-ahead speed stays near the current one through a shift; given the
    driving target (20 km/h at rest) the teacher revved in N with the hand on the wheel (game, 2026-12-07).
    lead 2 m/s (hl_rl_v18 it0-780) kept the policy from accelerating while it imitated; 5 m/s since v18b."""
    vt = torch.minimum(torch.maximum(v_tgt, car.v - lead), car.v + lead)
    return command(torch.where(car.gear == g, vt, car.v), k_tgt, car.v, g)


def shift_command(lib, ref, veh, idx, v, g, vofs=0.0):
    fv = torch.minimum(idx + int(CMD_V_LOOK * 50), lib.last(idx))
    fk = torch.minimum(idx + int(CMD_K_LOOK * 50), lib.last(idx))
    sign = 1.0 - 2.0 * (g == GEARS.index("R")).float()  # offset away from 0 in the target gear's direction
    return command(ref["v"][fv] + sign * vofs, curvature(ref["steer"][fk], veh), v, g)


def success(task, ctl, gear, q, g, c_ref):
    """target gear in, clutch back up as far as the reference's (c_ref), right palm back on the wheel"""
    P, _ = task.kin(q)
    wheel, palm = task.kin.names.index("steering_wheel"), task.kin.names.index("thirdmc_r")
    on = (P[:, palm] - P[:, wheel]).norm(dim=-1) < ON_WHEEL
    gear_ok = gear == g
    clutch_ok = ctl(q)[:, 3] <= c_ref + CLUTCH_TOL
    return gear_ok & clutch_ok & on, dict(gear=gear_ok, clutch=clutch_ok, hand=on)


def train(a):
    dev = "cuda:0"
    out = os.path.join("logs", "supermimic", a.run)
    os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out, "args.json"), "w"), indent=1)
    logf = open(os.path.join(out, "log.jsonl"), "a")
    N = a.envs
    ta, env, lay, lib, task, pi, ctl, ref, car, veh = setup(a.ckpt, N, dev)
    seg = segments(lib, ref, task, ctl)
    cref = ctl(lib.q)[:, 3]
    pairs = collections.Counter(f"{gear_name(f)}-{gear_name(t)}" for f, t in seg[:, [3, 2]].tolist())
    print(len(seg), "shift segments", sorted(pairs.items(), key=lambda x: -x[1]), flush=True)
    H = ta["hist"]
    hl = FiLMPolicy(H * task.obs_dim + CAR_DIM).to(dev)
    if a.init:
        hl.load_state_dict(torch.load(a.init, map_location=dev, weights_only=False)["hl"])
    opt = torch.optim.Adam(hl.parameters(), lr=a.lr)
    # pre-roll: the drive policy drives 0..pre_max s from the segment start (reference held) before the segment runs:
    # the shift then starts from the drive policy's states (foot on the gas, revved in neutral), not the clip's pose -
    # from those the clip-start-only teacher froze in the demo (v2, v3)
    drive = None
    if a.drive:
        drive = FiLMPolicy(H * task.obs_dim + CAR_DIM).to(dev)
        drive.load_state_dict(torch.load(a.drive, map_location=dev, weights_only=False)["hl"])
        drive.eval()
    pre = torch.zeros(N, dtype=torch.long, device=dev)
    grace = torch.zeros(N, dtype=torch.long, device=dev)
    ids = torch.arange(N, device=dev)
    k = torch.zeros(N, dtype=torch.long, device=dev)
    idx = torch.zeros(N, dtype=torch.long, device=dev)
    teach = torch.ones(N, dtype=torch.bool, device=dev)
    hist = torch.zeros(N, H, task.obs_dim, device=dev)
    vofs = torch.zeros(N, device=dev)
    # hard segments drawn more often: per-segment student failure rate (EMA), weight floor keeps every segment in
    sfail = torch.ones(len(seg), device=dev)
    retry = torch.zeros(N, dtype=torch.long, device=dev)
    D = H * task.obs_dim + CAR_DIM
    B = a.buffer
    bx, bc, bz = torch.zeros(B, D, device=dev), torch.zeros(B, CMD_DIM, device=dev), torch.zeros(B, Z_DIM, device=dev)
    nb, wp = 0, 0
    st = collections.Counter()

    def reset(r, beta):
        if r.numel() == 0:
            return
        k[r] = torch.multinomial(sfail + a.hard_floor, r.numel(), replacement=True)
        retry[r] = a.retries
        idx[r] = seg[k[r], 0]
        env.reset(r, lib, idx, rsi=True, noise=a.rsi_noise)
        car.set(r, {f: ref[f][idx[r]] for f in Car.FIELDS})
        car.eng[r] = 0.0
        # wider start situations: the drive policy hands over in neutral with the engine revved (~2000/min, gas on)
        # and a speed target already set; the clips start every shift at idle -> the teacher froze there (demo)
        rev = ((car.gear[r] < 0) | (car.gear[r] == NEUTRAL)) & (torch.rand(r.numel(), device=dev) < a.rev_p)
        rpm = 800 + torch.rand(r.numel(), device=dev) * (a.rev_max - 800)
        car.we[r] = torch.where(rev, rpm * math.pi / 30, car.we[r])
        car.eng[r] = torch.where(rev, torch.rand(r.numel(), device=dev) * 0.5, car.eng[r])
        vofs[r] = torch.rand(r.numel(), device=dev) * a.vofs_max
        if drive is not None:
            pre[r] = torch.randint(int(a.pre_max * 50) + 1, (r.numel(),), device=dev)
            grace[r] = int(a.grace * 50)
        hist[r] = task.obs(env.state()[r])[:, None]
        teach[r] = torch.rand(r.numel(), device=dev) < beta

    reset(ids, 1.0)
    s = env.state()
    t0 = time.time()
    loss = torch.zeros(())
    for it in range(a.iters):
        beta = max(a.beta_min, 1 - it / a.beta_iters)
        with torch.no_grad():
            g = seg[k, 2]
            inpre = pre > 0
            x = hl_input(pi, hist, car)
            cmd = shift_command(lib, ref, veh, idx, car.v, torch.where(inpre, seg[k, 3], g), vofs)
            zt = pi.latent(task.goal(s, idx))
            z = torch.where(teach[:, None], zt, hl(x, cmd))
            if drive is not None:
                z = torch.where(inpre[:, None], drive(x, cmd), z)
            s = env.step(pi.decode(z, hist))
            q = lay.split(s)[0]
            ev = car.step(ctl(q))
            idx = torch.where(inpre, idx, torch.minimum(idx + 1, lib.last(idx)))
            hist = torch.cat([hist[:, 1:], task.obs(s)[:, None]], 1)
            fail, _ = fail_of(task, task.tracking(s, idx), teach, a.fail_scale)
            fail &= ~inpre & (grace == 0)
            grace = torch.where(inpre, grace, (grace - 1).clamp(min=0))
            pre = (pre - 1).clamp(min=0)
            fail |= ~torch.isfinite(s).all(-1)
            end = idx >= seg[k, 1]
            # retry instead of giving up: segment over without the target gear -> the reference restarts at the segment
            # start from the current state (no reset). Before, the labels at the segment end said "hand on the wheel"
            # in a wrong gear - the student learnt to stay stuck there (demo v6: 10 s in N on 1-2, R never reached)
            rt = end & (car.gear != g) & (retry > 0) & ~fail & ~ev["stall"]
            idx = torch.where(rt, seg[k, 0], idx)
            retry = retry - rt.long()
            grace = torch.where(rt, int(a.grace * 50), grace)
            st["retry"] += int(rt.sum())
            end &= ~rt
            done = fail | ev["stall"] | end
            m = (~inpre).nonzero().squeeze(-1)
            j = (wp + torch.arange(m.numel(), device=dev)) % B
            bx[j], bc[j], bz[j] = x[m], cmd[m], zt[m]
            wp, nb = (wp + m.numel()) % B, min(B, nb + m.numel())
        for _ in range(a.updates if nb else 0):  # pre-roll: the buffer may still be empty
            j = torch.randint(nb, (a.batch,), device=dev)
            loss = (hl(bx[j], bc[j]) - bz[j]).square().sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        st["loss"] += float(loss)
        st["n"] += 1
        d = done.nonzero().squeeze(-1)
        if d.numel():
            with torch.no_grad():
                ok, why = success(task, ctl, car.gear[d], q[d], g[d], cref[seg[k[d], 1]])
            ok &= end[d] & ~fail[d] & ~ev["stall"][d]
            sd = ~teach[d]
            ks = k[d][sd]
            sfail[ks] = (1 - a.hard_ema) * sfail[ks] + a.hard_ema * (~ok[sd]).float()
            for name, m_ in (("t", teach[d]), ("s", ~teach[d])):
                st[f"ep_{name}"] += int(m_.sum())
                st[f"ok_{name}"] += int((ok & m_).sum())
                st[f"fail_{name}"] += int((fail[d] & m_).sum())
                st[f"stall_{name}"] += int((ev["stall"][d] & m_).sum())
                for w_, v_ in why.items():
                    st[f"{w_}_{name}"] += int((v_ & end[d] & m_).sum())
            reset(d, beta)
            s = env.state()
        if (it + 1) % a.log_every == 0:
            rec = dict(it=it + 1, h=round((time.time() - t0) / 3600, 3), beta=round(beta, 3),
                       loss=round(st["loss"] / st["n"], 4))
            for name in ("t", "s"):
                e = max(st[f"ep_{name}"], 1)
                rec[f"ep_{name}"] = st[f"ep_{name}"]
                for f in ("ok", "fail", "stall", "gear", "clutch", "hand"):
                    rec[f"{f}_{name}"] = round(st[f"{f}_{name}"] / e, 3)
            rec["retry"] = st["retry"]
            rec["hard_top"] = round(float(sfail.max()), 3)
            rec["hard_mean"] = round(float(sfail.mean()), 3)
            rec["mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            print(json.dumps(rec), flush=True)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            st = collections.Counter()
        if (it + 1) % a.save_every == 0 or it + 1 == a.iters:
            ck = dict(hl=hl.state_dict(), opt=opt.state_dict(), it=it + 1, args=vars(a))
            torch.save(ck, os.path.join(out, f"ckpt_{it + 1}.pt"))
            torch.save(ck, os.path.join(out, "last.pt"))


def evaluate(a):
    """Every shift segment R times from its start (start noise), encoder teacher vs student: success (target gear,
    clutch up, hand on the wheel at the segment end, no failure / stall), by start-target gear pair."""
    dev = "cuda:0"
    hk = torch.load(a.eval, map_location=dev, weights_only=False)
    ckpt = hk["args"]["ckpt"]
    # the number of segments is known only after setup: one small setup to count them
    ta, env, lay, lib, task, pi, ctl, ref, car, veh = setup(ckpt, 1, dev)
    seg = segments(lib, ref, task, ctl).repeat_interleave(a.R, 0)
    N = len(seg)
    del env
    ta, env, lay, lib, task, pi, ctl, ref, car, veh = setup(ckpt, N, dev)
    hl = FiLMPolicy(ta["hist"] * task.obs_dim + CAR_DIM).to(dev)
    hl.load_state_dict(hk["hl"])
    hl.eval()
    cref = ctl(lib.q)[:, 3]
    ids = torch.arange(N, device=dev)
    g = seg[:, 2]
    for mode in ("teacher", "student"):
        torch.manual_seed(0)
        idx = seg[:, 0].clone()
        env.reset(ids, lib, idx, rsi=True, noise=0.05)
        car.set(ids, {f: ref[f][idx] for f in Car.FIELDS})
        car.eng[:] = 0.0
        s = env.state()
        hist = task.obs(s)[:, None].repeat(1, ta["hist"], 1)
        bad = torch.zeros(N, dtype=torch.bool, device=dev)
        stall = torch.zeros(N, dtype=torch.bool, device=dev)
        teach = torch.full((N,), mode == "teacher", device=dev)
        ok = torch.zeros(N, dtype=torch.bool, device=dev)
        why = {f: torch.zeros(N, dtype=torch.bool, device=dev) for f in ("gear", "clutch", "hand")}
        with torch.no_grad():
            for _ in range(int((seg[:, 1] - seg[:, 0]).max())):
                run = idx < seg[:, 1]
                z = pi.latent(task.goal(s, idx)) if mode == "teacher" else hl(hl_input(pi, hist, car), shift_command(lib, ref, veh, idx, car.v, g))
                s = env.step(pi.decode(z, hist))
                q = lay.split(s)[0]
                ev = car.step(ctl(q))
                idx = torch.where(run, idx + 1, idx)
                hist = torch.cat([hist[:, 1:], task.obs(s)[:, None]], 1)
                f, _ = fail_of(task, task.tracking(s, idx), teach, a.fail_scale)
                bad |= (f | ~torch.isfinite(s).all(-1)) & run
                stall |= ev["stall"] & run
                fin = run & (idx >= seg[:, 1])
                if fin.any():
                    o, w = success(task, ctl, car.gear, q, g, cref[seg[:, 1]])
                    ok = torch.where(fin, o, ok)
                    for n_ in why:
                        why[n_] = torch.where(fin, w[n_], why[n_])
        ok &= ~bad & ~stall
        print(f"{mode:8s} ok {int(ok.sum())}/{N}  Abbruch {int(bad.sum())}  abgewürgt {int(stall.sum())}  "
              + "  ".join(f"{n_} {int(v.sum())}" for n_, v in why.items()), flush=True)
        pair = [f"{gear_name(x)}-{gear_name(y)}" for x, y in seg[:, [3, 2]].tolist()]
        for p_ in sorted(set(pair), key=pair.count, reverse=True):
            m_ = torch.tensor([x == p_ for x in pair], device=dev)
            print(f"   {p_:5s} ok {int((ok & m_).sum()):4d}/{int(m_.sum()):4d}  Gang {int((why['gear'] & m_).sum()):4d}  "
                  f"Kupplung oben {int((why['clutch'] & m_).sum()):4d}  Hand am Lenkrad {int((why['hand'] & m_).sum()):4d}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="logs/supermimic/driver_fb_v14_launch/ckpt_96000.pt")
    p.add_argument("--run", default="hl_shift_v1")
    p.add_argument("--init", default="", help="HL checkpoint whose controller weights to start from")
    p.add_argument("--envs", type=int, default=512)
    p.add_argument("--iters", type=int, default=20_000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--buffer", type=int, default=65_536)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--updates", type=int, default=2)
    p.add_argument("--beta_iters", type=int, default=5000)
    p.add_argument("--beta_min", type=float, default=0.0)
    p.add_argument("--fail_scale", type=float, default=1.5)
    p.add_argument("--rsi_noise", type=float, default=0.05)
    p.add_argument("--rev_p", type=float, default=0.0, help="share of neutral starts with the engine revved up")
    p.add_argument("--rev_max", type=float, default=3000.0, help="revved start: rpm uniform 800..rev_max, gas 0..0.5")
    p.add_argument("--drive", default="", help="drive policy for the pre-roll (e.g. logs/supermimic/hl_rl_v7c_v14/ckpt_1100.pt)")
    p.add_argument("--pre_max", type=float, default=2.0, help="s: pre-roll uniform 0..pre_max (with --drive)")
    p.add_argument("--grace", type=float, default=0.5, help="s after the pre-roll without the tracking failure")
    p.add_argument("--vofs_max", type=float, default=0.0, help="m/s: speed target offset (away from 0) per episode")
    p.add_argument("--retries", type=int, default=0, help="segment end without the target gear: rerun the reference "
                   "from the segment start this many times (no reset)")
    p.add_argument("--hard_floor", type=float, default=0.1, help="segment draw weight = student fail rate + floor")
    p.add_argument("--hard_ema", type=float, default=0.05)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--save_every", type=int, default=2000)
    p.add_argument("--eval", default="")
    p.add_argument("--R", type=int, default=4)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    evaluate(a) if a.eval else train(a)


if __name__ == "__main__":
    main()
