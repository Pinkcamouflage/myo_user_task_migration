"""Phase 2 of the high-level controller (hl.py): PPO on driving commands, from the imitation checkpoint.

Fixed targets (Targets, since 2026-11-29; before: a random WASD process): speed and curvature in the car's frame,
held a few seconds, then a jump; the jumps grow with a curriculum on the share of targets reached. Reward: progress
towards the target speed (the faster the better) plus target speed and curvature (of the steering angle) tracked,
fuel (wasted fuel: gas while nothing drives the wheels), penalties for car events (stall ends the episode) and joint
limits; both hands off the wheel for HANDS_OFF_S ends it too. The actor stays close to the frozen imitation
controller (anchor loss on the pre-tanh mean, decays). The WASD process (integrate) stays for the demo.

    .venv/Scripts/python.exe -m myo_core.supermimic.hl_rl --init logs/supermimic/hl_v3/last.pt --run hl_rl_v1
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

import torch

from .car_torch import GEARS, Car
from .hl import (CAR_DIM, NEUTRAL, FiLMPolicy, command, curvature, gear_schedule, hl_input, ref_gear_target, setup,
                 studio_car)
from .hl_shift import CLUTCH_UP, ON_WHEEL, segments, teacher_command

# command process (per second); also used by the demo
V_UP, V_DOWN, V_MAX, REV_V, V_LEAD = 1.5, 3.0, 25.0, -2.5, 5.0
# K_MAX 0.06 1/m (r 17 m): ~110 deg of wheel, the clips' range without regrips; 0.15 (280 deg) was not learnt (hl_rl_v1)
K_RATE, K_MAX, K_TAU = 0.04, 0.06, 0.5
KEYSETS = ("", "W", "S", "A", "D", "WA", "WD", "SA", "SD", "S_")  # "_" = space
KEY_P = (0.30, 0.18, 0.12, 0.08, 0.08, 0.06, 0.06, 0.03, 0.03, 0.06)
HANDS_OFF_S, HAND_R = 1.5, 0.30
# lug: dense warning before a stall (rpm < LUG_RPM in gear with the clutch biting); the clutch stayed at 0.35-0.45
# (bite point 0.5, open 0.65) in nearly every stall at rest / pulling away, the one-off stall penalty taught nothing
# (hl_rl_v2 it0-200)
LUG_RPM, LUG_SPAN = 700.0, 300.0
LAUNCH_S = 8.0  # forward launch counted / rewarded within this many s of the first forward target
WARM_S = 0.4  # after a reset the car gets the reference controls this long (the foot takes over the pedal)
W = dict(v=1.0, k=0.5, gear=0.3, lug=-2.0, stall=-10.0, gear_no_clutch=-2.0, overrev=-1.0, wrong_direction=-2.0, joint_limit=-0.1)
SIG_V, SIG_K = 2.0, 0.03
# Pull-away shaping (--shape): potential-based, r = Phi(s') - Phi(s) (Ng et al. 1999; no gamma: gamma Phi - Phi paid
# (1 - gamma) abs(Phi) / dt, ~1.5 / s for standing still at Phi = -3), so parking a hand at the
# knob earns nothing, only progress does. Active while the car stands (|v| < 1 m/s) and the target asks to move
# (|v_tgt| > 0.5); Phi = 0 otherwise and Phi <= 0 when active, so pulling away (leaving the active set) is never a loss.
# Wrong gear: -gear - reach * |right palm - knob| - clutch * (1 - pressed) - lever * |lever - target gate|
# Right gear: -back * |right palm - wheel| - release * clutch pedal (the lug penalty guards a too fast release).
# hl_rl_v5/v6: from neutral the lever never moved, the clutch was never pressed (Studio replays 2026-11-26).
SHAPE = dict(gear=1.0, reach=3.0, clutch=0.5, lever=0.5, back=1.0, release=0.5)
KNOB = (0.234 - 0.2459, 0.0, 0.6122 - 0.4735)  # shifter knob in the lever body frame (fullbody.SHIFTER_KNOB)
WHEEL_RIM = 0.19  # m, palm on the rim = this far from the wheel centre


def keys_tensor(keys, dev):
    """list of key strings -> (n, 5) bool W, S, A, D, space"""
    return torch.tensor([[c in k for c in "WSAD_"] for k in keys], dtype=torch.bool, device=dev)


def integrate(v_tgt, k_tgt, keys, v, dt):
    """one step of the command process; keys (n, 5) bool W S A D space."""
    w, s, a, d, sp = keys.unbind(-1)
    rev = s & sp
    up = torch.where(v_tgt < 0, v_tgt + V_DOWN * dt, (v_tgt + V_UP * dt).clamp(max=V_MAX))
    down = torch.where(v_tgt > 0, (v_tgt - V_DOWN * dt).clamp(min=0), v_tgt)
    back = torch.where(v_tgt > REV_V, v_tgt - V_UP * dt, v_tgt).clamp(min=REV_V)
    back = torch.where(v_tgt > 0, (v_tgt - V_DOWN * dt), back)  # brake first, then reverse
    v_tgt = torch.where(rev, back, torch.where(w, up, torch.where(s, down, v_tgt)))
    v_tgt = torch.minimum(torch.maximum(v_tgt, v - V_LEAD), v + V_LEAD)  # stays within reach of the car
    turn = a.float() - d.float()
    k_tgt = torch.where(turn != 0, (k_tgt + turn * K_RATE * dt).clamp(-K_MAX, K_MAX), k_tgt * (1 - dt / K_TAU))
    return v_tgt, k_tgt


# fixed-target process: targets in the car's frame (speed, curvature), held HOLD_S, then a jump of up to dv / dk
# around the last target; dv / dk grow with the level (0..1) of the curriculum
V_TOP, A_LAT = 250 / 3.6, 6.0  # curvature target <= A_LAT / v^2 (no r 17 m at 250 km/h)
DV_RANGE, DK_RANGE = (10 / 3.6, 100 / 3.6), (0.01, 0.06)  # jump size at level 0 / 1
P_STOP, P_REV, P_STRAIGHT = 0.15, 0.25, 0.4  # P_REV 0.15 -> 0.25 (v12: v11 lost R again)
REV_RANGE = (5 / 3.6, 10 / 3.6)  # reverse targets (m/s)
# extra hold time so a jump is reachable (needed once missing a target ends the episode, --miss_term): |dv| / ACC_S
# plus FLIP_S when the direction changes (brake to a stop, clutch, R / 1st, pull away)
# DEC_S for slowing down: braking does ~6 m/s^2; with 2 m/s^2 rolling out in gear reached most targets in time, so
# the brake was never needed (v14b)
ACC_S, DEC_S, FLIP_S = 2.0, 4.0, 4.0
LAUNCH_RANGE = (10 / 3.6, 40 / 3.6, 120 / 3.6)  # forward target from a stop / after reverse: lo, hi at level 0 / 1


class Targets:
    def __init__(self, n, dev, hold=(4.0, 10.0), level=0.0):
        z = lambda: torch.zeros(n, device=dev)  # noqa: E731
        self.v, self.k, self.t = z(), z(), z()
        self.ok = torch.zeros(n, dtype=torch.bool, device=dev)
        self.hold, self.level, self.dev = hold, level, dev
        self.n_new = self.n_ok = 0
        self.ema = None  # reached share, smoothed over the log windows

    def uni(self, n, lo, hi):
        return torch.empty(n, device=self.dev).uniform_(lo, hi)

    def set(self, r, v, k):
        cap = torch.clamp(A_LAT / v.square().clamp(min=1e-3), max=K_MAX)
        self.v[r], self.k[r] = v, torch.maximum(torch.minimum(k, cap), -cap)
        self.t[r] = self.uni(r.numel(), *self.hold)
        self.ok[r] = False

    def wait(self, r, lo=0.5, hi=2.0):
        """at rest: target 0 for lo..hi s (idling without gas), then the first jump. An immediate jump to >= 10 km/h
        stalled every launch at once (smoke test 2026-11-29)."""
        z = torch.zeros(r.numel(), device=self.dev)
        self.set(r, z, z)
        self.t[r] = self.uni(r.numel(), lo, hi)

    def jump(self):
        L = self.level
        return DV_RANGE[0] + L * (DV_RANGE[1] - DV_RANGE[0]), DK_RANGE[0] + L * (DK_RANGE[1] - DK_RANGE[0])

    def draw(self, r, v_car):
        n, (dv, dk) = r.numel(), self.jump()
        u = torch.rand(n, device=self.dev)
        base = self.v[r]
        v = (base + self.uni(n, -dv, dv)).clamp(0, V_TOP)
        # from a stop / after reverse: forward over the full launch range whatever the level - the first move is
        # always 1st gear + pull away; v9 (launch targets <= 33 km/h) revved in N to the limiter at a 60 km/h target
        lo, h0, h1 = LAUNCH_RANGE
        v = torch.where(base <= 0, self.uni(n, lo, h0 + self.level * (h1 - h0)), v)
        fwd = base >= 0  # after a reverse target always forward again (v9 rolled back in R, never braked)
        v = torch.where((u < P_STOP) & fwd, torch.zeros_like(v), v)
        rev = (u >= P_STOP) & (u < P_STOP + P_REV) & fwd  # also while moving: brake, then R
        v = torch.where(rev, -self.uni(n, *REV_RANGE), v)
        k = torch.where(torch.rand(n, device=self.dev) < P_STRAIGHT, torch.zeros_like(v), self.k[r] + self.uni(n, -dk, dk))
        self.set(r, v, k)
        vc = v_car[r]
        self.t[r] += (v - vc).abs() / torch.where(v.abs() < vc.abs(), DEC_S, ACC_S) + FLIP_S * ((v * vc < 0) | ((v < 0) & (vc.abs() < 1.0))
                                                         | ((vc < -0.5) & (v > 0))).float()

    def step(self, v_car, dt):
        """time passes; reached = speed within max(1 m/s, 5 %) once during the hold. Jumps where the hold is over."""
        self.ok |= (v_car - self.v).abs() < (0.05 * self.v.abs()).clamp(min=1.0)
        self.t -= dt
        r = (self.t <= 0).nonzero().squeeze(-1)
        if r.numel():
            self.n_new += r.numel()
            self.n_ok += int(self.ok[r].sum())
            self.draw(r, v_car)

    def curriculum(self, up=0.7, down=0.5, step=0.05, min_n=200, smooth=0.2):
        """reached share of this window into an EMA; level + step above `up`, - step below `down` (v10 only went up:
        every noisy window above 0.7 raised it, 0.15 -> 0.35 at ~0.5 reached). Returns the window's share."""
        if self.n_new < min_n:
            return None
        rate = self.n_ok / self.n_new
        self.n_new = self.n_ok = 0
        self.ema = rate if self.ema is None else (1 - smooth) * self.ema + smooth * rate
        if self.ema > up:
            self.level, self.ema = min(1.0, self.level + step), (up + down) / 2  # restart mid-way: a few windows per step
        elif self.ema < down and up <= 1:
            self.level, self.ema = max(0.0, self.level - step), (up + down) / 2
        return rate


def main():
    global P_STOP, P_REV  # ponytail: module globals read by Targets.draw; pass them in if a second caller appears
    p = argparse.ArgumentParser()
    p.add_argument("--init", default="logs/supermimic/hl_v3/last.pt")
    p.add_argument("--ckpt", default="", help="tracker checkpoint (default: the one --init was trained with)")
    p.add_argument("--run", default="hl_rl_v1")
    p.add_argument("--envs", type=int, default=512)
    p.add_argument("--iters", type=int, default=2000)
    p.add_argument("--steps", type=int, default=32, help="rollout length per iteration")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--log_std", type=float, default=-1.5)
    p.add_argument("--anchor", type=float, default=0.2, help="weight of |mean - imitation mean|^2, decays to anchor_min")
    p.add_argument("--anchor_min", type=float, default=0.02)
    p.add_argument("--anchor_iters", type=int, default=500)
    p.add_argument("--ep_len", type=float, default=20.0)
    p.add_argument("--miss_term", action="store_true", help="end the episode when a target's hold runs out unreached")
    p.add_argument("--w_miss", type=float, default=5.0, help="one-off penalty at a missed target (with --miss_term)")
    p.add_argument("--hold", default="4,10", help="s, min,max a target is held before it jumps")
    p.add_argument("--level", type=float, default=-1.0, help="curriculum start level 0..1 (-1: the --init checkpoint's, else 0)")
    p.add_argument("--curr_up", type=float, default=0.7, help="level + 0.05 when this share of the targets is reached")
    p.add_argument("--launch", type=float, default=0.0, help="share of episodes that start at rest (a reference frame "
                   "with the car stopped, engine idling) waiting with target 0, then the target process")
    p.add_argument("--mid", type=float, default=0.0, help="share of episodes that start driving in 2nd .. 5th (clip "
                   "frames in gear, clutch in) with a first target that needs a gear change up or down: the target "
                   "process at a low level rarely leaves 1st / 2nd (v11 never found 3rd)")
    p.add_argument("--launch_n", type=float, default=0.0, help="share of the launches that start from a frame in N "
                   "(policies up to v12 never pulled away from N: skill check 2026-12-04)")
    p.add_argument("--w_launched", type=float, default=5.0, help="once per launch: 1st in and forward above 5 km/h "
                   "within LAUNCH_S of the first forward target")
    # v20: v19 shifted up to 6th on its own but rolled back in R only 24 % (30 % stalls) and held a forward gear at a
    # reverse target while driving (stopped 30 %, skill eval 2026-12-08)
    p.add_argument("--rev_launch", action="store_true", help="the launch watch / bonus also for reverse targets (R in, "
                   "< -3 km/h) and again after every stop with a stop / reverse target, not only at the episode start")
    p.add_argument("--p_stop", type=float, default=P_STOP, help="share of the target jumps to a stop")
    p.add_argument("--p_rev", type=float, default=P_REV, help="share of the target jumps to reverse (also while moving)")
    p.add_argument("--w_prog", type=float, default=0.2, help="per m/s^2 the car closes in on the target speed")
    p.add_argument("--w_fuel", type=float, default=0.02, help="per unit fuel (gas x rpm / 3000)")
    # v19: at gear=0.3 / s a gear change was not worth its cost (speed dip, stall risk); the policy only shifted while
    # imitating the teacher (v18b: 64 % of the steps in the shift window, 2026-12-08)
    p.add_argument("--w_gear", type=float, default=W["gear"], help="per s in the target gear (N / R included)")
    p.add_argument("--w_shifted", type=float, default=2.0, help="once per gear change: target gear in and the clutch engaged again")
    p.add_argument("--w_waste", type=float, default=1.0, help="per unit fuel while nothing drives the wheels (N or "
                   "the clutch open): revving at rest / while rolling")
    p.add_argument("--w_idle", type=float, default=0.0, help="per s while the car stands (|v| < 0.5 m/s) although the "
                   "target is above 1 m/s for longer than --idle_s (standing was safer than a launch that may stall)")
    p.add_argument("--idle_s", type=float, default=2.0)
    p.add_argument("--shape", type=float, default=0.0, help="scale of the pull-away shaping (SHAPE), 0 = off")
    p.add_argument("--shape_release", type=float, default=1.0, help="0 switches off its clutch-release stage")
    p.add_argument("--shape_moving", action="store_true", help="shaping also while driving: every gear change (up, "
                   "down, to N when braking to a stop) gets the knob / clutch / lever potential, not only pulling away")
    # v16: v15b never upshifted (0 of 384 runs to 100 km/h, stall_diag 2026-12-05): the hand never reached the knob,
    # so nothing paid. The shift teacher (hl_shift.py) only adds a loss on the policy's own states; it never drives.
    p.add_argument("--teacher", default="", help="shift teacher: imitation loss |z - z_teacher|^2 while a gear change "
                   "is due (car gear != target) and until the hand is back / clutch up (--shift_s)")
    p.add_argument("--w_imit", type=float, default=0.5, help="imitation weight, decays linearly to --w_imit_min")
    p.add_argument("--w_imit_min", type=float, default=0.1)
    p.add_argument("--imit_iters", type=int, default=1000)
    p.add_argument("--imit_gear", type=int, default=3, help="highest gear index the teacher is trusted with (3 = 4th; "
                   "it never managed 5th, 6th, R); car and target gear both 1st..this, car rolling")
    p.add_argument("--shift_s", type=float, default=2.0)
    p.add_argument("--shift_start", type=float, default=0.0, help="share of episodes starting inside a clip's shift "
                   "segment between forward gears <= --imit_gear (first half: hand on its way / clutch down), pairs "
                   "drawn uniformly (the clips have 43 x 1-2, one 2-3)")
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--save_every", type=int, default=100)
    a = p.parse_args()
    P_STOP, P_REV = a.p_stop, a.p_rev
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda:0"
    out = os.path.join("logs", "supermimic", a.run)
    os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out, "args.json"), "w"), indent=1)
    logf = open(os.path.join(out, "log.jsonl"), "a")
    hk = torch.load(a.init, map_location=dev, weights_only=False)
    ha = hk["args"]
    if a.ckpt:  # another (retrained) tracker under the same controller: saved as this run's tracker
        ha = {**ha, "ckpt": a.ckpt}
    N = a.envs
    ta, env, lay, lib, task, pi, ctl, ref, car, veh = setup(ha["ckpt"], N, dev)
    H = ta["hist"]
    D = H * task.obs_dim + CAR_DIM
    actor = FiLMPolicy(D).to(dev)
    actor.load_state_dict(hk["hl"])
    anchor = copy.deepcopy(actor).eval().requires_grad_(False)
    critic = FiLMPolicy(D, z_dim=1, hidden=(512, 256)).to(dev)
    log_std = torch.nn.Parameter(torch.full((actor.out.out_features,), a.log_std, device=dev))
    if "critic" in hk:  # continuing a PPO run (the anchor is then that run's actor)
        critic.load_state_dict(hk["critic"])
        log_std.data.copy_(hk["log_std"])
    opt = torch.optim.Adam([*actor.parameters(), log_std, *critic.parameters()], lr=a.lr)
    dt = env.dt
    starts = (torch.arange(lib.total, device=dev) <= lib.last(torch.arange(lib.total, device=dev)) - 100).nonzero().squeeze(-1)
    wheel = task.kin.names.index("steering_wheel")
    lever_i = task.kin.names.index("shifter")
    palm_r = task.kin.names.index("thirdmc_r")
    knob = torch.tensor(KNOB, device=dev)
    gates = studio_car()[0]["controls"]["gear"]["gears"]  # name: [gate (side), fore]
    gate = torch.tensor([gates[g] for g in (*GEARS, "N")], dtype=torch.float32, device=dev)  # by gear index, N last
    sw = {k: v * a.shape for k, v in SHAPE.items()}
    sw["release"] *= a.shape_release

    def potential(P, R, c, g_tgt, v_tgt):
        """pull-away shaping potential and its parts (palm-knob distance, clutch, lever-gate distance) for the log."""
        act = (car.v.abs() < 1.0) & (v_tgt.abs() > 0.5)
        if a.shape_moving:  # v14b: at 2300 rpm nothing paid the hand's way to the knob, it stayed in 2nd
            act |= car.v.abs() >= 1.0
        right = car.gear == g_tgt
        kn = P[:, lever_i] + (R[:, lever_i] @ knob[:, None])[..., 0]
        d_knob = (P[:, palm_r] - kn).norm(dim=-1).clamp(max=0.5)
        d_wheel = ((P[:, palm_r] - P[:, wheel]).norm(dim=-1) - WHEEL_RIM).clamp(0, 0.5)
        pressed = ((c[:, 3] - 0.5) / 0.15).clamp(0, 1)
        tg = gate[g_tgt.clamp(0, len(GEARS))]
        d_lever = ((c[:, 5] - tg[:, 0]).abs() + (c[:, 4] - tg[:, 1]).abs()).clamp(max=3.0)
        wrong = -sw["gear"] - sw["reach"] * d_knob - sw["clutch"] * (1 - pressed) - sw["lever"] * d_lever
        ok = -sw["back"] * d_wheel - sw["release"] * c[:, 3]
        phi = torch.where(act, torch.where(right, ok, wrong), torch.zeros_like(d_knob))
        return phi, act & ~right, d_knob, pressed, d_lever
    # at rest and idling is consistent: clutch open (>= 0.65) or neutral. Frames with the clutch closed in gear (the
    # car just rolling to a stop / turning in the reverse clips) stalled right after the warm start (hl_launch_v1)
    still = starts[ref["v"][starts].abs() < 0.3]
    g_ref = ref["gear"][still]
    still = still[(ctl(lib.q[still])[:, 3] >= 0.65) | (g_ref < 0) | (g_ref >= NEUTRAL)]
    print(f"{len(still)} start frames at rest", flush=True)
    moving = starts[(ref["gear"][starts] >= 1) & (ref["gear"][starts] <= 4) & (ref["v"][starts] > 8 / 3.6)]
    moving = moving[ctl(lib.q[moving])[:, 3] < 0.2]
    print(f"{len(moving)} start frames driving in 2nd .. 5th", flush=True)
    mid = torch.zeros(N, dtype=torch.bool, device=dev)
    g_still = ref["gear"][still]
    still_n = still[(g_still < 0) | (g_still >= NEUTRAL)]
    print(f"{len(still_n)} of them in N", flush=True)
    teacher = None
    if a.teacher:
        teacher = FiLMPolicy(D).to(dev)
        teacher.load_state_dict(torch.load(a.teacher, map_location=dev, weights_only=False)["hl"])
        teacher.eval().requires_grad_(False)
    seg = segments(lib, ref, task, ctl)
    seg = seg[(seg[:, 2] <= a.imit_gear) & (seg[:, 3] <= a.imit_gear) & (seg[:, 2] != seg[:, 3])]
    pair = seg[:, 3] * 16 + seg[:, 2]
    seg_w = 1.0 / (pair[:, None] == pair[None]).sum(-1).float()  # every gear pair equally often
    print(f"{len(seg)} shift segments for starts, pairs {sorted(set(pair.tolist()))}", flush=True)
    lastf = torch.full((N,), -1, dtype=torch.long, device=dev)  # last forward gear (upshift / downshift counts)
    sh = torch.zeros(N, dtype=torch.bool, device=dev)  # imitation active (shift due or finishing)
    in_t = torch.zeros(N, device=dev)  # s since the target gear went in
    lw = torch.zeros(N, dtype=torch.bool, device=dev)  # launch watch: waiting for the first forward target ...
    lt = torch.full((N,), -1.0, device=dev)  # ... s since it came (-1: not yet)
    w_idle = car.V["idle_rpm"] * 3.141592653589793 / 30
    lau = torch.zeros(N, dtype=torch.bool, device=dev)
    idx = torch.zeros(N, dtype=torch.long, device=dev)
    ep_t = torch.zeros(N, dtype=torch.long, device=dev)
    off_t = torch.zeros(N, device=dev)
    idle_t = torch.zeros(N, device=dev)
    phi_prev = torch.zeros(N, device=dev)
    fresh = torch.ones(N, dtype=torch.bool, device=dev)  # no shaping on the first step (no previous potential)
    wrong0 = torch.zeros(N, dtype=torch.bool, device=dev)  # launch that starts in another gear than the target
    got = torch.zeros(N, dtype=torch.bool, device=dev)  # ... and had the target gear within 3 s
    TG = Targets(N, dev, tuple(float(x) for x in a.hold.split(",")),
                 a.level if a.level >= 0 else hk.get("level", 0.0))
    v_prev = torch.zeros(N, device=dev)  # |speed - target| after the last step, for the progress reward
    pend = torch.zeros(N, dtype=torch.bool, device=dev)  # gear change done, clutch not engaged yet (bonus pending)
    g_tgt = torch.zeros(N, dtype=torch.long, device=dev)
    hist = torch.zeros(N, H, task.obs_dim, device=dev)

    def reset(r):
        if r.numel() == 0:
            return
        idx[r] = starts[torch.randint(len(starts), (r.numel(),), device=dev)]
        lau[r] = torch.rand(r.numel(), device=dev) < a.launch
        la = r[lau[r]]
        idx[la] = still[torch.randint(len(still), (la.numel(),), device=dev)]
        hn = la[torch.rand(la.numel(), device=dev) < a.launch_n]
        idx[hn] = still_n[torch.randint(len(still_n), (hn.numel(),), device=dev)]
        mid[r] = ~lau[r] & (torch.rand(r.numel(), device=dev) < a.mid / max(1e-6, 1 - a.launch))
        mi = r[mid[r]]
        idx[mi] = moving[torch.randint(len(moving), (mi.numel(),), device=dev)]
        rest = max(1e-6, 1 - a.launch - a.mid)
        ss = r[~lau[r] & ~mid[r] & (torch.rand(r.numel(), device=dev) < a.shift_start / rest)] if len(seg) else r[:0]
        if ss.numel():
            sk = seg[torch.multinomial(seg_w, ss.numel(), replacement=True)]
            idx[ss] = sk[:, 0] + (torch.rand(ss.numel(), device=dev) * 0.5 * (sk[:, 1] - sk[:, 0])).long()
        env.reset(r, lib, idx, rsi=True, noise=0.05)
        car.set(r, {k: ref[k][idx[r]] for k in Car.FIELDS})
        car.eng[r] = 0.0
        hist[r] = task.obs(env.state()[r])[:, None]
        TG.set(r, ref["v"][idx[r]], curvature(ref["steer"][idx[r]], veh))
        g_tgt[r] = ref_gear_target(lib, ref, idx[r])
        ep_t[r] = 0
        off_t[r] = 0
        idle_t[r] = 0
        fresh[r] = True
        got[r] = False
        # launches: engine idling, a forward target of up to the current jump (or a reverse one) straight ahead
        car.running[la] = True
        car.we[la] = car.we[la].clamp(min=w_idle)
        TG.wait(la)
        g_tgt[la] = NEUTRAL
        # driving starts: +20..60 km/h (upshift) or x0.3..0.6 (downshift), held a full hold
        if mi.numel():
            v0, up = ref["v"][idx[mi]], torch.rand(mi.numel(), device=dev) < 0.5
            v1 = torch.where(up, v0 + TG.uni(mi.numel(), 20 / 3.6, 60 / 3.6), v0 * TG.uni(mi.numel(), 0.3, 0.6))
            TG.set(mi, v1.clamp(max=V_TOP), TG.k[mi])
        # shift starts: the segment's target gear; up: the speed at its end + 10..40 km/h, down: that speed
        if ss.numel():
            g_tgt[ss] = sk[:, 2]
            ve = ref["v"][sk[:, 1]].clamp(min=1.0)
            TG.set(ss, torch.where(sk[:, 2] > sk[:, 3], ve + TG.uni(ss.numel(), 10 / 3.6, 40 / 3.6), ve), TG.k[ss])
        sh[r], in_t[r], lastf[r] = False, 0.0, -1
        v_prev[r] = (car.v[r] - TG.v[r]).abs()
        pend[r] = False
        wrong0[r] = False
        wrong0[la] = car.gear[la] != 0  # launch stats: not in 1st at the start ... 1st within 5 s
        lw[r], lt[r] = False, -1.0
        lw[la] = True

    reset(torch.arange(N, device=dev))
    s = env.state()
    T = a.steps
    buf = {k: [] for k in ("x", "c", "u", "logp", "v", "r", "done", "zt", "im")}
    st = dict(ep=0, stall=0, miss=0, hands=0, l_ep=0, l_stall=0, l_go=0, len=0.0, n=0, **{f"r_{k}": 0.0 for k in [*W, "idle", "shape", "prog", "fuel", "shifted", "launched"]}, lf_n=0, lf_ok=0, lr_n=0, lr_ok=0, sh_n=0, sh_knob=0.0, sh_clutch=0.0, sh_lever=0.0, l_wrong=0, l_shift=0, dv=0.0, dk=0.0, up=0, down=0, im_n=0, imit=0.0)
    t0 = time.time()
    std = lambda: log_std.exp()  # noqa: E731
    for it in range(a.iters):
        for k in buf:
            buf[k].clear()
        with torch.no_grad():
            for _ in range(T):
                v_tgt, k_tgt = TG.v, TG.k
                x = hl_input(pi, hist, car)
                c = command(v_tgt, k_tgt, car.v, g_tgt)
                mu = actor.pre(x, c)
                u = mu + std() * torch.randn_like(mu)
                logp = (-0.5 * ((u - mu) / std()) ** 2 - log_std).sum(-1)
                val = critic.pre(x, c).squeeze(-1)
                if teacher is not None:
                    buf["zt"].append(teacher(x, teacher_command(v_tgt, k_tgt, car, g_tgt)))
                    buf["im"].append(sh.clone())
                s = env.step(pi.decode(torch.tanh(u), hist))
                q = lay.split(s)[0]
                cq = torch.where((ep_t < WARM_S / dt)[:, None], ctl(lib.q[idx]), ctl(q))
                g_prev = car.gear.clone()
                ev = car.step(cq)
                hist = torch.cat([hist[:, 1:], task.obs(s)[:, None]], 1)
                idx = torch.minimum(idx + 1, lib.last(idx))
                ep_t += 1
                in_gear = (car.gear >= 0) & (car.gear < len(car.ratio) - 1)
                lug = ((LUG_RPM - car.rpm) / LUG_SPAN).clamp(0, 1) * (in_gear & car.running & (car.eng > 0.05)).float()
                # reward
                k_act = curvature(ctl(q)[:, 0], veh)
                dv, dk = car.v - v_tgt, k_act - k_tgt
                lim = (q - task.lim[:, 1]).clamp(min=0).sum(-1) + (task.lim[:, 0] - q).clamp(min=0).sum(-1)
                stand = (car.v.abs() < 0.5) & (v_tgt.abs() > 1.0)
                idle_t = torch.where(stand, idle_t + dt, torch.zeros_like(idle_t))
                terms = dict(v=W["v"] * torch.exp(-(dv / SIG_V) ** 2), gear=a.w_gear * (car.gear == g_tgt).float(), k=W["k"] * torch.exp(-(dk / SIG_K) ** 2), lug=W["lug"] * lug,
                             stall=W["stall"] * ev["stall"].float() / dt, gear_no_clutch=W["gear_no_clutch"] * ev["gear_no_clutch"].float() / dt,
                             overrev=W["overrev"] * ev["overrev"].float() / dt,
                             wrong_direction=W["wrong_direction"] * ev["wrong_direction"].float() / dt,
                             joint_limit=W["joint_limit"] * lim, idle=-a.w_idle * (idle_t > a.idle_s).float())
                P, Rm = task.kin(q)
                cc = ctl(q)
                phi, need, d_knob, pressed, d_lever = potential(P, Rm, cc, g_tgt, v_tgt)
                terms["shape"] = torch.where(fresh, torch.zeros_like(phi), phi - phi_prev) / dt
                phi_prev, fresh = phi, torch.zeros_like(fresh)
                # progress towards the target speed (m/s^2 closed in; overshooting costs), fuel and wasted fuel
                terms["prog"] = a.w_prog * (v_prev - dv.abs()) / dt
                fuel = cc[:, 1].clamp(0, 1) * car.rpm / 3000
                drives = in_gear & (car.eng > 0.05)
                terms["fuel"] = -a.w_fuel * fuel - a.w_waste * fuel * (~drives).float()
                # gear change bonus: the target gear went in (a change) -> pending; paid once the clutch is in again
                # (engagement > 0.9), dropped if the gear goes out before
                warm = ep_t < WARM_S / dt  # the clip's controls drive the car: a gear it puts in is not earned
                pend |= (car.gear != g_prev) & (car.gear == g_tgt) & (g_prev >= 0) & ~warm
                # a change goes 2 -> N -> 3: against the last forward gear (lastf, -1 = none since the reset)
                fw = (car.gear >= 0) & (car.gear <= 5)
                st["up"] += int((fw & (lastf >= 0) & (car.gear > lastf) & ~warm).sum())
                st["down"] += int((fw & (lastf >= 0) & (car.gear < lastf) & ~warm).sum())
                lastf = torch.where(fw, car.gear, lastf)
                pend &= car.gear == g_tgt
                shifted = pend & (car.eng > 0.9)
                pend &= ~shifted
                terms["shifted"] = a.w_shifted * shifted.float() / dt
                got |= (car.gear == 0) & (ep_t * dt <= 5.0)
                # forward launch: 1st in and > 5 km/h within LAUNCH_S of the first forward target; bonus once. A
                # stop / reverse target before drops the watch (not counted)
                if a.rev_launch:  # re-armed at every stop the target asks for (a stop, reverse from forward, or
                    # forward from R: the target jumps -8 -> +10 km/h, so v_tgt <= 0.5 alone never armed it, v20)
                    arm = ~lw & ~warm & (car.v.abs() < 0.5) & ((v_tgt <= 0.5) | (car.gear == 6))
                    lw |= arm
                    lt = torch.where(arm, torch.full_like(lt, -1.0), lt)
                go_on = (v_tgt > 0.5) | ((v_tgt < -0.5) if a.rev_launch else torch.zeros_like(lw))
                lt = torch.where(lw & (lt < 0) & go_on, torch.zeros_like(lt), lt)
                act = lw & (lt >= 0)
                lt = torch.where(act, lt + dt, lt)
                l_rev = act & (v_tgt < 0)
                l_ok = act & torch.where(l_rev, (car.gear == 6) & (car.v < -3 / 3.6), (car.gear == 0) & (car.v > 5 / 3.6))
                l_fail = act & (lt > LAUNCH_S) & ~l_ok
                lw &= ~(l_ok | l_fail | (act & ((v_tgt.abs() if a.rev_launch else v_tgt) <= 0.5)))
                st["lr_n"] += int((l_rev & (l_ok | l_fail)).sum())
                st["lr_ok"] += int((l_rev & l_ok).sum())
                terms["launched"] = a.w_launched * l_ok.float() / dt
                st["lf_n"] += int((l_ok | l_fail).sum())
                st["lf_ok"] += int(l_ok.sum())
                if need.any():
                    st["sh_n"] += int(need.sum())
                    st["sh_knob"] += float(d_knob[need].sum())
                    st["sh_clutch"] += float(pressed[need].sum())
                    st["sh_lever"] += float(d_lever[need].sum())
                r = sum(terms.values()) * dt
                off = ((P[:, task.palm_i] - P[:, wheel:wheel + 1]).norm(dim=-1) > HAND_R).all(-1)
                off_t = torch.where(off, off_t + dt, torch.zeros_like(off_t))
                bad = ~torch.isfinite(s).all(-1)
                # target missed: hold runs out this step without the speed having been reached once
                hit = TG.ok | ((car.v - TG.v).abs() < (0.05 * TG.v.abs()).clamp(min=1.0))
                miss = (TG.t <= dt) & ~hit if a.miss_term else torch.zeros_like(bad)
                r = r - a.w_miss * miss.float()
                term = ev["stall"] | (off_t > HANDS_OFF_S) | bad | miss
                trunc = ep_t >= a.ep_len / dt
                r = torch.where(bad, torch.zeros_like(r), r)
                # bootstrap the time limit with the current value
                r = r + a.gamma * torch.where(trunc & ~term, val, torch.zeros_like(val))
                for kk, vv in (("x", x), ("c", c), ("u", u), ("logp", logp), ("v", val), ("r", r), ("done", term | trunc)):
                    buf[kk].append(vv)
                for kk, vv in terms.items():
                    st[f"r_{kk}"] += float(vv.mean()) * dt
                st["dv"] += float(dv.abs().mean())
                st["dk"] += float(dk.abs().mean())
                st["n"] += 1
                # target process
                TG.step(car.v, dt)
                g_tgt = gear_schedule(g_tgt, car.v, TG.v, car)
                # imitation window (hl_distill): a change between 1st..imit_gear / N is due, then until the hand is
                # back on the wheel with the clutch up, at most shift_s
                cg = torch.where(car.gear < 0, NEUTRAL, car.gear)
                # only while rolling, gear to gear: pulling away from N the policy already beat the teacher (smoke
                # test with N -> 1 in: 45 % of the steps imitated, launches stalled)
                wrong = cg != g_tgt
                back = ((P[:, palm_r] - P[:, wheel]).norm(dim=-1) < ON_WHEEL) & (cc[:, 3] < CLUTCH_UP)
                in_t = torch.where(wrong, torch.zeros_like(in_t), in_t + dt)
                # also at rest (pulling away): with teacher_command the teacher does it (it revved in N when given the
                # driving target). N counts: the lever passes it in every shift (with cg <= imit_gear alone the window closed as soon
                # as the old gear was out, so v16 / v17 only imitated the pull-out, 2026-12-07)
                due = wrong & ((cg <= a.imit_gear) | (cg == NEUTRAL)) & (g_tgt <= a.imit_gear)
                sh = due | (sh & ~wrong & ~back & (in_t <= a.shift_s))
                d = (term | trunc).nonzero().squeeze(-1)
                if d.numel():
                    st["ep"] += d.numel()
                    st["stall"] += int(ev["stall"][d].sum())
                    st["miss"] += int(miss[d].sum())
                    st["hands"] += int((off_t[d] > HANDS_OFF_S).sum())
                    st["len"] += float(ep_t[d].sum()) * dt
                    st["l_ep"] += int(lau[d].sum())
                    st["lf_n"] += int((lw[d] & (lt[d] >= 0)).sum())  # episode ended during a launch: failed
                    st["l_stall"] += int((lau[d] & ev["stall"][d]).sum())
                    st["l_go"] += int((lau[d] & (car.v[d].abs() > 2.0)).sum())  # moving at the episode's end
                    st["l_wrong"] += int((lau[d] & wrong0[d]).sum())
                    st["l_shift"] += int((lau[d] & wrong0[d] & got[d]).sum())
                    reset(d)
                    s = env.state()
                v_prev = (car.v - TG.v).abs()
            v_tgt, k_tgt = TG.v, TG.k
            last_v = critic.pre(hl_input(pi, hist, car), command(v_tgt, k_tgt, car.v, g_tgt)).squeeze(-1)
            # GAE
            adv = torch.zeros(T, N, device=dev)
            g = torch.zeros(N, device=dev)
            nxt = last_v
            for t in range(T - 1, -1, -1):
                nd = (~buf["done"][t]).float()
                delta = buf["r"][t] + a.gamma * nxt * nd - buf["v"][t]
                g = delta + a.gamma * a.lam * nd * g
                adv[t] = g
                nxt = buf["v"][t]
            ret = adv + torch.stack(buf["v"])
        X, C, U = (torch.stack(buf[k]).flatten(0, 1) for k in ("x", "c", "u"))
        LP, A_, Rt = torch.stack(buf["logp"]).flatten(), adv.flatten(), ret.flatten()
        A_ = (A_ - A_.mean()) / (A_.std() + 1e-8)
        w_anchor = max(a.anchor_min, a.anchor * (1 - it / a.anchor_iters))
        w_imit = max(a.w_imit_min, a.w_imit * (1 - it / a.imit_iters))
        if teacher is not None:
            ZT, IM = torch.stack(buf["zt"]).flatten(0, 1), torch.stack(buf["im"]).flatten()
            st["im_n"] += int(IM.sum())
        n = X.shape[0]
        mb = n // a.minibatches
        for _ in range(a.epochs):
            perm = torch.randperm(n, device=dev)
            for j in range(a.minibatches):
                b = perm[j * mb:(j + 1) * mb]
                mu = actor.pre(X[b], C[b])
                lp = (-0.5 * ((U[b] - mu) / std()) ** 2 - log_std).sum(-1)
                ratio = (lp - LP[b]).exp()
                pl = -torch.minimum(ratio * A_[b], ratio.clamp(1 - a.clip, 1 + a.clip) * A_[b]).mean()
                vl = (critic.pre(X[b], C[b]).squeeze(-1) - Rt[b]).square().mean()
                with torch.no_grad():
                    mu0 = anchor.pre(X[b], C[b])
                al = (mu - mu0).square().sum(-1).mean()
                loss = pl + 0.5 * vl + w_anchor * al
                if teacher is not None and IM[b].any():  # on the policy's own states, mean over the shift samples
                    il = (torch.tanh(mu[IM[b]]) - ZT[b][IM[b]]).square().sum(-1).mean()
                    loss = loss + w_imit * il
                    st["imit"] += float(il.detach())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], 1.0)
                opt.step()
        if (it + 1) % a.log_every == 0:
            reach = TG.curriculum(a.curr_up)
            e, n_ = max(st["ep"], 1), max(st["n"], 1)
            rec = dict(it=it + 1, h=round((time.time() - t0) / 3600, 3), ep=st["ep"], ep_len_s=round(st["len"] / e, 2),
                       stall_rate=round(st["stall"] / e, 3), miss_rate=round(st["miss"] / e, 3), launch_stall=round(st["l_stall"] / max(st["l_ep"], 1), 3),
                       launch_go=round(st["l_go"] / max(st["l_ep"], 1), 3),
                       launch_fwd=round(st["lf_ok"] / max(st["lf_n"], 1), 3), launch_fwd_n=st["lf_n"], launch_rev=round(st["lr_ok"] / max(st["lr_n"], 1), 3), launch_rev_n=st["lr_n"],
                       launch_shift=round(st["l_shift"] / max(st["l_wrong"], 1), 3), launch_wrong=st["l_wrong"],
                       sh_knob_m=round(st["sh_knob"] / max(st["sh_n"], 1), 3),
                       sh_clutch=round(st["sh_clutch"] / max(st["sh_n"], 1), 3),
                       sh_lever=round(st["sh_lever"] / max(st["sh_n"], 1), 3), hands_off_rate=round(st["hands"] / e, 3),
                       up_min=round(st["up"] / (n_ * N * dt / 60), 3), down_min=round(st["down"] / (n_ * N * dt / 60), 3),
                       im_share=round(st["im_n"] / (n_ * N), 3),
                       imit=round(st["imit"] / max(1, a.log_every * a.epochs * a.minibatches), 3), w_imit=round(w_imit, 3),
                       dv_kmh=round(3.6 * st["dv"] / n_, 2), dk=round(st["dk"] / n_, 4),
                       **{k: round(st[k] / n_ / dt, 3) for k in st if k.startswith("r_")},
                       pl=round(float(pl), 4), vl=round(float(vl), 4), anchor=round(float(al), 3), w_anchor=round(w_anchor, 3),
                       std=round(float(std().mean()), 3), level=round(TG.level, 2),
                       reached=None if reach is None else round(reach, 3), mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
            print(json.dumps(rec), flush=True)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            st = {k: 0 if isinstance(v, int) else 0.0 for k, v in st.items()}
        if (it + 1) % a.save_every == 0 or it + 1 == a.iters:
            ck = dict(hl=actor.state_dict(), critic=critic.state_dict(), log_std=log_std.detach(), it=it + 1, level=TG.level,
                      args={**vars(a), "ckpt": ha["ckpt"], "fail_scale": ha.get("fail_scale", 1.5)})
            torch.save(ck, os.path.join(out, f"ckpt_{it + 1}.pt"))
            torch.save(ck, os.path.join(out, "last.pt"))


if __name__ == "__main__":
    main()
