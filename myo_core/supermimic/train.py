"""SuperMimic training loop (Algorithm A.1) for the seated Myo driver, with the variational motion encoder:
collect in the simulator -> fit the world model -> improve the policy through imagination.
Follows supermimic_paket/supermimic/train.py; differences: fixed base, muscle actions, no sim context.

    .venv/Scripts/python.exe -m myo_core.supermimic.train --run driver_v1 [--iters 100000 --envs 2048]

Logs: logs/supermimic/<run>/log.jsonl (+ stdout), checkpoints ckpt_<it>.pt / last.pt.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch

from .core import SLOPE, Kin, MotionLib, Task, excitation, load_model, rest_pose, tracked
from .models import Critic, WorldModel, make_policy
from .simenv import SimEnv

EXCLUDE = "fahren_vorbereitung_anschnallen_starten,fahren_ende_abschnallen"  # seat belt: needs a spine (24-28 cm IK error)


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--body", default="mobl", choices=("mobl", "fullbody"),
                   help="mobl: our MoBL driver (retargeted clips); fullbody: the studio skeleton (core.load_model)")
    p.add_argument("--data", default=None, help="default: data/myo_driver_npz (mobl), data/myo_driver_fullbody_npz")
    p.add_argument("--exclude", default=None, help="comma-separated clip names left out (default: seat belt for mobl)")
    p.add_argument("--boost", default="", help="clip:factor,... reset-sampling weight of failing clips")
    p.add_argument("--w", default="", help="term:weight,... reward weights over Task.W, e.g. clutch:2,gas:2")
    p.add_argument("--clutch_boost", type=float, default=1.0,
                   help="reset weight x this for 1 s bins where the reference clutch slips (and the bin before)")
    p.add_argument("--pi_hidden", default="", help='encoder = decoder hidden sizes, e.g. "1024,512,256" ("" = 2048..256)')
    p.add_argument("--envs", type=int, default=1024)  # RTX 4060 laptop (8 GB): see the memory note in Replay
    p.add_argument("--iters", type=int, default=100_000)
    p.add_argument("--buffer", type=int, default=300, help="replay steps per env")
    p.add_argument("--utd", type=float, default=0.4, help="updates per env step")
    p.add_argument("--k", type=int, default=8, help="world-model multi-step loss length")
    p.add_argument("--wm_batch", type=int, default=2048)
    p.add_argument("--wm_steps", type=int, default=10,
                   help="world-model gradient steps per iteration (1: the loss stalled; 10 as all K1 runs)")
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--rollouts", type=int, default=256, help="imagined rollouts per update (~5 MB each)")
    p.add_argument("--hist", type=int, default=10, help="observation history of the decoder")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lr_iters", type=int, default=80_000)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--act_noise", type=float, default=0.1, help="exploration noise on the raw muscle action")
    p.add_argument("--ep_len", type=float, default=10.0, help="simulator episode length [s]")
    p.add_argument("--fail_dist", type=float, default=0.15, help="m, mean tracked-body distance that ends an episode")
    p.add_argument("--soft_fail", type=float, default=0.1, help="temperature of the differentiable termination")
    # robustness / domain randomization (all off by default)
    p.add_argument("--fail_scale", type=float, default=1.0,
                   help="termination thresholds x this (sim and imagination): >1 leaves room to recover")
    p.add_argument("--rsi_noise", type=float, default=0.05, help="rad, uniform start-state noise on the body joints")
    p.add_argument("--push_rate", type=float, default=0.0, help="pushes per env and second (Poisson)")
    p.add_argument("--push_vel", type=float, default=0.5, help="rad/s, uniform kick on the body joint velocities")
    p.add_argument("--strength_dr", type=float, default=0.0,
                   help="muscle strength randomization: excitation x U(1-x, 1+x) per env and muscle, new each episode")
    p.add_argument("--warmup_steps", type=int, default=64)
    p.add_argument("--warmup_wm", type=int, default=300)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--save_every", type=int, default=2000)
    p.add_argument("--resume", default="")
    p.add_argument("--unstick", type=int, default=0, help="reset: a start foot > FOOT_PEN_MAX in the car gets its leg without noise (simenv)")
    p.add_argument("--leg_free", type=int, default=0,
                   help="iterations over which the legs fade out of the body tracking and the foot failure (after "
                        "--pi_freeze), so only the pedal terms steer them; 0 = legs tracked as the rest")
    p.add_argument("--pi_freeze", type=int, default=0,
                   help="on resume: policy not stepped for this many iterations while the (unsaved) replay refills and the "
                        "world model / critic settle (resumed runs lost the clutch skill first: stalls 9 -> 26-30 %%)")
    p.add_argument("--compile", type=int, default=1, help="torch.compile of the imagination step (~5 min once)")
    p.add_argument("--vae", type=int, default=1, help="variational encoder: sampled z + KL to N(0, I)")
    p.add_argument("--kl_coef", type=float, default=0.003)
    p.add_argument("--free_bits", type=float, default=0.5, help="KL per latent dim (nats) that is not penalised")
    p.add_argument("--bf16", type=int, default=0)
    p.add_argument("--max_hours", type=float, default=0.0, help="stop (and save last.pt) after this wall time")
    p.add_argument("--max_steps_run", type=int, default=0, help="stop after this many iterations (smoke tests)")
    a = p.parse_args()
    if a.data is None:
        a.data = "data/myo_driver_fullbody_npz" if a.body == "fullbody" else "data/myo_driver_npz"
    if a.exclude is None:
        a.exclude = "" if a.body == "fullbody" else EXCLUDE  # the studio skeleton has the spine the seat belt needs
    return a


# ------------------------------------------------------------------------------------------- return-based reset sampling
class ResetSampler:
    """Appendix D.1: 1 s bins of the motion timeline with a running estimate G_b of the discounted return from them;
    resets: 50 % uniform over bins, 40 % softmax(-25 G_b / G_max), 10 % in proportion to the bins' past weight."""

    def __init__(self, lib: MotionLib, fps: int, g_max: float, device):
        self.lib, self.g_max = lib, g_max
        nb = torch.div(lib.lens + fps - 1, fps, rounding_mode="floor")
        starts, lens = [], []
        for c in range(len(lib.lens)):
            for b in range(int(nb[c])):
                s = int(lib.start[c]) + b * fps
                starts.append(s)
                lens.append(min(fps, int(lib.end[c]) - s))
        self.b_start = torch.tensor(starts, device=device)
        self.b_len = torch.tensor(lens, device=device)
        self.n = len(starts)
        self.bin_of = torch.repeat_interleave(torch.arange(self.n, device=device), self.b_len)
        self.G = torch.zeros(self.n, device=device)
        self.seen = torch.zeros(self.n, device=device)
        self.past = torch.full((self.n,), 1.0 / self.n, device=device)
        self.boost = torch.ones(self.n, device=device)  # per-clip extra weight (--boost), on top of D.1's mix

    def set_boost(self, factors: dict):
        clip = torch.searchsorted(self.lib.start, self.b_start, right=True) - 1
        for name, f in factors.items():
            self.boost[clip == self.lib.names.index(name)] = f

    def probs(self):
        soft = torch.softmax(-25.0 * self.G / self.g_max, 0)
        self.past.mul_(0.999).add_(0.001 * soft)
        p = (0.5 / self.n + 0.4 * soft + 0.1 * self.past / self.past.sum()) * self.boost
        return p / p.sum()

    def sample(self, n):
        b = torch.multinomial(self.probs(), n, replacement=True)
        off = (torch.rand(n, device=b.device) * self.b_len[b]).long()
        return self.b_start[b] + off, b

    def update(self, bins, ret, rate=0.1):
        cnt = torch.zeros(self.n, device=ret.device).index_add_(0, bins, torch.ones_like(ret))
        tot = torch.zeros(self.n, device=ret.device).index_add_(0, bins, ret)
        m = cnt > 0
        mean = tot[m] / cnt[m]
        first = self.seen[m] == 0
        self.G[m] = torch.where(first, mean, self.G[m] + rate * (mean - self.G[m]))
        self.seen[m] += cnt[m]


# ---------------------------------------------------------------------------------------------------------- replay
class Replay:
    """Per row only the state and the raw action (8 GB GPU: the paper's S / S1 / last-action rows took 4.6 GB at 2048
    envs x 500 steps): the next state is the next row of the same env, the previous excitation that of the previous
    row's action. The world model therefore learns from windows without an episode end; for the welded driver an
    episode end is only the distance threshold, not a fall with its own physics."""

    def __init__(self, T, N, s_dim, nu, device):
        z = lambda *s, dt=torch.float32: torch.zeros(T, N, *s, dtype=dt, device=device)  # noqa: E731
        self.S, self.A = z(s_dim), z(nu)     # state, raw action
        self.IDX = z(dt=torch.long)
        self.EPS = z(dt=torch.long)          # step within the episode
        self.CONT = z(dt=torch.bool)
        self.T, self.N, self.ptr, self.size, self.device = T, N, 0, 0, device

    def add(self, **kw):
        for k, v in kw.items():
            getattr(self, k)[self.ptr] = v
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)

    def _age(self, t):
        return (t - (self.ptr - self.size)) % self.T

    def last_u(self, t, e):
        """Excitation of the previous step (0 at an episode start)."""
        u = excitation(self.A[(t - 1) % self.T, e])
        return torch.where((self.EPS[t, e] > 0)[:, None], u, torch.zeros_like(u))

    def windows(self, B, k):
        """B start rows (t, env) whose k transitions (and their next rows) belong to one episode."""
        out_t, out_e, need = [], [], B
        while need > 0:
            m = need * 4
            t = (self.ptr - self.size + torch.randint(0, self.size, (m,), device=self.device)) % self.T
            e = torch.randint(0, self.N, (m,), device=self.device)
            ok = self._age(t) <= self.size - k - 1
            for j in range(k):
                ok &= self.CONT[(t + j) % self.T, e]
            out_t.append(t[ok][:need])
            out_e.append(e[ok][:need])
            need -= int(ok.sum().clamp(max=need))
        return torch.cat(out_t), torch.cat(out_e)

    def starts(self, B, hist):
        """B imagination start rows with hist - 1 rows of history inside the buffer."""
        out_t, out_e, need = [], [], B
        while need > 0:
            m = need * 2
            t = (self.ptr - self.size + torch.randint(0, self.size, (m,), device=self.device)) % self.T
            e = torch.randint(0, self.N, (m,), device=self.device)
            ok = self._age(t) >= torch.clamp(self.EPS[t, e], max=hist - 1)
            out_t.append(t[ok][:need])
            out_e.append(e[ok][:need])
            need -= int(ok.sum().clamp(max=need))
        return torch.cat(out_t), torch.cat(out_e)


def lr_at(it, a):
    f = min(it / a.lr_iters, 1.0)
    return a.lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * f)))


# ------------------------------------------------------------------------------------------------------------- main
def main():
    a = args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = "cuda:0"
    out = os.path.join("logs", "supermimic", a.run)
    os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out, "args.json"), "w"), indent=1)
    logf = open(os.path.join(out, "log.jsonl"), "a")

    env = SimEnv(a.envs, dev, body=a.body)
    env.unstick = bool(a.unstick)
    lay = env.lay
    _, m = load_model(body=a.body)
    kin = Kin(m, lay, bodies=tracked(a.body), device=dev)
    lib = MotionLib(a.data, lay, kin, fps=round(1 / env.dt), exclude=a.exclude.split(","), device=dev)
    task = Task(lay, kin, lib, rest_pose(m, lay, lib), env.dt, fail_dist=a.fail_dist, device=dev)
    if a.w:
        task.W = {**Task.W, **{k: float(v) for k, v in (x.split(":") for x in a.w.split(","))}}
        task.R_MAX = sum(v for v in task.W.values() if v > 0)
    fps = round(1 / env.dt)
    g_max = task.R_MAX * env.dt / (1 - a.gamma)
    sampler = ResetSampler(lib, fps, g_max, dev)
    if a.boost:
        sampler.set_boost({k: float(v) for k, v in (x.split(":") for x in a.boost.split(","))})
    if a.clutch_boost != 1.0:  # stalls happen at the bite point (stopping, pulling away), rare in a uniform draw
        slip = ((task.ref_eng > 0.1) & (task.ref_eng < 0.9)).float()
        hit = torch.zeros(sampler.n, device=dev).index_add_(0, sampler.bin_of, slip) > 0
        hit = hit | torch.roll(hit, -1)  # ponytail: the bin before may belong to the previous clip, harmless
        sampler.boost[hit] *= a.clutch_boost
        print(f"[supermimic] clutch_boost x{a.clutch_boost} on {int(hit.sum())}/{sampler.n} bins", flush=True)
    max_steps = int(a.ep_len / env.dt)
    H = a.hist
    print(f"[supermimic] {len(lib.names)} clips, {lib.total} frames ({lib.total / fps / 60:.1f} min), {sampler.n} bins, "
          f"{a.envs} envs, dt {env.dt}, state {lay.s_dim}, obs {task.obs_dim}, goal {task.goal_dim}", flush=True)

    wm = WorldModel(lay, task.tau, env.dt_sub, env.n_sub).to(dev)
    pi = make_policy(task.obs_dim, task.goal_dim, lay.nu, vars(a)).to(dev)
    critic = Critic(lay.s_dim, task.goal_dim).to(dev)
    opt_wm = torch.optim.Adam(wm.parameters(), lr=a.lr)
    opt_pi = torch.optim.Adam(pi.parameters(), lr=a.lr, betas=(0.9, 0.95))
    opt_v = torch.optim.Adam(critic.parameters(), lr=a.lr)
    it0 = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        for mod, k in ((wm, "wm"), (pi, "pi"), (critic, "critic"), (opt_wm, "opt_wm"), (opt_pi, "opt_pi"), (opt_v, "opt_v")):
            mod.load_state_dict(ck[k])
        if "q0" in ck:
            task.q0 = ck["q0"].to(dev)
        G, seen, past = ck["sampler"]
        if G.numel() == sampler.n:
            sampler.G, sampler.seen, sampler.past = G, seen, past
        it0 = ck["it"]
    N = a.envs
    rb = Replay(a.buffer, N, lay.s_dim, lay.nu, dev)
    print(f"[supermimic] setup: alloc {torch.cuda.memory_allocated() / 2**30:.2f} reserved {torch.cuda.memory_reserved() / 2**30:.2f} GB", flush=True)

    # ------------------------------------------------------------------ simulator state of the collection
    ids = torch.arange(N, device=dev)
    idx, sbin = sampler.sample(N)
    env.reset(ids, lib, idx, noise=a.rsi_noise)
    s = env.state()
    strength = torch.ones(N, lay.nu, device=dev)

    def new_strength(d):
        if a.strength_dr > 0:
            strength[d] = torch.empty(d.numel(), lay.nu, device=dev).uniform_(1 - a.strength_dr, 1 + a.strength_dr)

    def randomized(act):
        """The raw action whose excitation is strength x the policy's (clipped to (0, 1)): what the simulator gets
        and the replay stores, so the world model sees the excitation that acted."""
        if a.strength_dr <= 0:
            return act
        u = (excitation(act) * strength).clamp(1e-4, 1 - 1e-4)
        return 0.5 + torch.logit(u) / SLOPE

    new_strength(ids)
    last_u = torch.zeros(N, lay.nu, device=dev)
    ep_t = torch.zeros(N, dtype=torch.long, device=dev)
    ep_ret = torch.zeros(N, device=dev)
    ep_rew = torch.zeros(N, device=dev)

    def fresh_obs(s_):
        o = task.obs(s_)
        return o + task.obs_noise(o.shape[:-1], dev)

    hist = fresh_obs(s)[:, None].repeat(1, H, 1)
    stats = {"ep": 0, "fail": 0, "clip_end": 0, "len": 0.0, "rew": 0.0, "steps": 0, "step_rew": 0.0, "dist": 0.0, "car": 0.0, "nan": 0}
    terms_sum = {}

    def collect():
        nonlocal s, last_u, idx, sbin, hist
        with torch.no_grad():
            g = task.goal(s, idx)
            act = pi(hist, g, sample=bool(a.vae))
            a_ex = randomized(act + a.act_noise * torch.randn_like(act))
            pi.o_norm.update(hist[:, -1])
            pi.g_norm.update(g)
            critic.norm.update(critic.inputs(s, g))
            s1 = env.step(a_ex)
            if a.push_rate > 0:
                kick = (torch.rand(N, device=dev) < a.push_rate * env.dt).nonzero().squeeze(1)
                if kick.numel():
                    env.kick(kick, a.push_vel)
                    s1 = env.state()
            # a blown-up simulation (single env, NaN / inf state; driver_fb_v2 crashed at it ~1080 when its NaN return
            # reached the reset sampler) ends its episode as a failure; the previous state stands in so no NaN
            # reaches the normalisers, the reward or the replay
            bad = ~torch.isfinite(s1).all(-1)
            if bad.any():
                s1 = torch.where(bad[:, None], s, s1)
                stats["nan"] += int(bad.sum())
            u = excitation(a_ex)
            idx1 = torch.minimum(idx + 1, lib.last(idx))
            r, terms, t = task.reward(s1, u, last_u, idx1, parts=True)
            for k, v in terms.items():
                terms_sum[k] = terms_sum.get(k, 0.0) + float(v.sum())
            fail = task.failed(t, scale=a.fail_scale) | bad
            clip_end = idx1 >= lib.last(idx)
            tout = clip_end | (ep_t + 1 >= max_steps)
            done = fail | tout
            rb.add(S=s, A=a_ex, IDX=idx, CONT=~done, EPS=ep_t)
            wm.update_norm(s, a_ex, s1)
            ep_ret.add_(r * a.gamma ** ep_t.float())
            ep_rew.add_(r)
            stats["steps"] += N
            stats["step_rew"] += float(r.sum())
            stats["dist"] += float(t["dist"].sum())
            stats["car"] += float(t["car_rms"].sum())
            s, idx, last_u = s1, idx1, u
            ep_t.add_(1)
            hist = torch.cat([hist[:, 1:], fresh_obs(s)[:, None]], 1)
            d = done.nonzero().squeeze(1)
            if d.numel():
                boot = torch.where(fail[d], 0.0, a.gamma ** ep_t[d].float() * sampler.G[sampler.bin_of[idx[d]]])
                sampler.update(sbin[d], ep_ret[d] + boot)
                stats["ep"] += d.numel()
                stats["fail"] += int(fail[d].sum())
                stats["clip_end"] += int(clip_end[d].sum())
                stats["len"] += float(ep_t[d].sum()) * env.dt
                stats["rew"] += float(ep_rew[d].sum())
                nidx, nb = sampler.sample(d.numel())
                idx[d], sbin[d] = nidx, nb
                env.reset(d, lib, idx, noise=a.rsi_noise)
                new_strength(d)
                s = env.state()
                last_u[d] = 0.0
                ep_t[d] = 0
                ep_ret[d] = 0.0
                ep_rew[d] = 0.0
                hist[d] = fresh_obs(s[d])[:, None].repeat(1, H, 1)

    # ------------------------------------------------------------------ world model
    def wm_update():
        t, e = rb.windows(a.wm_batch, a.k)
        scale = wm.out_norm.std()
        sh = rb.S[t, e]
        loss = 0.0
        for j in range(a.k):
            r = (t + j) % rb.T
            sh = wm(sh, rb.A[r, e])
            loss = loss + wm.error(sh, rb.S[(r + 1) % rb.T, e], scale).square().mean()
        loss = loss / a.k
        opt_wm.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
        opt_wm.step()
        return float(loss.detach())

    # ------------------------------------------------------------------ policy through imagination
    def _imag_step(sh, ix, h, lu):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(a.bf16)):
            g = task.goal(sh, ix)
            act = pi(h, g, sample=bool(a.vae))
            s1 = wm(sh, act)
            u = excitation(act)
            ix1 = torch.minimum(ix + 1, lib.last(ix))
            r, _, tr = task.reward(s1, u, lu, ix1, parts=True)
            d = task.failed(tr, soft=a.soft_fail, scale=a.fail_scale)
            o = task.obs(s1)
            h1 = torch.cat([h[:, 1:], (o + task.obs_noise(o.shape[:-1], o.device))[:, None]], 1)
            return g, s1, ix1, r, d, h1, u

    imag_step = torch.compile(_imag_step) if a.compile else _imag_step
    kl_log = [0.0]

    def pi_update(step_pi=True):
        t, e = rb.starts(a.rollouts, H)
        B = t.numel()
        s0, idx0 = rb.S[t, e], rb.IDX[t, e]
        back = torch.arange(H - 1, -1, -1, device=dev)
        rows = (t[:, None] - torch.minimum(back[None], rb.EPS[t, e][:, None])) % rb.T
        ee = e[:, None].expand_as(rows)
        with torch.no_grad():
            h0 = task.obs(rb.S[rows, ee])
        h = h0 + task.obs_noise(h0.shape[:-1], dev)
        lu = rb.last_u(t, e)
        sh, ix = s0, idx0
        c = torch.ones(B, device=dev)
        J = torch.zeros(B, device=dev)
        S, G, R, D = [], [], [], []
        for p in critic.parameters():
            p.requires_grad_(False)
        for step in range(a.horizon):
            g, s1, ix1, r, d, h1, u = imag_step(sh, ix, h, lu)
            S.append(sh.detach())
            G.append(g.detach())
            J = J + a.gamma ** step * c * r
            c = c * (1 - d)
            R.append(r.detach())
            D.append(d.detach())
            sh, ix, lu, h = s1, ix1, u, h1
        gH = task.goal(sh, ix)
        J = J + a.gamma ** a.horizon * c * critic(sh, gH)
        loss_pi = -J.mean()
        if a.vae:
            kd = pi.kl_dims(torch.cat(G[::4], 0)).mean(0)  # batch mean per latent dimension
            kl = kd.sum()
            # free bits: no pressure below free_bits nats per dimension (driver_fb_v1 collapsed to KL 0.02 by it250:
            # z carried nothing, the decoder never saw the reference)
            loss_pi = loss_pi + a.kl_coef * kd.clamp(min=a.free_bits).sum()
            kl_log[0] = float(kl.detach())
        opt_pi.zero_grad(set_to_none=True)
        loss_pi.backward()
        torch.nn.utils.clip_grad_norm_(pi.parameters(), 1.0)
        torch.nn.utils.clip_grad_value_(pi.parameters(), 0.1)
        if step_pi:
            opt_pi.step()
        for p in critic.parameters():
            p.requires_grad_(True)
        # critic: lambda-returns over the imagined transitions (fixed targets)
        S.append(sh.detach())
        G.append(gH.detach())
        with torch.no_grad():
            Ss, Gs = torch.stack(S), torch.stack(G)
            V = critic(Ss, Gs)
            ret = torch.zeros(a.horizon, B, device=dev)
            nxt = V[-1]
            for k in range(a.horizon - 1, -1, -1):
                nxt = R[k] + a.gamma * (1 - D[k]) * ((1 - a.lam) * V[k + 1] + a.lam * nxt)
                ret[k] = nxt
        X = critic.inputs(Ss[:-1], Gs[:-1]).reshape(-1, critic.norm.mean.numel())
        Y = ret.reshape(-1)
        lv = 0.0
        for _ in range(5):
            perm = torch.randperm(Y.numel(), device=dev)
            for mb in perm.chunk(4):
                v = critic.net(critic.norm(X[mb])).squeeze(-1)
                l = (v - Y[mb]).square().mean()
                opt_v.zero_grad(set_to_none=True)
                l.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                opt_v.step()
                lv = l.item()
        return float(loss_pi), lv, float(c.mean()), float(torch.stack(R).mean() / env.dt)

    def save(it, name):
        torch.save({"it": it, "wm": wm.state_dict(), "pi": pi.state_dict(), "critic": critic.state_dict(),
                    "opt_wm": opt_wm.state_dict(), "opt_pi": opt_pi.state_dict(), "opt_v": opt_v.state_dict(),
                    "sampler": (sampler.G, sampler.seen, sampler.past), "q0": task.q0.cpu(), "args": vars(a)}, os.path.join(out, name))

    # ------------------------------------------------------------------ warm-up
    t_start = time.time()
    for _ in range(a.warmup_steps):  # also on resume: the replay buffer is not saved
        collect()
    gb = lambda f: f() / 2**30  # noqa: E731
    print(f"[supermimic] after warm-up: alloc {gb(torch.cuda.memory_allocated):.2f} peak {gb(torch.cuda.max_memory_allocated):.2f} "
          f"reserved {gb(torch.cuda.memory_reserved):.2f} GB ({time.time() - t_start:.0f} s)", flush=True)
    if not a.resume:
        for i in range(a.warmup_wm):
            l = wm_update()
            if i % 100 == 0:
                print(f"[warmup] wm step {i}: loss {l:.4f}", flush=True)
    acc, tm = 0.0, {"collect": 0.0, "wm": 0.0, "pi": 0.0}
    agg = {"wm": 0.0, "pi": 0.0, "v": 0.0, "surv": 0.0, "imag_r": 0.0, "n": 0}
    end = a.iters if not a.max_steps_run else min(a.iters, it0 + a.max_steps_run)
    for it in range(it0, end):
        if a.leg_free:
            task.leg_w.fill_(min(1.0, max(0.0, 1 - (it - it0 - a.pi_freeze) / a.leg_free)))
        for o in (opt_wm, opt_pi, opt_v):
            for gr in o.param_groups:
                gr["lr"] = lr_at(it, a)
        acc += 1.0 / a.utd
        t0 = time.time()
        while acc >= 1.0:
            collect()
            acc -= 1.0
        torch.cuda.synchronize()
        t1 = time.time()
        lw = sum(wm_update() for _ in range(a.wm_steps)) / a.wm_steps
        torch.cuda.synchronize()
        t2 = time.time()
        lp, lv, surv, ir = pi_update(step_pi=not (a.resume and it < it0 + a.pi_freeze))
        torch.cuda.synchronize()
        t3 = time.time()
        tm["collect"] += t1 - t0
        tm["wm"] += t2 - t1
        tm["pi"] += t3 - t2
        for k, v in (("wm", lw), ("pi", lp), ("v", lv), ("surv", surv), ("imag_r", ir)):
            agg[k] += v
        agg["n"] += 1
        if (it + 1) % a.log_every == 0 or it + 1 == end:
            n = agg["n"]
            ep = max(stats["ep"], 1)
            rec = {"it": it + 1, "h": round((time.time() - t_start) / 3600, 3), "lr": lr_at(it, a), "leg_w": round(float(task.leg_w), 3),
                   "sim_rew_step": round(stats["step_rew"] / max(stats["steps"], 1) / env.dt, 3),
                   "sim_dist_cm": round(100 * stats["dist"] / max(stats["steps"], 1), 2),
                   "sim_car_rms": round(stats["car"] / max(stats["steps"], 1), 2), "sim_nan": stats["nan"], "unstuck": env.n_unstuck,
                   "ep_len_s": round(stats["len"] / ep, 2), "fail_rate": round(stats["fail"] / ep, 3),
                   "ep_norm_return": round(stats["rew"] / ep / (task.R_MAX * env.dt * max_steps), 3),
                   "wm_loss": round(agg["wm"] / n, 4), "pi_loss": round(agg["pi"] / n, 4),
                   "v_loss": round(agg["v"] / n, 5), "imag_survival": round(agg["surv"] / n, 3),
                   "imag_rew_step": round(agg["imag_r"] / n, 3), "G_mean": round(float(sampler.G.mean()), 3),
                   "enc_kl": round(kl_log[0], 2), "mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                   **{f"r_{k}": round(v / max(stats["steps"], 1), 3) for k, v in terms_sum.items()},
                   **{f"t_{k}": round(v / n, 4) for k, v in tm.items()}}
            terms_sum.clear()
            print(json.dumps(rec), flush=True)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            stats.update({k: 0 if isinstance(v, int) else 0.0 for k, v in stats.items()})
            agg = {k: 0.0 for k in agg}
            agg["n"] = 0
            tm = {k: 0.0 for k in tm}
        if (it + 1) % a.save_every == 0:
            save(it + 1, f"ckpt_{it + 1}.pt")
            save(it + 1, "last.pt")
        if a.max_hours and time.time() - t_start > a.max_hours * 3600:  # Windows: timeout's SIGINT never arrives
            end = it + 1
            break
    save(end, "last.pt")


if __name__ == "__main__":
    main()
