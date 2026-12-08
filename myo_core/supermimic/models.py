"""Networks (Table A.4 of the paper, as supermimic_paket/supermimic/models.py), for the fixed-base muscle model:

  world model f_w   MLP (2048 x 3, SiLU, LayerNorm) on [q, qd, act, u] -> joint deltas (dq, new qd); the muscle
                    activation of the next state is MuJoCo's activation dynamics (core.muscle_act), not learned
  policy            variational motion encoder goal -> (mu, log sigma) -> z = tanh(mu + sigma eps) (Z_DIM), shared
                    decoder [z, last HIST observations] -> raw muscle actions (NU); KL(N(mu, sigma) || N(0, I))
  critic            MLP (256, 128) on [s, goal]
"""
from __future__ import annotations

import torch
from torch import nn

from .core import Layout, excitation, muscle_act

Z_DIM = 32


def mlp(i, hidden, o, act=nn.ELU, norm=False):
    layers, d = [], i
    for h in hidden:
        layers += [nn.Linear(d, h)] + ([nn.LayerNorm(h)] if norm else []) + [act()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class Normalizer(nn.Module):
    """Running mean / std (updated from simulator data only; constant for the gradients)."""

    def __init__(self, dim, eps=1e-2, clip=10.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(0.0))
        self.eps, self.clip = eps, clip

    @torch.no_grad()
    def update(self, x):
        x = x.reshape(-1, x.shape[-1]).float()
        n = x.shape[0]
        m, v = x.mean(0), x.var(0, unbiased=False)
        tot = self.count + n
        d = m - self.mean
        self.mean += d * n / tot
        self.var = (self.var * self.count + v * n + d.square() * self.count * n / tot) / tot
        self.count = tot

    def forward(self, x):
        return ((x - self.mean) / (self.var + self.eps ** 2).sqrt()).clamp(-self.clip, self.clip)

    def std(self):
        return (self.var + self.eps ** 2).sqrt()


class WorldModel(nn.Module):
    def __init__(self, lay: Layout, tau: torch.Tensor, dt_sub: float, n_sub: int, hidden=(2048, 2048, 2048)):
        super().__init__()
        self.lay, self.dt_sub, self.n_sub = lay, dt_sub, n_sub
        self.register_buffer("tau", tau)
        nin = lay.s_dim + lay.nu
        self.net = mlp(nin, hidden, 2 * lay.nq, act=nn.SiLU, norm=True)
        self.in_norm = Normalizer(nin)
        self.out_norm = Normalizer(2 * lay.nq)

    def deltas(self, s, s1):
        q, _, _ = self.lay.split(s)
        q1, qd1, _ = self.lay.split(s1)
        return torch.cat([q1 - q, qd1], -1)

    def forward(self, s, a):
        """s (B, S), raw action a (B, NU) -> next state."""
        q, _, act = self.lay.split(s)
        u = excitation(a)
        x = self.in_norm(torch.cat([s, u], -1))
        d = self.net(x).float() * self.out_norm.std() + self.out_norm.mean
        nq = self.lay.nq
        act1 = muscle_act(act, u, self.tau, self.dt_sub, self.n_sub)
        return torch.cat([q + d[..., :nq], d[..., nq:], act1], -1)

    @torch.no_grad()
    def update_norm(self, s, a, s1):
        self.in_norm.update(torch.cat([s, excitation(a)], -1))
        self.out_norm.update(self.deltas(s, s1))

    def error(self, s_hat, s, scale):
        """Per-dimension error of a predicted state (joints only; activations are exact) / scale (2 NQ)."""
        q, qd, _ = self.lay.split(s)
        qh, qdh, _ = self.lay.split(s_hat)
        return torch.cat([qh - q, qdh - qd], -1) / scale


def make_policy(obs_dim: int, goal_dim: int, nu: int, args: dict):
    """The policy as a run's args describe it (pi_hidden "" = the default size, e.g. "1024,512,256")."""
    kw = {}
    if args.get("pi_hidden"):
        h = tuple(int(x) for x in str(args["pi_hidden"]).split(","))
        kw = dict(enc_hidden=h, dec_hidden=h)
    return Policy(obs_dim, goal_dim, nu, args["hist"], variational=bool(args["vae"]), **kw)


class Policy(nn.Module):
    """encoder(goal) -> z -> decoder(z, last HIST observations) -> raw muscle actions. Variational: the encoder also
    outputs log sigma (head enc_ls); z = tanh(mu + sigma eps) while training, KL to N(0, I) on the pre-tanh variable.
    ``latent`` returns the mean tanh(mu) unless sample=True."""

    def __init__(self, obs_dim: int, goal_dim: int, nu: int, hist: int, variational: bool = True,
                 enc_hidden=(2048, 1024, 512, 256), dec_hidden=(2048, 1024, 512, 256)):
        super().__init__()
        self.hist = hist
        self.enc = mlp(goal_dim, enc_hidden, Z_DIM)
        self.dec = mlp(Z_DIM + hist * obs_dim, dec_hidden, nu)
        self.o_norm = Normalizer(obs_dim)
        self.g_norm = Normalizer(goal_dim)
        self.enc_ls = None
        if variational:
            self.enc_ls = nn.Linear(self.enc[-1].in_features, Z_DIM)
            nn.init.zeros_(self.enc_ls.weight)
            nn.init.constant_(self.enc_ls.bias, -2.0)  # sigma 0.14 at the start

    def mu_ls(self, g):
        h = self.enc[:-1](self.g_norm(g))
        mu = self.enc[-1](h).float()
        ls = self.enc_ls(h).float().clamp(-6.0, 1.0) if self.enc_ls is not None else None
        return mu, ls

    def latent(self, g, sample: bool = False):
        mu, ls = self.mu_ls(g)
        if sample and ls is not None:
            mu = mu + ls.exp() * torch.randn_like(mu)
        return torch.tanh(mu)

    def kl(self, g):
        return self.kl_dims(g).sum(-1)

    def kl_dims(self, g):
        """KL to N(0, 1) per latent dimension (..., Z_DIM)."""
        mu, ls = self.mu_ls(g)
        if ls is None:
            return torch.zeros_like(mu)
        return 0.5 * (mu.square() + (2 * ls).exp() - 1 - 2 * ls)

    def decode(self, z, hist):
        return self.dec(torch.cat([z, self.o_norm(hist).flatten(-2)], -1)).float()

    def forward(self, hist, g, sample: bool = False):
        """hist (B, HIST, OBS) oldest first, g (B, GOAL) -> raw action (B, NU)."""
        return self.decode(self.latent(g, sample), hist)


class Critic(nn.Module):
    def __init__(self, s_dim: int, goal_dim: int):
        super().__init__()
        self.net = mlp(s_dim + goal_dim, (256, 128), 1)
        self.norm = Normalizer(s_dim + goal_dim)

    def inputs(self, s, g):
        return torch.cat([s, g], -1)

    def forward(self, s, g):
        return self.net(self.norm(self.inputs(s, g))).float().squeeze(-1)
