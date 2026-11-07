"""Beta policy distribution for muscle excitations, drop-in for rsl_rl's GaussianDistribution.

The env maps actions with ctrl = sigmoid(5 (a - 0.5)) (myo_core/common/action.py). A Gaussian
on `a` saturates there: noise on a muscle whose mean sits deep in the flat tail costs nothing,
so the entropy bonus inflates the std and the policy turns bang-bang. Here the distribution
lives on the excitation x in (0, 1) itself:

    m = sigmoid(5 (mu - 0.5))          mu = MLP output (same head as the Gaussian mean)
    x ~ Beta(1 + m k, 1 + (1 - m) k)   mode = m, k = learned concentration per muscle
    a = 0.5 + logit(x) / 5             what the env receives; its sigmoid gives back x

alpha, beta >= 1 keeps the density finite at the bounds. The deterministic output is mu, i.e.
the mode m, so a Gaussian checkpoint converts by swapping std_param for log_concentration and
keeps its deterministic behaviour. log_prob is that of x (the Jacobian of a -> x does not
depend on the parameters and cancels in the PPO ratio); entropy and KL are those of x.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Beta

from rsl_rl.modules.distribution import Distribution

SLOPE = 5.0          # must match MyoMuscleActivationAction
EPS = 1e-5


def to_excitation(a: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(SLOPE * (a - 0.5))


def to_action(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(EPS, 1 - EPS)
    return 0.5 + torch.log(x / (1 - x)) / SLOPE


class BetaDistribution(Distribution):
    def __init__(self, output_dim: int, init_concentration: float = 20.0,
                 concentration_range: tuple[float, float] = (2.0, 2000.0)) -> None:
        super().__init__(output_dim)
        self.log_concentration = nn.Parameter(torch.full((output_dim,), float(init_concentration)).log())
        self.log_range = [float(torch.tensor(r).log()) for r in concentration_range]
        self._distribution: Beta | None = None
        Beta.set_default_validate_args(False)

    def update(self, mlp_output: torch.Tensor) -> None:
        m = to_excitation(mlp_output)
        k = self.log_concentration.clamp(*self.log_range).exp()
        self._distribution = Beta(1 + m * k, 1 + (1 - m) * k)

    def sample(self) -> torch.Tensor:
        return to_action(self._distribution.sample())

    def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
        return mlp_output

    def as_deterministic_output_module(self) -> nn.Module:
        return nn.Identity()

    @property
    def input_dim(self) -> int:
        return self.output_dim

    @property
    def mean(self) -> torch.Tensor:
        return to_action(self._distribution.mean)

    @property
    def std(self) -> torch.Tensor:
        return self._distribution.stddev          # in excitation units (0..1), for logging

    @property
    def entropy(self) -> torch.Tensor:
        return self._distribution.entropy().sum(-1)

    @property
    def params(self) -> tuple[torch.Tensor, ...]:
        return (self._distribution.concentration1, self._distribution.concentration0)

    def log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        x = to_excitation(outputs).clamp(EPS, 1 - EPS)
        return self._distribution.log_prob(x).sum(-1)

    def kl_divergence(self, old_params, new_params) -> torch.Tensor:
        return torch.distributions.kl_divergence(Beta(*old_params), Beta(*new_params)).sum(-1)


def gaussian_to_beta_checkpoint(src: str, dst: str, init_concentration: float = 20.0) -> None:
    """Swap the actor's Gaussian std for a Beta concentration; reset the optimizer moments."""
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    actor = ckpt["actor_state_dict"]
    std = actor.pop("distribution.std_param")
    actor["distribution.log_concentration"] = torch.full_like(std, float(init_concentration)).log()
    ckpt["optimizer_state_dict"]["state"] = {}
    torch.save(ckpt, dst)
