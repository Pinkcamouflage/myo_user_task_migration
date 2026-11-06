"""FiLM-conditioned MLP for rsl_rl (Perez et al. 2018, "FiLM: Visual Reasoning with a General
Conditioning Layer").

    h_i = act( gamma_i(c) * (W_i h_{i-1} + b_i) + beta_i(c) )

The observation groups listed for the model's obs set feed the MLP trunk, except
`condition_group`, which only drives the per-layer (gamma, beta). gamma = 1 + delta and
the generator's last layer starts at zero, so an untrained FiLM model is exactly the
plain MLP: conditioning starts as identity and cannot destabilise early PPO updates.

Use: rl_cfg.actor = FiLMModelCfg(...) (class_name points here). Extra fields reach the
constructor as kwargs because rsl_rl calls  cls(obs, obs_groups, obs_set, out_dim, **cfg).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from mjlab.rl import RslRlModelCfg
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP
import math

from rsl_rl.utils import resolve_nn_activation, unpad_trajectories


@dataclass
class FiLMModelCfg(RslRlModelCfg):
    class_name: str = "myo_core.rl.film_model:FiLMModel"
    condition_group: str = "condition"
    condition_hidden_dims: tuple[int, ...] = (128, 128)


class FiLMTrunk(nn.Module):
    def __init__(self, in_dim: int, out_dim, hidden_dims, activation: str, cond_dim: int, cond_hidden_dims):
        super().__init__()
        dims = [in_dim, *hidden_dims]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        # head[-2] is the output Linear, as rsl_rl distributions expect (cf. rsl_rl.modules.MLP)
        if isinstance(out_dim, (list, tuple)):
            self.head = nn.Sequential(nn.Linear(dims[-1], math.prod(out_dim)), nn.Unflatten(-1, tuple(out_dim)))
        else:
            self.head = nn.Sequential(nn.Linear(dims[-1], out_dim), nn.Identity())
        self.act = resolve_nn_activation(activation)
        self.hidden_dims = list(hidden_dims)
        # condition encoder -> all (delta_gamma, beta) at once
        self.generator = MLP(cond_dim, 2 * sum(hidden_dims), cond_hidden_dims, activation)
        last = [m for m in self.generator.modules() if isinstance(m, nn.Linear)][-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        film = self.generator(cond).split([d for d in self.hidden_dims for _ in (0, 1)], dim=-1)
        for i, layer in enumerate(self.layers):
            x = self.act((1.0 + film[2 * i]) * layer(x) + film[2 * i + 1])
        return self.head(x)


class FiLMModel(MLPModel):
    """MLPModel whose trunk is FiLM-modulated by one observation group."""

    def __init__(self, obs, obs_groups, obs_set, output_dim, hidden_dims=(256, 256, 256), activation="elu",
                 obs_normalization=False, distribution_cfg=None, condition_group="condition",
                 condition_hidden_dims=(128, 128)):
        if condition_group not in obs_groups[obs_set]:
            raise ValueError(f"FiLMModel: '{condition_group}' must be in obs_groups['{obs_set}']")
        self.condition_group = condition_group
        trunk_groups = {**obs_groups, obs_set: [g for g in obs_groups[obs_set] if g != condition_group]}
        super().__init__(obs, trunk_groups, obs_set, output_dim, hidden_dims, activation, obs_normalization,
                         distribution_cfg)
        cond_dim = obs[condition_group].shape[-1]
        out_dim = self.distribution.input_dim if self.distribution is not None else output_dim
        self.mlp = FiLMTrunk(self.obs_dim, out_dim, hidden_dims, activation, cond_dim, condition_hidden_dims)
        if self.distribution is not None:
            self.distribution.init_mlp_weights(self.mlp.head)

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        obs = unpad_trajectories(obs, masks) if masks is not None and not self.is_recurrent else obs
        out = self.mlp(self.get_latent(obs, masks, hidden_state), obs[self.condition_group])
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(out)
                return self.distribution.sample()
            return self.distribution.deterministic_output(out)
        return out

    def as_jit(self):
        raise NotImplementedError("FiLMModel export is not implemented")

    def as_onnx(self, verbose: bool):
        raise NotImplementedError("FiLMModel export is not implemented")
