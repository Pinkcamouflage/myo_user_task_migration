"""Run: .venv/Scripts/python.exe -m myo_core.rl.test_film_model"""
import torch
from tensordict import TensorDict

from myo_core.rl import FiLMModel

B = 8
obs = TensorDict({"agent_state": torch.randn(B, 20), "condition": torch.randn(B, 6)}, batch_size=[B])
groups = {"actor": ["agent_state", "condition"]}
dist = {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"}
m = FiLMModel(obs, groups, "actor", 5, hidden_dims=(32, 16), obs_normalization=True, distribution_cfg=dict(dist))

# untrained FiLM == identity: output must not depend on the condition
a = m(obs)
obs2 = obs.clone(); obs2["condition"] = torch.randn(B, 6)
assert torch.allclose(a, m(obs2)), "zero-initialised FiLM must ignore the condition"
assert m.obs_dim == 20, "condition must not enter the trunk"

# after a gradient step the condition must matter
opt = torch.optim.SGD(m.parameters(), lr=0.1)
loss = (m(obs) - torch.randn(B, 5)).pow(2).mean()
loss.backward(); opt.step()
assert not torch.allclose(m(obs), m(obs2)), "condition has no effect after training"
assert m(obs, stochastic_output=True).shape == (B, 5)
print("ok")
