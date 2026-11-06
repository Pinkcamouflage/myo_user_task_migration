"""Smoke test: build the driver_touch env + PPO runner on the GPU, step it, run one update.

Run:  .venv/Scripts/python.exe -m myo_core.task.driver_touch.check_env [hydra overrides]
"""
import sys
from dataclasses import asdict
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf, open_dict

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from myo_core import myo_mjlab_register
from myo_core.rl import FiLMModel
from myo_core.task.driver_touch.driver_touch_task_component import LIMBS, SLOT, _state

root = Path(__file__).resolve().parents[3]
with initialize_config_dir(version_base=None, config_dir=str(root / "myo_config"), job_name="check"):
    cfg = compose("base", overrides=["task=driver_touch", "env.num_envs=64", "wandb.enabled=false",
                                     "rl.num_steps_per_env=8", *sys.argv[1:]], return_hydra_config=True)
HydraConfig.instance().set_config(cfg)
with open_dict(cfg):
    cfg.pop("hydra")
myo_mjlab_register(OmegaConf.to_object(cfg))

env = ManagerBasedRlEnv(load_env_cfg("MyoUser"), device="cuda:0")
obs, _ = env.reset()
print({k: tuple(v.shape) for k, v in obs.items()})
assert obs["condition"].shape[-1] == len(LIMBS) * SLOT
cmd = _state(env)["cmd"]
print("commands (env 0..3):", cmd[:4].tolist(), "| active limbs per env:", (cmd > 0).sum(-1)[:8].tolist())
assert ((cmd > 0).sum(-1) >= 1).all()

for _ in range(30):
    obs, rew, term, trunc, extras = env.step(2 * torch.rand(env.num_envs, env.action_manager.total_action_dim,
                                                             device=env.device) - 1)
assert all(torch.isfinite(v).all() for v in obs.values()), "non-finite observation"
terms = {n: float(env.reward_manager._step_reward[:, i].mean()) for i, n in enumerate(env.reward_manager.active_terms)}
print("reward terms (mean, last step):", {k: round(v, 4) for k, v in terms.items()})

wrapped = RslRlVecEnvWrapper(env, clip_actions=None)
runner = MjlabOnPolicyRunner(wrapped, asdict(load_rl_cfg("MyoUser")), log_dir=None, device="cuda:0")
assert isinstance(runner.alg.actor, FiLMModel) and isinstance(runner.alg.critic, FiLMModel), type(runner.alg.actor)
runner.learn(num_learning_iterations=1)
print("ok: actor", runner.alg.actor.obs_dim, "obs ->", env.action_manager.total_action_dim, "muscles")
