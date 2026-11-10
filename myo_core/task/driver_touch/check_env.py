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
from myo_core.task.driver_touch.driver_touch_task_component import (
    ELEMENTS, LIMBS, MOVE, SLOT, _closure, _power_grip, _control_error, _move_touch, _rim_grip, _target_points, _geo, _effectors, _limb_scores, _palm_touch, _state, move_progress, resample_value, sample_values)

root = Path(__file__).resolve().parents[3]
with initialize_config_dir(version_base=None, config_dir=str(root / "myo_config"), job_name="check"):
    cfg = compose("base", overrides=["task=driver_touch", "env.num_envs=64", "wandb.enabled=false",
                                     "rl.num_steps_per_env=8", *sys.argv[1:]], return_hydra_config=True)
HydraConfig.instance().set_config(cfg)
with open_dict(cfg):
    cfg.pop("hydra")
myo_mjlab_register(OmegaConf.to_object(cfg))

# form closure: points around the tube cross-section
d = torch.deg2rad
phi = d(torch.tensor([[0., 120, 240, 0], [0, 10, 0, 0], [30, 0, 0, 0], [0, 180, 0, 0], [350, 100, 200, 0]]))
f = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0]], dtype=torch.bool)
c = _closure(phi, f)
assert torch.allclose(c, torch.tensor([1.0, 10 / 180, 0.0, 1.0, 1.0])), c

# power grip (phi: 0 outer edge, 90 driver face, 180 inner edge, -90 back)
from myo_core.task.driver_touch.driver_touch_task_component import _HAND
def hand(pts):
    ph, f = torch.zeros(1, len(_HAND)), torch.zeros(1, len(_HAND), dtype=torch.bool)
    for b, a in pts.items():
        ph[0, _HAND.index(b)], f[0, _HAND.index(b)] = d(torch.tensor(float(a))), True
    return _power_grip(ph, f).item()
good = {"thirdmc": 45, "fourthmc": 30, **{f"proxph{k}": -30 for k in (2, 3, 4, 5)},
        **{f"distph{k}": -150 for k in (2, 3, 4, 5)}, "distal_thumb": 150}
assert abs(hand(good) - 1) < 1e-5, hand(good)
assert abs(hand({k: v for k, v in good.items() if k != "distal_thumb"}) - 0.5) < 1e-5
scissor = {"distph5": -150, "midph5": -130, "midph4": -20, "midph3": 37, "midph2": 39}
assert hand(scissor) == 0.0
hook = {"fifthmc": -23, "firstmc": -16, "midph3": -127, "midph2": -117, "midph4": -113, "distph4": -115,
        "distph2": -100, "distph3": -100, "distph5": -172}   # model_12250: round the outside, palm a bit far back, no thumb
assert 0.15 < hand(hook) < 0.4, hand(hook)
assert hand({**hook, "distal_thumb": 150}) > 1.8 * hand(hook)    # the thumb coming inside pays
through = {"fourthmc": -47, "fifthmc": -30, "thirdmc": 127, "secondmc": 146, "midph2": 143, "proxph2": 167,
           "proxph3": -144, "proxph4": -109, "midph3": -79, "proxph5": -66, "distph3": -46,
           "distal_thumb": -126, "proximal_thumb": 162}   # left hand at model_14675: on the front, fingers through the wheel
assert hand(through) < 0.25, hand(through)
print("grips: hook", round(hand(hook), 2), "hook+thumb", round(hand({**hook, "distal_thumb": 150}), 2), "through", round(hand(through), 2))

from myo_core.task.driver_touch.driver_touch_task_component import _outside
assert torch.allclose(_outside(d(torch.tensor([0., 60, 90, 120, 170, -30]))), torch.tensor([1, 0.75, 0.25, 0, 0, 1.]), atol=1e-5)
env = ManagerBasedRlEnv(load_env_cfg("MyoUser"), device="cuda:0")
obs, _ = env.reset()
_g = _geo(env); _m = env.sim.mj_model
_eye = env.sim.data.xpos[0, next(b for b in range(_m.nbody) if _m.body(b).name.endswith("fixed-eye"))]
_ctr = env.scene[_g["site_cfg"].name].data.site_pos_w[0, _g["site_cfg"].site_ids[0]]
assert float((_eye - _ctr) @ torch.tensor(_g["rim_axis"], device=_eye.device)) > 0, "rim_axis must point to the driver"
print({k: tuple(v.shape) for k, v in obs.items()})
assert obs["condition"].shape[-1] == len(LIMBS) * SLOT
cmd = _state(env)["cmd"]
print("commands (env 0..3):", cmd[:4].tolist(), "| active limbs per env:", (cmd > 0).sum(-1)[:8].tolist())
assert ((cmd > 0).sum(-1) >= 1).all()

# move-mode error is 0 exactly at the target: gas at value 0.5, shifter in gear index 3
ctl = env.reward_manager.get_term_cfg("move").params
ctl = {k: ctl[k] for k in ("car_cfg", "full", "gears", "gate")}
st, robot = _state(env), env.scene["driver"]
st["cmd"][:] = 0
st["cmd"][:, 0], st["cmd"][:, 2] = ELEMENTS.index("shifter"), ELEMENTS.index("gas_pedal")
st["mode"][:], st["value"][:, 0], st["value"][:, 2] = MOVE, 3 / (len(ctl["gears"]) - 1), 0.5
jid = {n: robot.joint_names.index(n) for n in ("gas_pedal", "shifter_select", "shifter_gear")}
q = robot.data.joint_pos.clone()
q[:, jid["gas_pedal"]] = 0.5 * ctl["full"][-1]
q[:, jid["shifter_select"]], q[:, jid["shifter_gear"]] = ctl["gears"][3]
robot.write_joint_state_to_sim(q, torch.zeros_like(q))
err = _control_error(env, **ctl)
assert err[:, [0, 2]].abs().max() < 1e-5 and (err[:, [1, 3]] == 0).all(), err[0]
q[:, jid["gas_pedal"]] = 0
robot.write_joint_state_to_sim(q, torch.zeros_like(q))
assert torch.allclose(_control_error(env, **ctl)[:, 2], torch.tensor(0.5, device=env.device)), "gas error"

# steering targets: steps of at most frac from the current angle; frac grows once tracking is good
sw = robot.joint_names.index("steering")
st["cmd"][:] = 0
st["cmd"][:, :2], st["mode"][:] = ELEMENTS.index("steering_wheel"), MOVE
q[:, sw] = 0.5
robot.write_joint_state_to_sim(q, torch.zeros_like(q))
ids, mc = torch.arange(env.num_envs, device=env.device), (0.1, 0.05)
st.pop("frac", None), st.pop("err_ema", None)
sample_values(env, ids, mc, len(ctl["gears"]))
assert torch.equal(st["value"][:, 0], st["value"][:, 1]), "both hands need the same wheel target"
env.episode_length_buf[:] = 1000          # past the settling time
assert ((st["value"][:, 0] * ctl["full"][0] - 0.5).abs() <= 0.1 * ctl["full"][0] + 1e-5).all(), "step from current angle"
for _ in range(300):                      # tracking perfectly: wheel at every new target
    q[:, sw] = st["value"][:, 0] * ctl["full"][0]
    robot.write_joint_state_to_sim(q, torch.zeros_like(q))
    resample_value(env, ids, mc, len(ctl["gears"]))
assert st["frac"] > 0.1, st["frac"]
print("steering step range after perfect tracking:", st["frac"])
st.pop("frac"), st.pop("err_ema")
assert float(move_progress(env, **ctl).abs().max()) == 0.0         # first call: no previous error
q[:, sw] = 0.0
robot.write_joint_state_to_sim(q, torch.zeros_like(q))
tgt = st["value"][:, 0] * ctl["full"][0]
q[:, sw] = 0.5 * tgt                                                 # halfway towards the target
robot.write_joint_state_to_sim(q, torch.zeros_like(q))
st["prev_err"] = _control_error(env, **ctl) + 0.5 * tgt.abs()[:, None] / ctl["full"][0] * (st["cmd"] > 0)
p = move_progress(env, **ctl)            # positive where the hand touches the wheel, never negative
assert (p >= 0).all(), p
env.reset()

for _ in range(30):
    obs, rew, term, trunc, extras = env.step(2 * torch.rand(env.num_envs, env.action_manager.total_action_dim,
                                                             device=env.device) - 1)
assert all(torch.isfinite(v).all() for v in obs.values()), "non-finite observation"
assert not (_palm_touch(env) & ~_limb_scores(env)[0]).any(), "palm contact must be a limb contact"
g = _rim_grip(env)
# start in the grip pose: after a reset with grip_prob 1 a hand on the wheel scores a (near) full grip
_p = env.event_manager.get_term_cfg("reset_seated").params
_old = _p["grip_prob"]; _p["grip_prob"] = 1.0
env.reset(); env.sim.forward(); env.scene.update(env.physics_dt)
_on = _state(env)["cmd"][:, :2] == ELEMENTS.index("steering_wheel")
_g0 = _rim_grip(env)[:, :2][_on]
print("grip right after a reset in the grip pose: mean", round(float(_g0.mean()), 2), "min", round(float(_g0.min()), 2), "n", int(_on.sum()))
assert _g0.mean() > 0.8, _g0
_p["grip_prob"] = _old
g = _rim_grip(env)
assert ((g >= 0) & (g <= 1)).all() and (g[:, [LIMBS.index("right_foot"), LIMBS.index("left_foot")]] == 0).all(), g
both = (_state(env)["cmd"][:, [0, 1]] == ELEMENTS.index("steering_wheel")).all(-1)   # hands share the weaker grip
mt = _move_touch(env)[:, :, 0]
assert torch.equal(mt[both, 0], mt[both, 1]) and (mt[both, 0] <= g[both][:, :2].max(-1).values).all()
geo = _geo(env)
tp = _target_points(env, _effectors(env, geo["asset_cfg"]), geo["site_cfg"], geo["rim_axis"], geo["rim_radius"], geo["rim_side"])
centre = env.scene["driver"].data.site_pos_w[:, geo["site_cfg"].site_ids[0]]
from myo_core.task.driver_touch.driver_touch_task_component import HAND_UP
import math
lat = (tp[both, LIMBS.index("left_hand")] - tp[both, LIMBS.index("right_hand")]).norm(dim=-1)
assert torch.allclose(lat, torch.full_like(lat, 2 * geo["rim_radius"] * math.cos(HAND_UP / geo["rim_radius"])), atol=1e-4), lat
assert (tp[both, :2, 2] > centre[both, None, 2]).all()                  # both targets above 9 / 3 o'clock
assert torch.allclose((tp[both, :2] - centre[both, None]).norm(dim=-1), torch.full((int(both.sum()), 2), geo["rim_radius"], device=centre.device), atol=1e-4)
fw = _state(env)["fmax_w"]                 # effort weights: one per actuated tendon, median 1
assert (fw > 0).sum() == env.action_manager.total_action_dim and abs(float(fw[fw > 0].median()) - 1) < 0.05, fw
terms = {n: float(env.reward_manager._step_reward[:, i].mean()) for i, n in enumerate(env.reward_manager.active_terms)}
print("reward terms (mean, last step):", {k: round(v, 4) for k, v in terms.items()})

wrapped = RslRlVecEnvWrapper(env, clip_actions=None)
runner = MjlabOnPolicyRunner(wrapped, asdict(load_rl_cfg("MyoUser")), log_dir=None, device="cuda:0")
assert isinstance(runner.alg.actor, FiLMModel) and isinstance(runner.alg.critic, FiLMModel), type(runner.alg.actor)
runner.learn(num_learning_iterations=1)
print("ok: actor", runner.alg.actor.obs_dim, "obs ->", env.action_manager.total_action_dim, "muscles")
