"""Stage 1 of the driving curriculum: conditioned touching/grasping of the car's controls.

Condition (obs group "condition"): one slot per limb (LIMBS), each
  [one-hot ELEMENTS | one-hot MODES | value]. Stage 1: mode "touch", value 0. Stage 2
  (move_prob > 0): mode "move" asks to bring the element to `value` (see the config).
The car is fixed; control positions are constant in the world, so the condition alone
tells the policy where to go. Per-episode task state lives in env.metadata["driver_cmd"].
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np
import torch

from mjlab.actuator import XmlActuatorCfg
from mjlab.actuator.actuator import TransmissionType
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import Entity
from mjlab.envs.mdp import terminations as mdp_terminations
from mjlab.managers import EventTermCfg, MetricsTermCfg, RewardTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.utils.lab_api.math import quat_apply
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.viewer.viewer_config import ViewerConfig

import myo_core.common as myo
from myo_core.rl import FiLMModelCfg
from ..school_finger.school_finger_task_component import joint_couplings
from ..task_registry import myo_register_task
from .driver_touch_task_config import ELEMENTS, LIMBS, MODES, TEACHERS, DriverTouchTaskConfig

ENTITY = "driver"
CAR_JOINTS = ("steering", "clutch_pedal", "brake_pedal", "gas_pedal", "shifter_select", "shifter_gear", "handbrake")
VISUAL_ONLY = ("car_interior_ref", "car_driver_seat")

_HAND = ("firstmc", "proximal_thumb", "distal_thumb", "secondmc", "thirdmc", "fourthmc", "fifthmc",
         *(f"{p}ph{i}" for i in (2, 3, 4, 5) for p in ("prox", "mid", "dist")))
# grasp = fraction of these groups touching the target
_GRASP_GROUPS = {
    "palm": ("secondmc", "thirdmc", "fourthmc", "fifthmc"),
    "thumb": ("firstmc", "proximal_thumb", "distal_thumb"),
    **{f"finger{i}": (f"proxph{i}", f"midph{i}", f"distph{i}") for i in (2, 3, 4, 5)},
}
LIMB_BODIES = {
    "right_hand": _HAND,
    "left_hand": tuple(b + "_l" for b in _HAND),
    "right_foot": ("calcn_r", "toes_r"),
    "left_foot": ("calcn_l", "toes_l"),
}
# effector point = mean of these bodies' origins (palm: CMC3 + MCP3, foot: MTP = ball of foot)
LIMB_EFFECTOR = {
    "right_hand": ("thirdmc", "proxph3"),
    "left_hand": ("thirdmc_l", "proxph3_l"),
    "right_foot": ("toes_r",),
    "left_foot": ("toes_l",),
}
HAND_UP = 0.035     # m along the rim above 9 / 3 o'clock: the thumb passes through the wheel above the spoke
PRIMARY = tuple(b for limb in LIMBS for b in LIMB_BODIES[limb])
TARGET_ELEMENTS = ELEMENTS[1:]
SLOT = len(ELEMENTS) + len(MODES) + 1
MOVE = MODES.index("move")
# joint that "value" drives, per TARGET_ELEMENT (shifter: select; its gear joint is appended last)
ELEMENT_JOINT = {"steering_wheel": "steering", "shifter": "shifter_select", "handbrake": "handbrake",
                 "clutch_pedal": "clutch_pedal", "brake_pedal": "brake_pedal", "gas_pedal": "gas_pedal"}


# ----------------------------------------------------------------------------- task state
def _state(env: ManagerBasedRlEnv) -> dict:
    st = env.metadata.get("driver_cmd")
    if st is None:
        z = torch.zeros(env.num_envs, len(LIMBS), dtype=torch.long, device=env.device)
        st = {"cmd": z, "mode": z.clone(), "value": torch.zeros_like(z, dtype=torch.float)}
        env.metadata["driver_cmd"] = st
    return st


def active_cap(env: ManagerBasedRlEnv, max_active: int, curriculum: tuple[int, ...]) -> int:
    """Curriculum: 1 active limb, +1 at each step count in `curriculum`, at most max_active."""
    return min(max_active, 1 + sum(env.common_step_counter >= s for s in curriculum))


def move_frac(env: ManagerBasedRlEnv, min_frac: float, step: float) -> float:
    """Max target step (travel fraction); grows by `step` whenever tracking is good (resample_value).
    ponytail: not checkpointed, a resumed run climbs again from min_frac (fast if it can track)."""
    return _state(env).setdefault("frac", min_frac)


def _ctl(env: ManagerBasedRlEnv) -> dict | None:
    """Resolved control-error params (car_cfg, full, gears, gate), shared with the move reward."""
    rm = getattr(env, "reward_manager", None)
    if rm is None:
        return None
    return {k: v for k, v in rm.get_term_cfg("move").params.items() if k != "sigma"}


def sample_values(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, move_curriculum: tuple,
                  n_gears: int) -> None:
    """New target value for every "move" limb (element unchanged): a step of at most move_frac
    from where the element is now (after the grasp: wherever the hanging arm left the wheel), so
    targets stay reachable; the value itself is absolute. Shifter: gears unlock with move_frac."""
    st = _state(env)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    frac = move_frac(env, *move_curriculum)
    cmd = st["cmd"][env_ids]
    steer = cmd == ELEMENTS.index("steering_wheel")
    cur = torch.zeros(cmd.shape, device=env.device)
    ctl = _ctl(env)
    if ctl is not None:
        c = ctl["car_cfg"]
        q = env.scene[c.name].data.joint_pos[env_ids][:, c.joint_ids][:, :-1] / torch.tensor(ctl["full"], device=env.device)
        cur = q.gather(1, cmd.clamp_min(1) - 1)
    u = torch.rand(cmd.shape, device=env.device)
    u = torch.where(steer, u[:, :1].expand_as(u), u)     # both hands on the wheel: one target
    v = (cur + (2 * u - 1) * frac).clamp(-1.0, 1.0)
    v = torch.where(steer, v, v.clamp_min(0.0))
    top = max(1, round(frac * (n_gears - 1)))            # gears unlock in table order
    gear = torch.randint(0, top + 1, cmd.shape, device=env.device) / (n_gears - 1)
    v = torch.where(cmd == ELEMENTS.index("shifter"), gear, v)
    st["value"][env_ids] = v * (st["mode"][env_ids] == MOVE)


def resample_value(env: ManagerBasedRlEnv, env_ids: torch.Tensor, move_curriculum: tuple, n_gears: int) -> None:
    """Interval event: score the ending targets, widen the step range once the running error is
    below a quarter of what standing still gives (mean step = frac / 2), then draw new targets."""
    st = _state(env)
    frac = move_frac(env, *move_curriculum)
    settled = env.episode_length_buf[env_ids] * env.step_dt > 2.5    # grasp done, arm has dropped
    mask = _move_mask(env)[env_ids] * settled[:, None]
    if mask.sum() > 0:
        err = float((_control_error(env, **_ctl(env))[env_ids] * mask).sum() / mask.sum())
        st["err_ema"] = 0.98 * st.get("err_ema", frac / 2) + 0.02 * err
        if frac < 1.0 and st["err_ema"] < min(0.1, frac / 4):
            st["frac"] = min(1.0, frac + move_curriculum[1])
            st["err_ema"] = st["frac"] / 2
    sample_values(env, env_ids, move_curriculum, n_gears)


def sample_commands(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, allowed: list[list[bool]],
                    max_active: int, curriculum: tuple[int, ...] = (), move_prob: float = 0.0,
                    move_curriculum: tuple = (1.0, 0.0), n_gears: int = 2) -> None:
    """For each env: pick 1..cap limbs, give each a random allowed element (mode "move" with
    probability move_prob, plus a target value), others "none"."""
    st = _state(env)
    max_active = active_cap(env, max_active, curriculum)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n, L = len(env_ids), len(LIMBS)
    allow = torch.tensor(allowed, dtype=torch.bool, device=env.device)          # [L, E]
    can = allow[:, 1:].any(-1)                                                 # limbs with any target
    k = torch.randint(1, max_active + 1, (n,), device=env.device)
    score = torch.rand(n, L, device=env.device).masked_fill(~can, -1.0)
    rank = score.argsort(dim=-1, descending=True).argsort(dim=-1)              # 0 = picked first
    active = (rank < k[:, None]) & can
    elem = 1 + (torch.rand(n, L, len(ELEMENTS) - 1, device=env.device) * allow[:, 1:]).argmax(-1)  # never "none"
    st["cmd"][env_ids] = torch.where(active, elem, torch.zeros_like(elem))
    st["mode"][env_ids] = (active & (torch.rand(n, L, device=env.device) < move_prob)).long() * MOVE
    sample_values(env, env_ids, move_curriculum, n_gears)


def reset_seated(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, asset_cfg: SceneEntityCfg,
                 dependent_cfg: SceneEntityCfg, car_cfg: SceneEntityCfg, key_ind: list[float],
                 couplings: list[tuple], noise: float, grip: dict | None = None, grip_prob: float = 0.0,
                 **cmd) -> None:
    """Draw new commands; seated keyframe + uniform noise on body joints (couplings kept
    consistent), controls in their rest position, zero velocity. With probability grip_prob a
    hand commanded to the steering wheel starts in the grip pose instead (grip: limb ->
    (indices into the body joints, angles), from grip_pose.py): the policy meets the full grip
    reward from the first step and only has to learn to keep and to reach it."""
    asset: Entity = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    lim = asset.data.soft_joint_pos_limits[env_ids][:, asset_cfg.joint_ids]
    q0 = torch.tensor(key_ind, device=env.device).expand(len(env_ids), -1)
    q_ind = (q0 + noise * (2 * torch.rand_like(q0) - 1)).clamp(lim[..., 0], lim[..., 1])
    sample_commands(env, env_ids, **cmd)
    for limb, (idx, val) in (grip or {}).items():
        on = (_state(env)["cmd"][env_ids, LIMBS.index(limb)] == ELEMENTS.index("steering_wheel"))             & (torch.rand(len(env_ids), device=env.device) < grip_prob)
        q_ind[:, idx] = torch.where(on[:, None], torch.tensor(val, device=env.device), q_ind[:, idx])
    q_dep = torch.stack([dq0 + sum(c * (q_ind[:, i] - iq0) ** k for k, c in enumerate(cs))
                         for _, i, cs, dq0, iq0 in couplings], dim=1)
    q_car = torch.zeros(len(env_ids), len(car_cfg.joint_ids), device=env.device)
    q = torch.cat([q_ind, q_dep, q_car], dim=1)
    ids = list(asset_cfg.joint_ids) + list(dependent_cfg.joint_ids) + list(car_cfg.joint_ids)
    asset.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids,
                                   joint_ids=torch.tensor(ids, device=env.device))


# ----------------------------------------------------------------------------- geometry
def _effectors(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """[B, L, 3] effector points; asset_cfg.body_ids = concatenated LIMB_EFFECTOR bodies."""
    pos = env.scene[asset_cfg.name].data.body_link_pos_w[:, asset_cfg.body_ids]
    out, i = [], 0
    for limb in LIMBS:
        n = len(LIMB_EFFECTOR[limb])
        out.append(pos[:, i:i + n].mean(1))
        i += n
    return torch.stack(out, 1)


def _rim_side(env, site_cfg: SceneEntityCfg, rim_side) -> torch.Tensor:
    """[B, 3] 9 o'clock direction of the wheel (driver's left at angle 0), turning with it."""
    q = env.scene[site_cfg.name].data.site_quat_w[:, site_cfg.site_ids[0]]
    return quat_apply(q, torch.tensor(rim_side, device=env.device).expand(q.shape[0], 3))


def _target_points(env, eff: torch.Tensor, site_cfg: SceneEntityCfg, rim_axis, rim_radius, rim_side) -> torch.Tensor:
    """[B, L, 3] commanded grip point per limb (rim: left hand HAND_UP above 9 o'clock, right hand above 3 o'clock,
    turning with the wheel; feet: closest rim point)."""
    sites = env.scene[site_cfg.name].data.site_pos_w[:, site_cfg.site_ids]   # [B, 6, 3] in TARGET_ELEMENTS order
    centre = sites[:, :1]
    axis = torch.tensor(rim_axis, device=env.device)
    rel = eff - centre
    radial = rel - (rel @ axis)[..., None] * axis
    rim = centre + rim_radius * radial / radial.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    side = _rim_side(env, site_cfg, rim_side)
    up = torch.linalg.cross(side, axis.expand_as(side))           # rim tangent at 9 o'clock, upward at angle 0
    ang = HAND_UP / rim_radius
    rim = rim.clone()
    rim[:, LIMBS.index("left_hand")] = centre[:, 0] + rim_radius * (math.cos(ang) * side + math.sin(ang) * up)
    rim[:, LIMBS.index("right_hand")] = centre[:, 0] + rim_radius * (-math.cos(ang) * side + math.sin(ang) * up)
    pts = torch.cat([rim[:, :, None], sites[:, None, 1:].expand(-1, len(LIMBS), -1, -1)], 2)  # [B, L, 6, 3]
    cmd = _state(env)["cmd"].clamp_min(1) - 1
    return pts.gather(2, cmd[..., None, None].expand(-1, -1, 1, 3)).squeeze(2)


def _distance(env, asset_cfg, site_cfg, rim_axis, rim_radius, rim_side) -> torch.Tensor:
    eff = _effectors(env, asset_cfg)
    return (_target_points(env, eff, site_cfg, rim_axis, rim_radius, rim_side) - eff).norm(dim=-1)   # [B, L]


def _geo(env) -> dict:
    p = env.reward_manager.get_term_cfg("reach").params
    return {k: p[k] for k in ("asset_cfg", "site_cfg", "rim_axis", "rim_radius", "rim_side")}


def _closure(phi: torch.Tensor, found: torch.Tensor) -> torch.Tensor:
    """[B] how well points at angles phi [B, N] (where found) surround a circle: 1 when the
    largest angular gap is <= 180 deg (form closure), linear to 0 for a single point."""
    p = phi.masked_fill(~found, torch.inf).sort(-1).values
    n = found.sum(-1)
    inner = torch.arange(phi.shape[-1] - 1, device=phi.device) < (n - 1)[:, None]
    gaps = torch.where(inner, p.diff(dim=-1), 0.0)
    last = p.gather(-1, (n - 1).clamp_min(0)[:, None]).squeeze(-1)
    gap = torch.maximum(gaps.amax(-1), p[:, 0] + 2 * torch.pi - last)
    gap = torch.where(n >= 2, gap, 2 * torch.pi)
    return ((2 * torch.pi - gap) / torch.pi).clamp(0, 1)


_GROUP_IDX = {k: [_HAND.index(b) for b in v] for k, v in _GRASP_GROUPS.items()}   # in a hand's body slice


def _power_grip(phi: torch.Tensor, found: torch.Tensor) -> torch.Tensor:
    """[B] power grip of one hand around the tube from contact angles phi / found [B, 19] (_HAND
    order). phi: 0 = outer edge, +90 deg = driver-side face, 180 = inner edge, -90 = back.
    The grip of a driver at 9 / 3 o'clock, with a direction:
      palm on the outer front (1 for contacts at 0..90 deg, 0 from 60 deg beyond; mean),
      fingers 2-5 go round the OUTER edge to the back (reach from 45 deg in the -phi direction:
        45 deg -> 0, >= 135 deg, i.e. the back, -> 1; contacts on the inner front do not count),
      thumb over the front to the inner edge (1 at 120..210 deg, 0 from 60 deg beyond): the other half,
      contacts surround the tube (_closure).
    Earlier versions without the direction rewarded a hand lying on the front with the fingers
    poking through the wheel; pinching the rim between fingers (no palm) scores 0."""
    def wrap(x):
        return torch.remainder(x + torch.pi, 2 * torch.pi) - torch.pi

    def band(x, centre):          # 1 within 45 deg of centre, linearly 0 at 105 deg
        return ((torch.deg2rad(torch.tensor(105.0)) - wrap(x - centre).abs()) / (torch.pi / 3)).clamp(0, 1)

    pi, ti = _GROUP_IDX["palm"], _GROUP_IDX["thumb"]
    pf = found[:, pi]
    face = (band(phi[:, pi], torch.pi / 4) * pf).sum(-1) / pf.sum(-1).clamp_min(1)
    fingers = []
    for k in (2, 3, 4, 5):
        fi = _GROUP_IDX[f"finger{k}"]
        r = torch.remainder(torch.pi / 4 - phi[:, fi], 2 * torch.pi)          # round the outer edge
        reach = (r * (found[:, fi] & (r <= torch.deg2rad(torch.tensor(230.0))))).amax(-1)
        fingers.append(((reach - torch.pi / 4) / (torch.pi / 2)).clamp(0, 1))
    thumb = (band(phi[:, ti], 11 * torch.pi / 12) * found[:, ti]).amax(-1)
    return pf.any(-1) * face * torch.stack(fingers, -1).mean(-1) * _closure(phi, found) * (0.5 + 0.5 * thumb)


def _outside(phi_k: torch.Tensor) -> torch.Tensor:
    """Knuckles (effector point) at angle phi_k round the tube: 1 outside the rim (-45..45 deg),
    linearly 0 at +-105 deg (over the front / behind). Contact angles alone cannot tell a hand that
    wraps the rim from outside from one lying on the front with the fingers through the wheel."""
    off = (torch.remainder(phi_k + torch.pi, 2 * torch.pi) - torch.pi).abs()
    return ((torch.deg2rad(torch.tensor(105.0)) - off) / (torch.pi / 3)).clamp(0, 1)


def _rim_grip(env) -> torch.Tensor:
    """[B, L] steering grip quality per hand (feet 0): _power_grip x own half of the wheel.
    Contact points are projected into the rim's cross-section (plane of the wheel axis and the
    radial direction) and measured as angles around the tube.
    Own half: left hand on the 9 o'clock half, right hand on the 3 o'clock half."""
    g, st = _geo(env), _state(env)
    _segment_contacts(env)                                    # resolves primary_idx
    sens = env.scene["touch_steering_wheel"].data
    found = sens.found[:, st["primary_idx"]] > 0
    pos = sens.pos[:, st["primary_idx"]]
    centre = env.scene[g["site_cfg"].name].data.site_pos_w[:, g["site_cfg"].site_ids[0]][:, None]
    axis = torch.tensor(g["rim_axis"], device=env.device)
    rel = pos - centre
    h = rel @ axis
    r = (rel - h[..., None] * axis).norm(dim=-1)
    phi = torch.atan2(h, r - g["rim_radius"])                  # angle around the tube
    side = _rim_side(env, g["site_cfg"], g["rim_side"])
    eff = _effectors(env, g["asset_cfg"])
    out = torch.zeros(env.num_envs, len(LIMBS), device=env.device)
    rel_k = eff - centre
    h_k = rel_k @ axis
    phi_k = torch.atan2(h_k, (rel_k - h_k[..., None] * axis).norm(dim=-1) - g["rim_radius"])   # knuckles round the tube
    i = 0
    for L, limb in enumerate(LIMBS):
        n_b = len(LIMB_BODIES[limb])
        if limb.endswith("hand"):
            wrap = _power_grip(phi[:, i:i + n_b], found[:, i:i + n_b])
            sign = 1.0 if limb == "left_hand" else -1.0
            own = (((eff[:, L] - centre[:, 0]) * side).sum(-1) * sign > 0).float()
            out[:, L] = wrap * own * _outside(phi_k[:, L])
        i += n_b
    return out


def _control_error(env, car_cfg: SceneEntityCfg, full: list[float], gears: list[list[float]],
                   gate: float) -> torch.Tensor:
    """[B, L] distance of the commanded element from its target value, in travel fractions
    (shifter: rad / gate to the gear's (select, gear) position); 0 for idle limbs."""
    st = _state(env)
    q = env.scene[car_cfg.name].data.joint_pos[:, car_cfg.joint_ids]   # ELEMENT_JOINT order + shifter_gear
    full_t = torch.tensor(full, device=env.device)
    err = (q[:, None, :-1] - st["value"][..., None] * full_t).abs() / full_t.abs()   # [B, L, E-1]
    g = torch.tensor(gears, device=env.device)
    i = TARGET_ELEMENTS.index("shifter")
    tgt = g[(st["value"] * (len(g) - 1)).round().long().clamp(0, len(g) - 1)]          # [B, L, 2]
    err[..., i] = (q[:, None, [i, -1]] - tgt).norm(dim=-1) / gate
    return _of_target(err, st["cmd"])


def _segment_contacts(env) -> torch.Tensor:
    """[B, E-1, len(PRIMARY)] bool: primary body touches element (sensor per element)."""
    st = _state(env)
    if "primary_idx" not in st:   # sensor primary order -> PRIMARY order, resolved once
        names = [n.split("/")[-1] for n in env.scene["touch_steering_wheel"].primary_names]
        st["primary_idx"] = torch.tensor([names.index(b) for b in PRIMARY], device=env.device)
    found = torch.stack([env.scene[f"touch_{e}"].data.found for e in TARGET_ELEMENTS], 1)
    return found[..., st["primary_idx"]] > 0


def _limb_scores(env) -> tuple[torch.Tensor, torch.Tensor]:
    """touch [B, L, E-1] (limb touches element) and grasp [B, L, E-1] (group fraction; feet = touch)."""
    seg = _segment_contacts(env)
    touch, grasp, i = [], [], 0
    for limb in LIMBS:
        bodies = LIMB_BODIES[limb]
        s = seg[..., i:i + len(bodies)]
        touch.append(s.any(-1))
        if limb.endswith("hand"):
            sfx = "_l" if limb == "left_hand" else ""
            groups = [s[..., [bodies.index(b + sfx) for b in g]].any(-1) for g in _GRASP_GROUPS.values()]
            grasp.append(torch.stack(groups, -1).float().mean(-1))
        else:
            grasp.append(s.any(-1).float())
        i += len(bodies)
    return torch.stack(touch, 1), torch.stack(grasp, 1)


def _palm_touch(env) -> torch.Tensor:
    """[B, L, E-1]: hands: the palm (metacarpals) touches the element; feet: any contact.
    Move credit needs it: steer with a grip or a flat hand, not by pushing with the fingers."""
    seg = _segment_contacts(env)
    out, i = [], 0
    for limb in LIMBS:
        bodies = LIMB_BODIES[limb]
        s = seg[..., i:i + len(bodies)]
        if limb.endswith("hand"):
            sfx = "_l" if limb == "left_hand" else ""
            s = s[..., [bodies.index(b + sfx) for b in _GRASP_GROUPS["palm"]]]
        out.append(s.any(-1))
        i += len(bodies)
    return torch.stack(out, 1)


def _move_touch(env) -> torch.Tensor:
    """[B, L, E-1] move credit gate: other elements: _palm_touch; steering wheel: _rim_grip of
    the weaker hand among those on the wheel (else the right hand steers alone)."""
    gate = _palm_touch(env).float()
    g = _rim_grip(env)
    H = [LIMBS.index("right_hand"), LIMBS.index("left_hand")]
    on = _state(env)["cmd"][:, H] == ELEMENTS.index("steering_wheel")
    weak = g[:, H].masked_fill(~on, torch.inf).amin(-1, keepdim=True)
    g[:, H] = torch.where(on, weak, g[:, H])
    gate[..., TARGET_ELEMENTS.index("steering_wheel")] = g
    return gate


def _of_target(x: torch.Tensor, cmd: torch.Tensor) -> torch.Tensor:
    """Select element (cmd-1) per limb from [B, L, E-1]; 0 where cmd is none."""
    v = x.float().gather(2, (cmd.clamp_min(1) - 1)[..., None]).squeeze(2)
    return v * (cmd > 0)


def _mean_active(v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (v * mask).sum(-1) / mask.sum(-1).clamp_min(1)


# ----------------------------------------------------------------------------- observations
def condition_obs(env: ManagerBasedRlEnv) -> torch.Tensor:
    cmd = _state(env)["cmd"]
    onehot = torch.nn.functional.one_hot(cmd, len(ELEMENTS)).float()
    mode = torch.nn.functional.one_hot(_state(env)["mode"], len(MODES)).float()
    return torch.cat([onehot, mode, _state(env)["value"][..., None]], -1).flatten(1)


def touch_obs(env: ManagerBasedRlEnv) -> torch.Tensor:
    """log(1 + |net contact force|) per hand segment / foot body, any contact partner."""
    f = env.scene["touch_any"].data.force          # [B, P, 3]
    return torch.log1p(f.norm(dim=-1))


def distance_obs(env, asset_cfg, site_cfg, rim_axis, rim_radius, rim_side) -> torch.Tensor:
    return _distance(env, asset_cfg, site_cfg, rim_axis, rim_radius, rim_side) * (_state(env)["cmd"] > 0)


def target_contact_obs(env) -> torch.Tensor:
    _, grasp = _limb_scores(env)
    return _of_target(grasp, _state(env)["cmd"])


# ----------------------------------------------------------------------------- rewards
def reach_reward(env, asset_cfg, site_cfg, rim_axis, rim_radius, rim_side, sigma) -> torch.Tensor:
    cmd = _state(env)["cmd"]
    d = _distance(env, asset_cfg, site_cfg, rim_axis, rim_radius, rim_side)
    return _mean_active(torch.exp(-d / sigma), (cmd > 0).float())


def contact_reward(env) -> torch.Tensor:
    cmd = _state(env)["cmd"]
    touch, _ = _limb_scores(env)
    return _mean_active(_of_target(touch, cmd), (cmd > 0).float())


def grasp_reward(env) -> torch.Tensor:
    cmd = _state(env)["cmd"]
    _, grasp = _limb_scores(env)
    hands = torch.tensor([l.endswith("hand") for l in LIMBS], device=env.device)
    return _mean_active(_of_target(grasp, cmd), ((cmd > 0) & hands).float())


def wrap_reward(env) -> torch.Tensor:
    """Mean over hands commanded to the wheel: _rim_grip (form closure on the own half)."""
    on_wheel = _state(env)["cmd"] == ELEMENTS.index("steering_wheel")
    return _mean_active(_rim_grip(env), on_wheel.float())


def elbow_extension(env, asset_cfg: SceneEntityCfg, min_flex: float) -> torch.Tensor:
    """Sum over both elbows of flexion missing to min_flex (rad): no locked, straight arms."""
    q = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
    return (min_flex - q).clamp_min(0).sum(-1)


def grip_force(env, free: float) -> torch.Tensor:
    """Sum over both hands of contact force (N, sum over the hand's bones, any partner) above
    `free`, capped at 300 N per hand: no crushing the wheel."""
    _segment_contacts(env)                                    # resolves primary_idx
    f = env.scene["touch_any"].data.force[:, _state(env)["primary_idx"]].norm(dim=-1)
    n = len(_HAND)                                            # PRIMARY starts with the two hands
    return (f[:, :2 * n].reshape(-1, 2, n).sum(-1) - free).clamp(0, 300).sum(-1)


def _move_mask(env) -> torch.Tensor:
    st = _state(env)
    return ((st["cmd"] > 0) & (st["mode"] == MOVE)).float()


def move_reward(env, sigma, **ctl) -> torch.Tensor:
    """Tracking only counts while gripping (_move_touch)."""
    touch = _move_touch(env)
    track = torch.exp(-_control_error(env, **ctl) / sigma) * _of_target(touch, _state(env)["cmd"])
    return _mean_active(track, _move_mask(env))


def move_progress(env, **ctl) -> torch.Tensor:
    """Potential shaping on -err: error reduction per second while touching (sums to the total
    reduction, so the optimum is unchanged; gives the turning direction every step). 0 on the
    step a target changes or an episode starts."""
    st = _state(env)
    err = _control_error(env, **ctl)
    prev, prev_v = st.get("prev_err"), st.get("prev_value")
    st["prev_err"], st["prev_value"] = err.clone(), st["value"].clone()
    if prev is None:
        return torch.zeros(env.num_envs, device=env.device)
    touch = _move_touch(env)
    same = (st["value"] == prev_v) & (env.episode_length_buf > 1)[:, None]
    r = ((prev - err) / env.step_dt).clamp(-5.0, 5.0) * same * _of_target(touch, st["cmd"])
    return _mean_active(r, _move_mask(env))


def move_error(env, **ctl) -> torch.Tensor:
    return _mean_active(_control_error(env, **ctl), _move_mask(env))


def wrong_contact_penalty(env, include_idle: bool) -> torch.Tensor:
    """Number of (limb, element) contacts with elements other than the limb's target."""
    cmd = _state(env)["cmd"]
    touch, _ = _limb_scores(env)
    wrong = touch.float()
    wrong = wrong - wrong * torch.nn.functional.one_hot(cmd.clamp_min(1) - 1, len(TARGET_ELEMENTS)) * (cmd > 0)[..., None]
    limbs = torch.ones_like(cmd, dtype=torch.bool) if include_idle else cmd > 0
    return (wrong.sum(-1) * limbs).sum(-1)


def nonfinite_obs(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Envs whose policy inputs are not finite. nan_detection only checks qpos/qvel/qacc/sensors;
    a NaN in act or the contact forces still reached the observation and aborted training."""
    terms = (myo.joint_qpos(env, asset_cfg), myo.joint_qvel(env, asset_cfg), myo.act(env, asset_cfg), touch_obs(env))
    return ~torch.stack([torch.isfinite(t).all(-1) for t in terms], -1).all(-1)


def effort(env, asset_cfg: SceneEntityCfg, fmax: dict, adapt: tuple) -> torch.Tensor:
    """Sum of squared excitations weighted by max isometric force / median (an arm muscle costs
    more than a finger flexor), times an adaptive scale: every `every` steps the scale grows
    by `rate` while the steering quality (EMA of the unweighted move reward = tracking x grip)
    is above `target` and shrinks otherwise, within [lo, hi]: effort is squeezed only as far
    as the task allows. adapt = (start, lo, hi, rate, target, every)."""
    st = _state(env)
    data = env.scene[asset_cfg.name].data
    if "fmax_w" not in st:
        names = env.scene[asset_cfg.name].tendon_names
        st["fmax_w"] = torch.tensor([fmax.get(n.split("/")[-1], 0.0) for n in names], device=env.device)
    start, lo, hi, rate, target, every = adapt
    scale = st.setdefault("effort_scale", start)
    if env.common_step_counter % every == 0 and env.reward_manager is not None:
        p = env.reward_manager.get_term_cfg("move").params
        q = float(move_reward(env, **p).mean()) if _move_mask(env).any() else None
        if q is not None:
            st["move_q"] = 0.9 * st.get("move_q", q) + 0.1 * q
            st["effort_scale"] = min(hi, max(lo, scale * (1 + rate if st["move_q"] > target else 1 - rate)))
    return scale * (data.tendon_effort_target.square() * st["fmax_w"]).sum(-1)


def effort_scale(env) -> torch.Tensor:
    return torch.full((env.num_envs,), float(_state(env).get("effort_scale", 0.0)), device=env.device)


def move_quality(env) -> torch.Tensor:
    return torch.full((env.num_envs,), float(_state(env).get("move_q", 0.0)), device=env.device)


@myo_register_task("driver_touch")
class DriverTouchTaskComponent(myo.MyoComponent):
    def __init__(self, cfg: DriverTouchTaskConfig):
        self.cfg = cfg
        spec = mujoco.MjSpec.from_file(cfg.model_path)
        if not cfg.visual_interior:
            for n in VISUAL_ONLY:
                spec.delete(spec.geom(n))
                spec.delete(spec.mesh(n))
        model = spec.compile()

        names = myo.myo_get_model_names(model)
        self.body_joints = [j for j in names.independent_joint_names if j not in CAR_JOINTS]
        self.couplings = joint_couplings(model, self.body_joints)
        key = model.key("seated").qpos
        self.key_ind = [float(key[model.joint(j).qposadr[0]]) for j in self.body_joints]
        pose = json.loads(Path(cfg.grip_pose).read_text()) if cfg.grip_reset_prob > 0 else {}
        self.grip = {limb: ([self.body_joints.index(j) for j in js], [pose[j] for j in js])
                     for limb, js in (("right_hand", [j for j in pose if not j.endswith("_l")]),
                                      ("left_hand", [j for j in pose if j.endswith("_l")])) if js}
        self.muscle_tendons = [model.tendon(model.actuator_trnid[i, 0]).name for i in range(model.nu)
                               if model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_TENDON]
        f = {model.tendon(model.actuator_trnid[i, 0]).name: float(model.actuator_gainprm[i, 2])
             for i in range(model.nu) if model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_TENDON}
        med = float(np.median(list(f.values())))
        self.fmax_w = {k: v / med for k, v in f.items()}        # max isometric force / median
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        self.rim_axis = data.site("steering_rim").xmat.reshape(3, 3)[:, 2].tolist()
        self.rim_radius = float(model.site("steering_rim").size[0])
        xmat = data.site("steering_rim").xmat.reshape(3, 3)
        left = np.array([0.0, 1.0, 0.0]) - xmat[1, 2] * xmat[:, 2]      # world +y (driver's left) in the rim plane
        self.rim_side = (xmat.T @ (left / np.linalg.norm(left))).tolist()   # in the rim site frame
        if cfg.teacher:
            cfg.limb_targets = TEACHERS[cfg.teacher]
        rng = {e: model.joint(j).range for e, j in ELEMENT_JOINT.items()}
        self.full = [cfg.steer_max if e == "steering_wheel" else 1.0 if e == "shifter"
                     else float(max(rng[e], key=abs)) for e in TARGET_ELEMENTS]   # position at value 1
        self.gears = [list(map(float, g)) for g in cfg.gears.values()]
        for limb, elems in cfg.limb_targets.items():
            bad = set(elems) - set(TARGET_ELEMENTS)
            if limb not in LIMBS or bad:
                raise ValueError(f"limb_targets: unknown limb '{limb}' or elements {bad}")
        self.allowed = [[e == "none" or e in cfg.limb_targets.get(limb, ()) for e in ELEMENTS] for limb in LIMBS]
        for k in list(spec.keys):   # read above; reset_seated sets every joint, mjlab adds its own key
            spec.delete(k)
        self.spec = myo.mjspec_to_string(spec, cfg.model_path)

    def modify_env_cfg(self, cfg: ManagerBasedRlEnvCfg, play: bool) -> None:
        c = self.cfg
        cfg.sim.mujoco.timestep = c.sim_timestep
        # mjlab's heuristic allows 64 contact candidates per env; two hands gripping the rim need
        # ~67 and the overflow silently drops contacts (seen in the first steering teacher).
        cfg.sim.nconmax = 96
        cfg.decimation = c.decimation
        cfg.episode_length_s = c.episode_length_s

        cfg.scene.entities[ENTITY] = EntityCfg(
            spec_fn=lambda: myo.mjspec_from_string(self.spec),
            articulation=EntityArticulationInfoCfg(actuators=(
                XmlActuatorCfg(target_names_expr=tuple(self.muscle_tendons),
                               transmission_type=TransmissionType.TENDON),
            )),
        )
        primary = ContactMatch(mode="body", pattern=tuple(f"^{b}$" for b in PRIMARY), entity=ENTITY)
        cfg.scene.sensors = (*cfg.scene.sensors,
            ContactSensorCfg(name="touch_any", primary=primary, fields=("found", "force"), reduce="netforce"),
            *(ContactSensorCfg(name=f"touch_{e}", primary=primary,
                               secondary=ContactMatch(mode="subtree", pattern=e, entity=ENTITY),
                               fields=("found", "pos"), reduce="none", num_slots=1) for e in TARGET_ELEMENTS))

        body = SceneEntityCfg(ENTITY, joint_names=self.body_joints, preserve_order=True)
        dependent = SceneEntityCfg(ENTITY, joint_names=[cp[0] for cp in self.couplings], preserve_order=True)
        car = SceneEntityCfg(ENTITY, joint_names=list(CAR_JOINTS), preserve_order=True)
        car_ctl = SceneEntityCfg(ENTITY, joint_names=[*ELEMENT_JOINT.values(), "shifter_gear"], preserve_order=True)
        ctl = {"car_cfg": car_ctl, "full": self.full, "gears": self.gears, "gate": c.shifter_gate}
        eff = SceneEntityCfg(ENTITY, body_names=[b for l in LIMBS for b in LIMB_EFFECTOR[l]], preserve_order=True)
        sites = SceneEntityCfg(ENTITY, site_names=["steering_rim", *(f"grip_{e}" for e in TARGET_ELEMENTS[1:])],
                               preserve_order=True)
        geo = {"asset_cfg": eff, "site_cfg": sites, "rim_axis": self.rim_axis, "rim_radius": self.rim_radius,
               "rim_side": self.rim_side}
        elbow = {"asset_cfg": SceneEntityCfg(ENTITY, joint_names=["elbow_flexion", "elbow_flexion_l"], preserve_order=True),
                 "min_flex": c.elbow_min_flex}

        cfg.observations.update({
            "agent_state": ObservationGroupCfg(terms={       # proprioception only
                "qpos": ObservationTermCfg(func=myo.joint_qpos, params={"asset_cfg": body}),
                "qvel": ObservationTermCfg(func=myo.joint_qvel, params={"asset_cfg": body}),
                "act": ObservationTermCfg(func=myo.act, params={"asset_cfg": body}),
                "touch": ObservationTermCfg(func=touch_obs),
            }),
            # control positions (wheel angle, pedal travel, ...): a driver feels them; needed to
            # track a target value, which arm pose alone (grip varies) did not give
            "controls": ObservationGroupCfg(terms={"q": ObservationTermCfg(func=myo.joint_qpos, params={"asset_cfg": car})}),
            "task_state": ObservationGroupCfg(terms={        # privileged, critic only
                "controls": ObservationTermCfg(func=myo.joint_qpos, params={"asset_cfg": car}),
                "distance": ObservationTermCfg(func=distance_obs, params=geo),
                "target_contact": ObservationTermCfg(func=target_contact_obs),
            }),
            "condition": ObservationGroupCfg(terms={"slots": ObservationTermCfg(func=condition_obs)}),
        })

        cfg.actions["muscles"] = myo.MyoMuscleActivationActionCfg(entity_name=ENTITY, actuator_names=self.muscle_tendons)

        w = c.reward_weights
        eff_p = {"asset_cfg": body, "fmax": self.fmax_w, "adapt": tuple(c.effort_adapt)}
        cfg.rewards.update({
            "reach": RewardTermCfg(func=reach_reward, params={**geo, "sigma": c.reach_sigma}, weight=w.get("reach", 0.0)),
            "reach_coarse": RewardTermCfg(func=reach_reward, params={**geo, "sigma": c.reach_coarse_sigma},
                                          weight=w.get("reach_coarse", 0.0)),
            "contact": RewardTermCfg(func=contact_reward, weight=w.get("contact", 0.0)),
            "grasp": RewardTermCfg(func=grasp_reward, weight=w.get("grasp", 0.0)),
            "wrong_contact": RewardTermCfg(func=wrong_contact_penalty, params={"include_idle": c.penalize_idle_contacts},
                                           weight=w.get("wrong_contact", 0.0)),
            "move": RewardTermCfg(func=move_reward, params={**ctl, "sigma": c.move_sigma}, weight=w.get("move", 0.0)),
            "move_coarse": RewardTermCfg(func=move_reward, params={**ctl, "sigma": c.move_coarse_sigma},
                                         weight=w.get("move_coarse", 0.0)),
            "move_progress": RewardTermCfg(func=move_progress, params=ctl, weight=w.get("move_progress", 0.0)),
            "effort": RewardTermCfg(func=effort, params=eff_p, weight=w.get("effort", 0.0)),
            "wrap": RewardTermCfg(func=wrap_reward, weight=w.get("wrap", 0.0)),
            "elbow_extension": RewardTermCfg(func=elbow_extension, params=elbow, weight=w.get("elbow_extension", 0.0)),
            "grip_force": RewardTermCfg(func=grip_force, params={"free": c.grip_force_free}, weight=w.get("grip_force", 0.0)),
        })
        unknown = set(w) - set(cfg.rewards)
        if unknown:
            raise ValueError(f"reward_weights: unknown terms {unknown}")

        cmd = {"allowed": self.allowed, "max_active": c.max_active_limbs,
               "curriculum": tuple(c.active_limbs_curriculum), "move_prob": c.move_prob,
               "move_curriculum": tuple(c.move_curriculum), "n_gears": len(self.gears)}
        cfg.events["reset_seated"] = EventTermCfg(
            func=reset_seated, mode="reset",
            params={"asset_cfg": body, "dependent_cfg": dependent, "car_cfg": car, "key_ind": self.key_ind,
                    "couplings": self.couplings, "noise": c.reset_noise, "grip": self.grip,
                    "grip_prob": c.grip_reset_prob, **cmd})
        cfg.events["resample_command"] = EventTermCfg(
            func=sample_commands, mode="interval", interval_range_s=c.command_resample_s, params=cmd)
        if c.move_prob > 0:
            cfg.events["resample_value"] = EventTermCfg(
                func=resample_value, mode="interval", interval_range_s=c.value_resample_s,
                params={"move_curriculum": tuple(c.move_curriculum), "n_gears": len(self.gears)})

        cmd_cap = {"max_active": c.max_active_limbs, "curriculum": tuple(c.active_limbs_curriculum)}
        cfg.terminations["time_out"] = TerminationTermCfg(func=mdp_terminations.time_out, time_out=True)
        # A rare physics blow-up in one of thousands of envs (strong co-contraction against
        # contacts) would otherwise put NaN into the batch and abort training: reset that env.
        cfg.terminations["nan"] = TerminationTermCfg(func=mdp_terminations.nan_detection)
        cfg.terminations["nan_obs"] = TerminationTermCfg(func=nonfinite_obs, params={"asset_cfg": body})

        cfg.metrics.update({
            "reach": MetricsTermCfg(func=reach_reward, params={**geo, "sigma": c.reach_sigma}),
            "contact": MetricsTermCfg(func=contact_reward),
            "grasp": MetricsTermCfg(func=grasp_reward),
            "wrap": MetricsTermCfg(func=wrap_reward),
            "elbow_extension": MetricsTermCfg(func=elbow_extension, params=elbow),
            "grip_force": MetricsTermCfg(func=grip_force, params={"free": c.grip_force_free}),
            "effort_scale": MetricsTermCfg(func=effort_scale),
            "move_quality": MetricsTermCfg(func=move_quality),
            "move": MetricsTermCfg(func=move_reward, params={**ctl, "sigma": c.move_sigma}),
            "move_error": MetricsTermCfg(func=move_error, params=ctl),
            "move_frac": MetricsTermCfg(func=lambda env, mc: torch.full(
                (env.num_envs,), move_frac(env, *mc), device=env.device), params={"mc": tuple(c.move_curriculum)}),
            "active_limb_cap": MetricsTermCfg(func=lambda env, **kw: torch.full(
                (env.num_envs,), float(active_cap(env, **kw)), device=env.device), params=cmd_cap),
        })

        cfg.viewer = ViewerConfig(origin_type=ViewerConfig.OriginType.WORLD, lookat=(0.55, 0.0, 0.6),
                                  distance=1.75, elevation=-12.0, azimuth=215.0, width=1920, height=1080)

    def modify_rl_cfg(self, cfg: RslRlOnPolicyRunnerCfg) -> None:
        c = self.cfg
        if c.use_film:
            cfg.actor = FiLMModelCfg(**{**vars(cfg.actor), "class_name": FiLMModelCfg.class_name,
                                        "hidden_dims": tuple(c.actor_hidden_dims),
                                        "condition_hidden_dims": tuple(c.condition_hidden_dims)})
            cfg.critic = FiLMModelCfg(**{**vars(cfg.critic), "class_name": FiLMModelCfg.class_name,
                                         "hidden_dims": tuple(c.critic_hidden_dims),
                                         "condition_hidden_dims": tuple(c.condition_hidden_dims)})
        else:
            cfg.actor.hidden_dims, cfg.critic.hidden_dims = tuple(c.actor_hidden_dims), tuple(c.critic_hidden_dims)
        if c.action_distribution == "beta":
            cfg.actor.distribution_cfg = {"class_name": "myo_core.rl.beta_distribution:BetaDistribution",
                                          "init_concentration": c.beta_concentration}
        elif c.action_distribution != "gaussian":
            raise ValueError(f"action_distribution: {c.action_distribution!r}")
        cfg.obs_groups = {"actor": ("agent_state", "controls", "condition"),
                          "critic": ("agent_state", "task_state", "condition")}
