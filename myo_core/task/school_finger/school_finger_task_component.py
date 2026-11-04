from __future__ import annotations

import mujoco
import torch

from mjlab.entity import EntityCfg, EntityArticulationInfoCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import Entity
from mjlab.envs.mdp import terminations as mdp_terminations
from mjlab.managers import EventTermCfg, MetricsTermCfg, RewardTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.actuator import XmlActuatorCfg
from mjlab.actuator.actuator import TransmissionType
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.viewer.viewer_config import ViewerConfig

import myo_core.common as myo
from .school_finger_task_config import SchoolFingerTaskConfig
from ..task_registry import myo_register_task

_ENTITY_NAME = "school_finger_robot"


def fingertip_z(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.site_pos_w[:, asset_cfg.site_ids[0], 2]


def joint_couplings(model: mujoco.MjModel, independent: list[str]) -> list[tuple]:
    """(dependent joint, index into `independent`, poly coefs, dep qpos0, indep qpos0)
    for every joint equality: q_dep - q0_dep = sum_k c_k * (q_ind - q0_ind)^k."""
    out = []
    for i in range(model.neq):
        if model.eq_type[i] != mujoco.mjtEq.mjEQ_JOINT or model.eq_obj2id[i] < 0:
            continue
        dep, ind = model.joint(model.eq_obj1id[i]), model.joint(model.eq_obj2id[i])
        out.append((
            dep.name,
            independent.index(ind.name),
            model.eq_data[i, :5].tolist(),
            float(model.qpos0[dep.qposadr[0]]),
            float(model.qpos0[ind.qposadr[0]]),
        ))
    return out


def reset_joints_uniform(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    dependent_cfg: SceneEntityCfg,
    couplings: list[tuple],
) -> None:
    """Sample the independent joints uniformly inside their limits, at rest, and
    place the coupled shoulder-girdle joints consistently (no constraint snap)."""
    asset: Entity = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)

    limits = asset.data.soft_joint_pos_limits[env_ids][:, asset_cfg.joint_ids]
    u = torch.rand(limits.shape[:-1], device=env.device)
    q_ind = limits[..., 0] + u * (limits[..., 1] - limits[..., 0])

    q_dep = torch.stack([
        dep_q0 + sum(c * (q_ind[:, idx] - ind_q0) ** k for k, c in enumerate(coefs))
        for _, idx, coefs, dep_q0, ind_q0 in couplings
    ], dim=1)

    joint_pos = torch.cat([q_ind, q_dep], dim=1)
    asset.write_joint_state_to_sim(
        joint_pos,
        torch.zeros_like(joint_pos),
        env_ids=env_ids,
        joint_ids=torch.tensor(
            list(asset_cfg.joint_ids) + list(dependent_cfg.joint_ids), device=env.device
        ),
    )


@myo_register_task("school_finger")
class SchoolFingerTaskComponent(myo.MyoComponent):
    def __init__(self, cfg: SchoolFingerTaskConfig):
        self.cfg = cfg

        spec = mujoco.MjSpec.from_file(cfg.model_path)
        model = spec.compile()
        self.model_names = myo.myo_get_model_names(model)
        self.couplings = joint_couplings(model, self.model_names.independent_joint_names)
        self.spec = myo.mjspec_to_string(spec, cfg.model_path)

    def modify_env_cfg(self, cfg: ManagerBasedRlEnvCfg, play: bool) -> None:
        cfg.scene.entities[_ENTITY_NAME] = EntityCfg(
            spec_fn=lambda: myo.mjspec_from_string(self.spec),
            articulation=EntityArticulationInfoCfg(
                actuators=(
                    XmlActuatorCfg(
                        target_names_expr=tuple(self.model_names.tendon_names),
                        transmission_type=TransmissionType.TENDON,
                    ),
                )
            ),
        )

        # preserve_order: the reset indexes joints by their position in these lists.
        asset = SceneEntityCfg(
            _ENTITY_NAME,
            joint_names=self.model_names.independent_joint_names,
            site_names=[self.cfg.end_effector_site],
            preserve_order=True,
        )
        dependent = SceneEntityCfg(
            _ENTITY_NAME,
            joint_names=[c[0] for c in self.couplings],
            preserve_order=True,
        )

        # Group names match what the vision components route to actor/critic.
        cfg.observations.update({
            "agent_state": ObservationGroupCfg(terms={
                "qpos": ObservationTermCfg(func=myo.joint_qpos, params={"asset_cfg": asset}),
                "qvel": ObservationTermCfg(func=myo.joint_qvel, params={"asset_cfg": asset}),
                "act": ObservationTermCfg(func=myo.act, params={"asset_cfg": asset}),
            }),
            "task_state": ObservationGroupCfg(terms={
                "ee_pos": ObservationTermCfg(func=myo.site_pos, params={"asset_cfg": asset}),
            }),
        })

        cfg.actions["muscles"] = myo.MyoMuscleActivationActionCfg(
            entity_name=_ENTITY_NAME,
            actuator_names=self.model_names.tendon_names,
        )

        cfg.rewards.update({
            "height": RewardTermCfg(
                func=fingertip_z, params={"asset_cfg": asset}, weight=self.cfg.height_weight
            ),
            "effort": RewardTermCfg(
                func=myo.dc_effort, params={"asset_cfg": asset}, weight=self.cfg.effort_weight
            ),
        })

        cfg.events["reset_joints"] = EventTermCfg(
            func=reset_joints_uniform,
            params={"asset_cfg": asset, "dependent_cfg": dependent, "couplings": self.couplings},
            mode="reset",
        )

        cfg.terminations["time_out"] = TerminationTermCfg(
            func=mdp_terminations.time_out, time_out=True
        )

        # Oblique front view framing the arm from hanging down to fully raised.
        cfg.viewer = ViewerConfig(
            origin_type=ViewerConfig.OriginType.WORLD,
            lookat=(0.1, -0.25, 1.07),
            distance=1.9,
            elevation=-5.0,
            azimuth=135.0,
            width=2560,
            height=1440,
        )

        cfg.metrics["fingertip_z"] = MetricsTermCfg(
            func=fingertip_z, params={"asset_cfg": asset}
        )

    def modify_rl_cfg(self, cfg: RslRlOnPolicyRunnerCfg) -> None:
        cfg.actor.hidden_dims = self.cfg.actor_hidden_dims

