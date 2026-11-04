from dataclasses import dataclass, field

from ..task_config import TaskConfig


@dataclass
class SchoolFingerTaskConfig(TaskConfig):
    """Raise the fingertip as high as possible from a random arm pose."""

    model_path: str = "myo_user/envs/myo/assets/arm/mobl_arms_index_universal_myouser.xml"
    end_effector_site: str = "fingertip"

    # reward = height_weight * fingertip_z + effort_weight * dc_effort (dc_effort <= 0)
    height_weight: float = 1.0
    effort_weight: float = 1.0

    # Policy network; the critic keeps the global rl.critic_hidden_dims.
    actor_hidden_dims: tuple[int, ...] = field(default_factory=lambda: (64,))
