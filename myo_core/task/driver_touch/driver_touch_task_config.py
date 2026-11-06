from dataclasses import dataclass, field

from ..task_config import TaskConfig

# Fixed slot layout of the condition vector; changing it changes the policy input.
LIMBS = ("right_hand", "left_hand", "right_foot", "left_foot")
ELEMENTS = ("none", "steering_wheel", "shifter", "handbrake", "clutch_pedal", "brake_pedal", "gas_pedal")
MODES = ("touch", "move")   # stage 1 only uses "touch"; "move" + value are reserved for stage 2


@dataclass
class DriverTouchTaskConfig(TaskConfig):
    """Stage 1: per limb, the condition names a control element; touch it (hands: grasp it)."""

    model_path: str = "myo_user/envs/myo/assets/arm/mobl_arms_hand_driver_myouser.xml"
    visual_interior: bool = False          # car interior/seat meshes (renders only, expensive)

    # 250 Hz physics, ~20.8 Hz policy (see the timestep study in the driver commit history)
    sim_timestep: float = 0.004
    decimation: int = 12
    episode_length_s: float = 8.0

    # Which elements each limb may be asked to touch (subset of ELEMENTS, without "none").
    limb_targets: dict[str, list[str]] = field(default_factory=lambda: {
        "right_hand": ["steering_wheel", "shifter", "handbrake"],
        "left_hand": ["steering_wheel"],
        "right_foot": ["gas_pedal", "brake_pedal"],
        "left_foot": ["clutch_pedal"],
    })
    # Per command, 1..max_active_limbs limbs get a target, the rest "none" (= free).
    # Curriculum knob: 1 = one limb at a time, 4 = full driving posture.
    max_active_limbs: int = 1
    command_resample_s: tuple[float, float] = (3.0, 5.0)

    reset_noise: float = 0.3               # rad, uniform around the seated keyframe (body joints)

    reach_sigma: float = 0.10              # m, reach reward exp(-d / sigma)
    reward_weights: dict[str, float] = field(default_factory=lambda: {
        "reach": 1.0,        # mean over active limbs of exp(-d/sigma), d = effector -> grip point
        "contact": 1.0,      # mean over active limbs: limb touches its target
        "grasp": 1.0,        # mean over active hands: fraction of palm/thumb/4 fingers on the target
        "wrong_contact": -0.5,  # active limbs touching other control elements (count)
        "effort": -0.01,     # sum of squared muscle excitations
    })
    penalize_idle_contacts: bool = False   # also penalise "none" limbs touching controls

    use_film: bool = True                  # False: condition is concatenated to the observation
    actor_hidden_dims: tuple[int, ...] = field(default_factory=lambda: (512, 512, 256))
    critic_hidden_dims: tuple[int, ...] = field(default_factory=lambda: (512, 512, 256))
    condition_hidden_dims: tuple[int, ...] = field(default_factory=lambda: (128, 128))
