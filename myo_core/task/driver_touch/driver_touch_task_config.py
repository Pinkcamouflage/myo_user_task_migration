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
    # Per command, 1..cap limbs get a target, the rest "none" (= free). The cap starts at 1 and
    # rises by one at each env step count in active_limbs_curriculum (policy steps, 10 per PPO
    # iteration with the default rl.num_steps_per_env), up to max_active_limbs.
    max_active_limbs: int = 4
    active_limbs_curriculum: tuple[int, ...] = (6000, 12000, 18000)
    command_resample_s: tuple[float, float] = (3.0, 5.0)

    reset_noise: float = 0.3               # rad, uniform around the seated keyframe (body joints)

    reach_sigma: float = 0.10              # m, reach reward exp(-d / sigma): precise near the target
    reach_coarse_sigma: float = 0.40       # m, reach_coarse: still a gradient from 30-60 cm away
    reward_weights: dict[str, float] = field(default_factory=lambda: {
        "reach": 1.0,        # mean over active limbs of exp(-d/sigma), d = effector -> grip point
        "reach_coarse": 0.5, # same with reach_coarse_sigma
        "contact": 1.0,      # mean over active limbs: limb touches its target
        "grasp": 1.0,        # mean over active hands: fraction of palm/thumb/4 fingers on the target
        "wrong_contact": -0.5,  # active limbs touching other control elements (count)
        "effort": -0.002,    # sum of squared muscle excitations
    })
    penalize_idle_contacts: bool = False   # also penalise "none" limbs touching controls

    use_film: bool = True                  # False: condition is concatenated to the observation
    actor_hidden_dims: tuple[int, ...] = field(default_factory=lambda: (512, 512, 256))
    critic_hidden_dims: tuple[int, ...] = field(default_factory=lambda: (512, 512, 256))
    condition_hidden_dims: tuple[int, ...] = field(default_factory=lambda: (128, 128))
