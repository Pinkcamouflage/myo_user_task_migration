from dataclasses import dataclass, field

from ..task_config import TaskConfig

# Fixed slot layout of the condition vector; changing it changes the policy input.
LIMBS = ("right_hand", "left_hand", "right_foot", "left_foot")
ELEMENTS = ("none", "steering_wheel", "shifter", "handbrake", "clutch_pedal", "brake_pedal", "gas_pedal")
MODES = ("touch", "move")   # touch: hold the element; move: bring it to the slot's value

# Stage 2 teachers: limb_targets presets selected by `teacher` (others "none").
TEACHERS = {
    "steering": {"right_hand": ["steering_wheel"], "left_hand": ["steering_wheel"]},
    "levers": {"right_hand": ["shifter", "handbrake"]},
    "feet": {"right_foot": ["gas_pedal", "brake_pedal"], "left_foot": ["clutch_pedal"]},
}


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

    grip_reset_prob: float = 0.5           # a hand commanded to the wheel starts in the grip pose this often
    grip_pose: str = "myo_core/task/driver_touch/grip_pose.json"   # from grip_pose.py
    reset_noise: float = 0.3               # rad, uniform around the seated keyframe (body joints)

    reach_sigma: float = 0.10              # m, reach reward exp(-d / sigma): precise near the target
    reach_coarse_sigma: float = 0.40       # m, reach_coarse: still a gradient from 30-60 cm away
    reward_weights: dict[str, float] = field(default_factory=lambda: {
        "reach": 1.0,        # mean over active limbs of exp(-d/sigma), d = effector -> grip point
        "reach_coarse": 0.5, # same with reach_coarse_sigma
        "contact": 1.0,      # mean over active limbs: limb touches its target
        "grasp": 1.0,        # mean over active hands: fraction of palm/thumb/4 fingers on the target
        "wrong_contact": -0.5,  # active limbs touching other control elements (count)
        "move": 2.0,         # mean over "move" limbs: exp(-err/move_sigma) while touching the element
        "move_coarse": 1.0,  # same with move_coarse_sigma (move alone stalled at ~23 deg steering error)
        "move_progress": 20.0,  # error reduction per s (x dt: telescopes to 20 x total reduction)
        "effort": -0.002,    # sum of squared muscle excitations x max force / median, x adaptive scale
        "wrap": 2.0,         # hands on the wheel: power grip (_power_grip) on their own half (9 / 3 o'clock)
        "elbow_extension": -4.0,  # rad of elbow flexion missing to elbow_min_flex (straight, locked arm)
        "grip_force": -0.002,  # N of hand contact force above grip_force_free, both hands (was ~250 N per hand)
    })
    # effort scale: (start, lo, hi, rate, target, every): grows by rate while the move reward
    # EMA (tracking x grip, 0..1) is above target, else shrinks; updated every `every` env steps
    effort_adapt: tuple[float, float, float, float, float, int] = (2.0, 2.0, 10.0, 0.02, 0.4, 50)   # floor 2: at 0.1-0.25 effort was ~1 % of the reward, arms pressed the hands on
    grip_force_free: float = 30.0          # N per hand without penalty
    elbow_min_flex: float = 0.35           # rad (20 deg); a locked elbow costs no muscle effort
    penalize_idle_contacts: bool = False   # also penalise "none" limbs touching controls

    # ---- stage 2: moving the controls. Value semantics per element (condition slot "value"):
    #   steering_wheel: angle / steer_max in [-1, 1]; pedals, handbrake: travel fraction [0, 1];
    #   shifter: index into `gears` / (len(gears) - 1).
    teacher: str = ""                      # key of TEACHERS; overrides limb_targets
    move_prob: float = 0.0                 # per active limb: probability of mode "move" (0 = stage 1)
    # Targets are steps of at most frac (travel fraction) from the current position; frac starts
    # at min_frac and grows by step each time tracking beats a quarter of standing still.
    move_curriculum: tuple[float, float] = (0.3, 0.05)    # (min_frac, step); min_frac: steps of 0.1 drowned in ~0.05 grip drift
    value_resample_s: tuple[float, float] = (1.5, 3.0)   # new target value, same element
    move_sigma: float = 0.1                # tracking reward exp(-err / sigma), err in travel fractions
    move_coarse_sigma: float = 0.5         # move_coarse: gradient while still far off (err 0.2-1)
    steer_max: float = 1.57                # rad at value 1 (hand-over-hand comes later)
    shifter_gate: float = 0.22             # rad, normalises the shifter tracking error (= gate spacing)
    # Gear -> (shifter_select, shifter_gear) in rad; +select = towards passenger, +gear = forward.
    # Must match the gates in simhive/car/extract_cockpit.py (SHIFT_GATES, SHIFT_GEAR_RANGE) = the studio rig
    # (R | 1-2 | 3-4 | 5-6 from the passenger side, R forward).
    gears: dict[str, list[float]] = field(default_factory=lambda: {
        "N": (0.0, 0.0), "1": (0.22, 0.3), "2": (0.22, -0.3), "3": (0.0, 0.3), "4": (0.0, -0.3),
        "5": (-0.22, 0.3), "6": (-0.22, -0.3), "R": (0.44, 0.3),
    })

    # "beta": Beta on the muscle excitation (myo_core/rl/beta_distribution.py); "gaussian": rsl_rl
    # default, whose noise saturates in the excitation sigmoid (std grew to 1.1, 75 % of the
    # muscles ended up fully on/off). Gaussian checkpoints convert via gaussian_to_beta_checkpoint.
    action_distribution: str = "beta"
    beta_concentration: float = 20.0       # initial; excitation noise ~ +-0.05

    use_film: bool = True                  # False: condition is concatenated to the observation
    actor_hidden_dims: tuple[int, ...] = field(default_factory=lambda: (512, 512, 256))
    critic_hidden_dims: tuple[int, ...] = field(default_factory=lambda: (512, 512, 256))
    condition_hidden_dims: tuple[int, ...] = field(default_factory=lambda: (128, 128))
