"""Run: uv run python -m myo_core.task.school_finger.check_reset"""
import mujoco
import numpy as np

import myo_core.common as myo
from .school_finger_task_config import SchoolFingerTaskConfig
from .school_finger_task_component import joint_couplings

# Self-check: a coupled random reset must not snap (before the fix: ~36 rad/s).

m = mujoco.MjModel.from_xml_path(SchoolFingerTaskConfig.model_path)
ind = myo.myo_get_model_names(m).independent_joint_names
cp = joint_couplings(m, ind)
rng = np.random.default_rng(0)
for _ in range(50):
    d = mujoco.MjData(m)
    q = [rng.uniform(*m.joint(n).range) for n in ind]
    for n, v in zip(ind, q):
        d.qpos[m.joint(n).qposadr[0]] = v
    for dep, i, c, d0, i0 in cp:
        d.qpos[m.joint(dep).qposadr[0]] = d0 + sum(ck * (q[i] - i0) ** k for k, ck in enumerate(c))
    for _ in range(25):
        mujoco.mj_step(m, d)
        assert np.abs(d.qvel).max() < 5.0, np.abs(d.qvel).max()
print("ok")
