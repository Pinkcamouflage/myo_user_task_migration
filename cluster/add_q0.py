"""Write the rest pose a tracker was trained with into checkpoints saved before train.py stored it ("q0").
    python -m cluster.add_q0 <exclude-glob or ""> ckpt [ckpt ...]
The pose is the mean over the run's clips minus the files matching the glob (v13: "*zufall*", trained before them)."""
import fnmatch
import glob
import os
import sys

import torch

sys.path.insert(0, ".")
from myo_core.supermimic.core import Kin, MotionLib, load_model, rest_pose, tracked  # noqa: E402
from myo_core.supermimic.simenv import SimEnv  # noqa: E402

pat, paths = sys.argv[1], sys.argv[2:]
ta = torch.load(paths[0], map_location="cpu", weights_only=False)["args"]
_, m = load_model(body=ta["body"])
env = SimEnv(1, "cuda:0", body=ta["body"])
lay = env.lay
kin = Kin(m, lay, bodies=tracked(ta["body"]), device="cuda:0")
names = [os.path.basename(f)[:-4] for f in glob.glob(os.path.join(ta["data"], "*.npz"))]
excl = [x for x in ta["exclude"].split(",") if x] + [n for n in names if pat and fnmatch.fnmatch(n, pat)]
lib = MotionLib(ta["data"], lay, kin, fps=round(1 / env.dt), exclude=excl, device="cuda:0")
q0 = torch.tensor(rest_pose(m, lay, lib))
print(f"{len(lib.names)} clips -> q0 (|q0| {q0.norm():.4f})")
for p in paths:
    ck = torch.load(p, map_location="cpu", weights_only=False)
    if "q0" in ck:
        print(p, "has q0 already, |dq0|", float((ck["q0"] - q0).norm()))
        continue
    ck["q0"] = q0
    torch.save(ck, p + ".tmp")
    os.replace(p + ".tmp", p)
    print(p, "q0 added")
