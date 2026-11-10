"""Run the driver training stages back to back, each until it succeeds or its time share runs out.

Run:  .venv/Scripts/python.exe -m myo_core.task.driver_touch.run_stages --deadline "2026-11-08 10:00"
          --init logs/rsl_rl/.../model_2399.pt  [--first steering]

Each stage resumes from the previous stage's last checkpoint (the first from --init; a Gaussian
checkpoint is converted to the Beta policy). A stage stops at the first checkpoint after its
success test holds on the mean of the last WINDOW iterations, or when it reaches its share of
the time left until the deadline (shares by weight, recomputed at every stage start, so time a
stage does not need goes to the later ones). Logs: logs/stages_<name>.log, logs/stages_summary.txt.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time
from argparse import ArgumentParser
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import torch

from myo_core.rl.beta_distribution import gaussian_to_beta_checkpoint

ROOT = Path(__file__).resolve().parents[3]
SAVE_EVERY = 25
WINDOW = 20
MARGIN_S = 15 * 60          # finish this long before the deadline


def _mean(h: list[dict], key: str) -> float:
    vals = [r[key] for r in h[-WINDOW:] if key in r]
    return sum(vals) / len(vals) if vals else float("nan")


def touch_ok(h: list[dict]) -> bool:      # back at the Gaussian stage 1 end level (0.72 / 0.47)
    return _mean(h, "contact") >= 0.70 and _mean(h, "grasp") >= 0.45


def move_ok(h: list[dict]) -> bool:       # full target range, within 10 % of travel (steering: 9 deg)
    return _mean(h, "move_frac") >= 0.999 and _mean(h, "move_error") <= 0.10 and _mean(h, "contact") >= 0.85


@dataclass
class Stage:
    name: str
    overrides: list[str] = field(default_factory=list)
    weight: float = 1.0
    done: callable = move_ok
    min_iters: int = 40


STAGES = [
    Stage("beta_stage1", [], 0.5, touch_ok),
    Stage("steering", ["task.teacher=steering", "task.move_prob=0.8"]),
    Stage("levers", ["task.teacher=levers", "task.move_prob=0.8"]),
    Stage("feet", ["task.teacher=feet", "task.move_prob=0.8"]),
]
METRIC = re.compile(r"Episode_Metrics/(\w+): (-?[\d.]+)")


def latest_checkpoint(run_dir: Path) -> Path:
    return max(run_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))


def run_stage(st: Stage, init: Path, budget_s: float, it_s: float, summary) -> tuple[Path, float, bool]:
    exp = ROOT / "logs" / "rsl_rl" / f"driver_{st.name}"
    for old in (exp / "init").glob("model_*.pt"):     # the trainer loads the highest iteration in init/
        old.unlink()
    if init is not None:                              # None: fresh policy (--init none)
        ckpt = torch.load(init, map_location="cpu", weights_only=False)
        it0, gaussian = ckpt["iter"], "distribution.std_param" in ckpt["actor_state_dict"]
        del ckpt
        (exp / "init").mkdir(parents=True, exist_ok=True)
        if gaussian:
            gaussian_to_beta_checkpoint(str(init), str(exp / "init" / f"model_{it0}.pt"))
        else:
            shutil.copy(init, exp / "init" / f"model_{it0}.pt")
    max_iters = max(SAVE_EVERY, int(budget_s / it_s))
    cmd = [str(ROOT / ".venv/Scripts/myo_train.exe"), "task=driver_touch", *st.overrides,
           f"rl.max_iterations={max_iters}", f"rl.save_interval={SAVE_EVERY}", "wandb.enabled=false",
           f"wandb.name=driver_{st.name}", "--", "--agent.logger", "tensorboard",
           *(["--agent.resume", "True", "--agent.load-run", "init"] if init is not None else [])]
    print(f"[stages] {st.name}: from {init.name if init else 'scratch'}, budget {budget_s / 3600:.1f} h = max {max_iters} it", flush=True)
    t0, hist, cur, run_dir, stop_at, reason, killed = time.time(), [], {}, None, None, "budget", False
    log_path = ROOT / "logs" / f"stages_{st.name}.log"
    if log_path.exists():                             # keep the last run's log (crash cause)
        log_path.replace(log_path.with_suffix(".prev.log"))
    with open(log_path, "w", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for raw in p.stdout:
            line = raw.decode("utf-8", "replace")
            log.write(line)
            if "Logging experiment in directory:" in line:
                run_dir = Path(line.split("directory:")[1].strip())
            elif "Learning iteration" in line:
                if cur:
                    hist.append(cur)
                    if stop_at is None and len(hist) >= st.min_iters and st.done(hist):
                        stop_at = (cur["it"] // SAVE_EVERY + 1) * SAVE_EVERY
                        reason = f"success at {cur['it']}"
                        print(f"[stages] {st.name}: {reason}, stopping after model_{stop_at}.pt", flush=True)
                cur = {"it": int(line.split("iteration")[1].split("/")[0])}
            elif (m := METRIC.search(line)):
                cur[m.group(1)] = float(m.group(2))
            elif "Iteration time:" in line:
                it_s = float(line.split(":")[1].strip().rstrip("s"))
            if stop_at is not None and run_dir is not None and (run_dir / f"model_{stop_at}.pt").exists():
                time.sleep(10)                                    # let torch.save finish
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
                killed = True
                break
        p.wait()
    if run_dir is None:
        raise RuntimeError(f"{st.name}: training did not start, see logs/stages_{st.name}.log")
    crashed = p.returncode != 0 and not killed
    if crashed:
        reason = f"CRASHED (exit {p.returncode}) at {cur.get('it')}"
    last = latest_checkpoint(run_dir)
    keys = ("contact", "grasp", "move", "move_error", "move_frac")
    res = ", ".join(f"{k} {_mean(hist, k):.3f}" for k in keys)
    summary.write(f"{datetime.now():%Y-%m-%d %H:%M} {st.name}: {reason}, {len(hist)} it in "
                  f"{(time.time() - t0) / 3600:.1f} h, last {last.relative_to(ROOT)} | {res}\n")
    summary.flush()
    return last, it_s, crashed


def main() -> None:
    ap = ArgumentParser()
    ap.add_argument("--deadline", required=True, help='"YYYY-mm-dd HH:MM"')
    ap.add_argument("--init", required=True)
    ap.add_argument("--first", default=STAGES[0].name)
    ap.add_argument("--last", default=STAGES[-1].name)
    args = ap.parse_args()
    deadline = datetime.strptime(args.deadline, "%Y-%m-%d %H:%M").timestamp()
    names = [s.name for s in STAGES]
    stages = STAGES[names.index(args.first):names.index(args.last) + 1]
    init, it_s = (Path(args.init).resolve() if args.init != "none" else None), 14.0
    with open(ROOT / "logs" / "stages_summary.txt", "a", encoding="utf-8") as summary:
        summary.write(f"--- start {datetime.now():%Y-%m-%d %H:%M}, deadline {args.deadline}\n")
        for i, st in enumerate(stages):
            for attempt in range(4):          # a crash resumes the stage from its last checkpoint
                left = deadline - MARGIN_S - time.time()
                share = left * st.weight / sum(s.weight for s in stages[i:])
                init, it_s, crashed = run_stage(st, init, share, it_s, summary)
                if not crashed:
                    break
        summary.write(f"ALLDONE {datetime.now():%Y-%m-%d %H:%M}\n")


if __name__ == "__main__":
    sys.exit(main())
