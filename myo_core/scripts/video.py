"""Render a trained policy to MP4 without opening any viewer.

uv run myo_video task=school_finger -- --checkpoint-file logs/.../model_150.pt
"""
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
import sys

import imageio.v3 as iio
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from .startup import startup


def render_video() -> None:
    parser = ArgumentParser(prog="myo_video")
    parser.add_argument("task_id")  # inserted by startup ("MyoUser")
    parser.add_argument("--checkpoint-file", required=True)
    parser.add_argument("--steps", type=int, default=200, help="policy steps (20 Hz)")
    parser.add_argument("--device", default="cpu", help="cpu keeps the GPU free for training")
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--out", help="default: <checkpoint dir>/videos/<checkpoint>.mp4")
    args = parser.parse_args(sys.argv[1:])

    ckpt = Path(args.checkpoint_file)
    out = Path(args.out) if args.out else ckpt.parent / "videos" / f"{ckpt.stem}.mp4"

    env_cfg = load_env_cfg(args.task_id, play=True)
    env_cfg.scene.num_envs = 1
    env_cfg.viewer.max_extra_envs = 0
    if args.width:
        env_cfg.viewer.width = args.width
    if args.height:
        env_cfg.viewer.height = args.height
    agent_cfg = load_rl_cfg(args.task_id)

    env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device, render_mode="rgb_array")
    vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = MjlabOnPolicyRunner(vec_env, asdict(agent_cfg), device=args.device)
    runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=args.device)
    policy = runner.get_inference_policy(device=args.device)

    # Start with the (random) initial pose; stop before the time-out step,
    # whose rendered frame would already show the next episode's reset.
    frames = [env.render()]
    obs = vec_env.get_observations()
    with torch.inference_mode():
        for _ in range(args.steps - 1):
            obs, *_ = vec_env.step(policy(obs))
            frames.append(env.render())
    env.close()

    out.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(out, frames, fps=round(1 / env.step_dt))  # real time
    print(f"[INFO] Wrote {len(frames)} frames to {out}")


def main():
    startup(render_video)


if __name__ == "__main__":
    main()
