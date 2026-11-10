"""Render one clip per touch task (limb -> element) with a trained policy, plus a combined MP4.

Run:  .venv/Scripts/python.exe -m myo_core.task.driver_touch.render_tasks --checkpoint logs/.../model_59.pt
      [--seconds 20] [--out <dir>] [--device cpu] [hydra overrides, e.g. task.reset_noise=0]
      --steering task.teacher=steering task.move_prob=0.8: one clip, both hands steer to
      changing targets (stage-2 teacher), overlay shows target vs wheel angle.
      --frac 0.85 fixes the curriculum step (default: starts at min_frac).

Only the body and the controls are drawn (no car interior). The commanded element is tinted
orange, its grip point shown green; the overlay prints live reach distance, contact and grasp.
"""
from argparse import ArgumentParser
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import imageio.v3 as iio
import mujoco
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf, open_dict
from PIL import Image, ImageDraw, ImageFont

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from myo_core import myo_mjlab_register
from .driver_touch_task_component import ELEMENTS, LIMBS, MOVE, _distance, _limb_scores, _state

GRIP_SITE = {"shifter": "grip_shifter", "handbrake": "grip_handbrake", "clutch_pedal": "grip_clutch_pedal",
             "brake_pedal": "grip_brake_pedal", "gas_pedal": "grip_gas_pedal"}


def _colour(x: float) -> tuple:
    """0..1 -> blue, cyan, green, yellow, red."""
    stops = np.array([(0.1, 0.2, 1.0), (0.0, 0.9, 0.9), (0.1, 0.9, 0.1), (1.0, 0.9, 0.0), (1.0, 0.1, 0.0)])
    return tuple(np.interp(np.clip(x, 0, 1) * 4, range(5), stops[:, i]) for i in range(3))


def _heat(env, f_max: float) -> str:
    """Update the offscreen scene and add one blob per wheel contact, coloured by its force.
    ponytail: one contact per hand bone (the sensor's resolution), not a per-vertex pressure map."""
    r = env._offline_renderer
    r.update(env.sim.data, debug_vis_callback=getattr(env, "update_visualizers", None))
    sens = env.scene["touch_steering_wheel"].data
    found = (sens.found[0] > 0).reshape(-1).cpu().numpy()
    pos = sens.pos[0].reshape(-1, 3).cpu().numpy()[found]
    force = sens.force[0].reshape(-1, 3).norm(dim=-1).cpu().numpy()[found]
    scn = r.renderer.scene
    for p, f in zip(pos, force):
        if scn.ngeom >= scn.maxgeom:
            break
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, 0.011), p,
                            np.eye(3).ravel(), np.array([*_colour(f / f_max), 0.9], dtype=np.float32))
        scn.ngeom += 1
    return f"contacts {len(force):2d}   sum {force.sum():5.1f} N   max {force.max() if len(force) else 0:5.1f} N"


def _colour_bar(img, f_max: float, font) -> None:
    dr, (w, h) = ImageDraw.Draw(img), img.size
    for i in range(300):
        dr.line([(w - 340 + i, h - 50), (w - 340 + i, h - 30)], fill=tuple(int(255 * c) for c in _colour(i / 299)))
    dr.text((w - 340, h - 88), f"contact force  0 .. {f_max:g} N", fill=(20, 20, 20), font=font)


def main() -> None:
    ap = ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--out", help="default: new folder on the Desktop")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steering", action="store_true")
    ap.add_argument("--camera", type=float, nargs=6, metavar=("X", "Y", "Z", "DIST", "ELEV", "AZIM"),
                    help="override the viewer camera (lookat, distance, elevation, azimuth)")
    ap.add_argument("--pov", action="store_true", help="steering: camera at the driver's eyes, aimed at the wheel")
    ap.add_argument("--bones", action="store_true", help="hide muscles, darker skeleton")
    ap.add_argument("--pov-offset", type=float, nargs=3, default=(0.0, 0.0, 0.0), help="eye offset from the eye body (m)")
    ap.add_argument("--heat", type=float, nargs="?", const=100.0, metavar="N",
                    help="steering: grey wheel, contact points coloured by contact force (blue 0 .. red >= N newton)")
    ap.add_argument("--frac", type=float, help="steering: fix the curriculum step (1 = +-steer_max)")
    args, overrides = ap.parse_known_args()
    out = Path(args.out) if args.out else (
        Path.home() / "Desktop" / f"driver_touch_{datetime.now():%Y%m%d-%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)

    root = Path(__file__).resolve().parents[3]
    with initialize_config_dir(version_base=None, config_dir=str(root / "myo_config"), job_name="render"):
        cfg = compose("base", return_hydra_config=True, overrides=[
            "task=driver_touch", "env.num_envs=1", "wandb.enabled=false",
            f"task.episode_length_s={args.seconds + 1}", "task.command_resample_s=[1e9,1e9]", *overrides])
    HydraConfig.instance().set_config(cfg)
    with open_dict(cfg):
        cfg.pop("hydra")
    myo_cfg = OmegaConf.to_object(cfg)
    myo_mjlab_register(myo_cfg)

    env_cfg = load_env_cfg("MyoUser", play=True)
    env_cfg.viewer.width, env_cfg.viewer.height = args.width, args.height
    env_cfg.viewer.max_extra_envs = 0
    if args.camera:
        v, c = env_cfg.viewer, args.camera
        v.lookat, v.distance, v.elevation, v.azimuth = tuple(c[:3]), c[3], c[4], c[5]
    if args.heat:                              # the wheel contact sensor also reports the force
        for sc in env_cfg.scene.sensors:
            if sc.name == "touch_steering_wheel":
                sc.fields = (*sc.fields, "force")
    env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device, render_mode="rgb_array")
    agent_cfg = load_rl_cfg("MyoUser")
    vec = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = MjlabOnPolicyRunner(vec, asdict(agent_cfg), device=args.device)
    runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=args.device)
    policy = runner.get_inference_policy(device=args.device)

    m = env.sim.mj_model
    geo = env.reward_manager.get_term_cfg("reach").params
    geo = {k: geo[k] for k in ("asset_cfg", "site_cfg", "rim_axis", "rim_radius", "rim_side")}
    font = ImageFont.load_default(size=28)
    if args.bones:                             # skeleton only, darker: no muscle/tendon lines
        m.tendon_rgba[:, 3] = 0.0              # muscles are drawn as tendons
        car = {m.body(b).name.split("/")[-1] for b in range(m.nbody)} & set(ELEMENTS) | {"cockpit"}
        for g in range(m.ngeom):
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g] < 3                     and m.body(m.geom_bodyid[g]).name.split("/")[-1] not in car:
                m.geom_matid[g], m.geom_rgba[g] = -1, (0.3, 0.27, 0.22, 1.0)
    tasks = [(limb, e) for limb in LIMBS for e in myo_cfg.task.limb_targets.get(limb, [])]
    if args.steering:
        tasks = [("right_hand", "steering_wheel")]
    sw = env.scene["driver"].joint_names.index("steering")
    steps = int(round(args.seconds / env.step_dt))
    all_frames = []

    for limb, element in tasks:
        L, E = LIMBS.index(limb), ELEMENTS.index(element)
        geoms = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.split("/")[-1] == element
                 and m.geom_group[g] < 3]
        rgba = m.geom_rgba[geoms].copy()
        m.geom_rgba[geoms] = (0.22, 0.22, 0.22, 1.0) if args.heat else (1.0, 0.55, 0.1, 1.0)
        site = next((i for i in range(m.nsite) if m.site(i).name.split("/")[-1] == GRIP_SITE.get(element)), None)
        if site is not None:
            old_site = (m.site_group[site], m.site_size[site].copy())
            m.site_group[site], m.site_size[site, 0] = 0, 0.015

        vec.reset()
        _state(env)["cmd"][:] = 0
        _state(env)["cmd"][:, L] = E
        if args.steering:                      # both hands, move mode; targets resample on their own
            _state(env)["cmd"][:, LIMBS.index("left_hand")] = E
            _state(env)["mode"][:, [L, LIMBS.index("left_hand")]] = MOVE
            _state(env)["value"][:] = 0.0
            if args.frac:
                _state(env)["frac"] = args.frac
        if args.pov:                           # driver's view: from the eye body, aimed at the wheel
            d = env.sim.data
            eye = d.xpos[0, next(b for b in range(m.nbody) if m.body(b).name.split("/")[-1] in ("fixed-eye",))]
            eye = eye.cpu().numpy() + np.array(args.pov_offset)
            tgt = d.site_xpos[0, next(i for i in range(m.nsite) if m.site(i).name.endswith("steering_wheel"))].cpu().numpy()
            v = tgt - eye
            cam = env._offline_renderer._cam
            cam.lookat[:], cam.distance = tgt, np.linalg.norm(v)
            cam.azimuth = np.degrees(np.arctan2(v[1], v[0]))
            cam.elevation = np.degrees(np.arcsin(v[2] / np.linalg.norm(v)))
        obs = vec.get_observations()
        frames = []
        with torch.inference_mode():
            for k in range(steps):
                d = float(_distance(env, **geo)[0, L]) * 100
                touch, grasp = _limb_scores(env)
                info = (f"{limb.replace('_', ' ')}  ->  {element.replace('_', ' ')}    t = {k * env.step_dt:4.1f} s\n"
                        f"distance {d:5.1f} cm   contact {int(touch[0, L, E - 1])}   "
                        f"grasp {float(grasp[0, L, E - 1]):.2f}")
                if args.steering:
                    tgt = float(_state(env)["value"][0, L]) * myo_cfg.task.steer_max
                    ang = float(env.scene["driver"].data.joint_pos[0, sw])
                    info = (f"both hands -> steering    t = {k * env.step_dt:4.1f} s\n"
                            f"target {np.degrees(tgt):6.1f} deg   wheel {np.degrees(ang):6.1f} deg   "
                            f"error {np.degrees(abs(tgt - ang)):5.1f} deg")
                if args.heat:
                    info += "\n" + _heat(env, args.heat)
                    img = Image.fromarray(env._offline_renderer.render())
                    _colour_bar(img, args.heat, font)
                else:
                    img = Image.fromarray(env.render())
                ImageDraw.Draw(img).multiline_text((20, 16), info, fill=(20, 20, 20), font=font, spacing=8)
                frames.append(np.asarray(img))
                obs, *_ = vec.step(policy(obs))
        iio.imwrite(out / f"{limb}__{element}.mp4", frames, fps=round(1 / env.step_dt))
        all_frames += frames
        m.geom_rgba[geoms] = rgba
        if site is not None:
            m.site_group[site], m.site_size[site] = old_site
        print(f"[render] {limb} -> {element}: {len(frames)} frames")

    iio.imwrite(out / "all_tasks.mp4", all_frames, fps=round(1 / env.step_dt))
    (out / "README.txt").write_text(
        f"checkpoint: {args.checkpoint}\n{args.seconds:.0f} s per task, real time "
        f"({1 / env.step_dt:.1f} Hz policy, video {round(1 / env.step_dt)} fps)\n"
        "orange = commanded element, green dot = grip point (wheel: nearest rim point)\n")
    env.close()
    print(f"[render] wrote {len(tasks)} clips + all_tasks.mp4 to {out}")


if __name__ == "__main__":
    main()
