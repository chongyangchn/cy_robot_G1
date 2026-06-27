# -*- coding: utf-8 -*-
"""Evaluate G1 policy and record video (offscreen). Supports SB3 and custom models."""

from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path
import numpy as np
import torch
import yaml

_R = Path(__file__).resolve().parent
sys.path.insert(0, str(_R))

from rl.env import G1WalkingEnv


def load_sb3(ckpt, config):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from rl.gym_env import G1GymEnv
    model = PPO.load(str(ckpt))
    env = DummyVecEnv([lambda: G1GymEnv(config, seed=42)])
    vn = ckpt.parent / "sb3_vec_normalize.pkl"
    if vn.exists():
        env = VecNormalize.load(str(vn), env)
        env.training = False
        env.norm_reward = False
    return model, env, env.envs[0].env


def evaluate(args):
    ckpt = Path(args.checkpoint)
    if not ckpt.exists():
        raise FileNotFoundError("not found: " + str(ckpt))
    with open(_R / "config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    import mujoco, imageio

    model, vec_env, env = load_sb3(ckpt, config)

    out = Path(args.video)
    if args.format == "gif":
        out = out.with_suffix(".gif")
    elif not out.suffix:
        out = out.with_suffix(".mp4")

    ren = mujoco.Renderer(env.model, width=args.width, height=args.height)

    # Set camera
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(env.model, cam)
    cam.distance = 2.5
    cam.azimuth = 45
    cam.elevation = -20
    cam.lookat[:] = [0.0, 0.0, 0.5]

    writer = imageio.get_writer(str(out), fps=args.fps,
        codec="libx264" if out.suffix == ".mp4" else None, quality=8)

    total = 0
    t0 = time.time()
    for ep in range(1, int(args.episodes) + 1):
        obs = vec_env.reset()
        ep_r = 0.0
        step = 0
        while step < int(config["env"].get("episode_length", 1000)):
            act, _ = model.predict(obs, deterministic=True)
            obs, rew, done, inf = vec_env.step(act)
            rv = float(rew[0])
            xv = float(inf[0].get("x_velocity", 0.0))
            ep_r += rv
            step += 1
            ren.update_scene(env.data, camera=cam)
            writer.append_data(ren.render())
            total += 1
            if done:
                print(f"  ep {ep}: reward={ep_r:7.2f}  steps={step:4d}  x_vel={xv:.2f}")
                break
    writer.close()
    ren.close()
    env.close()
    vec_env.close()
    print(f"\n[video saved] {out.resolve()}")
    print(f"  {total} frames, {total // args.fps}s @ {args.fps}fps, {time.time()-t0:.1f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=str)
    p.add_argument("--video", default="g1_walking.mp4")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--format", choices=["mp4", "gif"], default="mp4")
    args = p.parse_args()
    evaluate(args)
