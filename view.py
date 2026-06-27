# -*- coding: utf-8 -*-
"""本地 MuJoCo viewer 实时查看训练效果"""

from __future__ import annotations
import sys
import time
from pathlib import Path
import numpy as np
import yaml

_R = Path(__file__).resolve().parent
sys.path.insert(0, str(_R))
from rl.gym_env import G1GymEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

config_path = _R / "config.yaml"
model_path = _R / "outputs" / "models" / "sb3_ppo_final.zip"

with open(config_path, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

model = PPO.load(str(model_path))

env = DummyVecEnv([lambda: G1GymEnv(config, seed=42)])
vec_norm = model_path.parent / "sb3_vec_normalize.pkl"
if vec_norm.exists():
    env = VecNormalize.load(str(vec_norm), env)
    env.training = False
    env.norm_reward = False

inner = env.envs[0].env  # G1GymEnv -> G1WalkingEnv

import mujoco.viewer

obs = env.reset()
with mujoco.viewer.launch_passive(inner.model, inner.data) as viewer:
    ep_r = 0.0
    step = 0
    while viewer.is_running():
        act, _ = model.predict(obs, deterministic=True)
        obs, rew, done, inf = env.step(act)
        ep_r += float(rew[0])
        step += 1
        viewer.sync()
        time.sleep(0.01)
        if done:
            xv = inf[0].get("x_velocity", 0.0)
            print(f"ep reward={ep_r:.1f}  steps={step}  x_vel={xv:.2f}")
            ep_r = 0.0
            step = 0
            obs = env.reset()
env.close()
