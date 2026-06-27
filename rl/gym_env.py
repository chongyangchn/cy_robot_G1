"""
Gymnasium 包装器: 将 G1WalkingEnv 包装为标准 Gymnasium 环境
用于 Phase 1 (Stable-Baselines3 训练)
"""
from __future__ import annotations
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from rl.env import G1WalkingEnv


class G1GymEnv(gym.Env):
    """Gymnasium 兼容的 Unitree G1 行走环境

    用法:
        from rl.gym_env import G1GymEnv
        env = G1GymEnv(config)
        obs, info = env.reset()
        obs, reward, terminated, truncated, info = env.step(action)
    """

    def __init__(self, config: dict, seed: int = 0, render_mode=None):
        super().__init__()
        self.env = G1WalkingEnv(config, seed=seed, render=False)
        self.render_mode = render_mode

        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(self.env.obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            -1.0, 1.0, shape=(self.env.action_dim,), dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.env.rng = np.random.default_rng(seed)
        obs = self.env.reset()
        return obs.astype(np.float32), {}

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        # Gymnasium 要求分离 terminated 和 truncated
        terminated = info.get("terminated", done)
        truncated = info.get("truncated", False)
        return obs.astype(np.float32), float(reward), bool(terminated), bool(truncated), info

    def render(self):
        return None

    def close(self):
        self.env.close()
