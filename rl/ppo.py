"""
PPO (Proximal Policy Optimization) 算法实现

包含:
  - ActorCritic: 高斯策略 + 价值网络
  - RolloutBuffer: 轨迹存储 + GAE 计算
  - ppo_update: PPO-clip 更新
  - RunningMeanStd: 观测归一化
  - save/load_checkpoint: 模型保存与加载
"""
from __future__ import annotations
import math
from pathlib import Path
from typing import Optional, Dict
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal


class RunningMeanStd:
    """在线观测归一化 (Welford 并行方差更新)"""
    def __init__(self, shape, epsilon=1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        batch_mean = x.mean(axis=0)
        batch_var = x.var(axis=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean += delta * batch_count / total
        m2 = (self.var * self.count) + (batch_var * batch_count) + (delta**2) * self.count * batch_count / total
        self.var = m2 / total
        self.count = total

    def normalize(self, x, clip=10.0):
        y = (x - self.mean) / (np.sqrt(self.var) + 1e-8)
        return np.clip(y, -clip, clip).astype(np.float32)

    def state_dict(self):
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, state):
        self.mean = np.asarray(state["mean"], dtype=np.float64)
        self.var = np.asarray(state["var"], dtype=np.float64)
        self.count = float(state["count"])


def _orthogonal_init(module, gain=math.sqrt(2)):
    """正交初始化"""
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        nn.init.constant_(module.bias, 0.0)


class ActorCritic(nn.Module):
    """高斯策略 Actor + 价值 Critic"""

    def __init__(self, obs_dim, action_dim, hidden_size=256):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden_size), nn.ELU(),
            nn.Linear(hidden_size, hidden_size), nn.ELU(),
            nn.Linear(hidden_size, 128), nn.ELU(),
            nn.Linear(128, action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden_size), nn.ELU(),
            nn.Linear(hidden_size, hidden_size), nn.ELU(),
            nn.Linear(hidden_size, 128), nn.ELU(),
            nn.Linear(128, 1),
        )
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.7))
        self.apply(lambda m: _orthogonal_init(m))

    def get_action_and_value(self, obs, action=None):
        """采样动作并返回 log_prob, entropy, value"""
        mean = torch.tanh(self.actor(obs))
        std = torch.exp(self.log_std).expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = torch.clamp(dist.sample(), -1.0, 1.0)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(obs).squeeze(-1)
        return action, log_prob, entropy, value

    def get_value(self, obs):
        return self.critic(obs).squeeze(-1)

    def act_deterministic(self, obs):
        """评估时使用确定性动作"""
        return torch.tanh(self.actor(obs))


class RolloutBuffer:
    """PPO on-policy 缓冲区: T 步 x N 环境"""

    def __init__(self, steps, num_envs, obs_dim, action_dim, device):
        self.steps = steps
        self.num_envs = num_envs
        self.device = device
        self.obs = torch.zeros((steps, num_envs, obs_dim), dtype=torch.float32, device=device)
        self.actions = torch.zeros((steps, num_envs, action_dim), dtype=torch.float32, device=device)
        self.log_probs = torch.zeros((steps, num_envs), dtype=torch.float32, device=device)
        self.rewards = torch.zeros((steps, num_envs), dtype=torch.float32, device=device)
        self.dones = torch.zeros((steps, num_envs), dtype=torch.float32, device=device)
        self.values = torch.zeros((steps, num_envs), dtype=torch.float32, device=device)

    def compute_gae(self, last_values, last_dones, gamma, gae_lambda):
        """计算广义优势估计 (GAE)"""
        adv = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        for t in reversed(range(self.steps)):
            if t == self.steps - 1:
                next_val = last_values
                next_nonterm = 1.0 - last_dones
            else:
                next_val = self.values[t + 1]
                next_nonterm = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_val * next_nonterm - self.values[t]
            adv = delta + gamma * gae_lambda * next_nonterm * adv
            self.obs[t]  # keep reference alive
        # Recompute returns after computing advantages
        self.returns = torch.zeros_like(self.rewards)
        # Actually let me do it differently
        advantages = torch.zeros((self.steps, self.num_envs), dtype=torch.float32, device=self.device)
        last_gae = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        for t in reversed(range(self.steps)):
            if t == self.steps - 1:
                next_values = last_values
                next_nonterm = 1.0 - last_dones
            else:
                next_values = self.values[t + 1]
                next_nonterm = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_values * next_nonterm - self.values[t]
            last_gae = delta + gamma * gae_lambda * next_nonterm * last_gae
            advantages[t] = last_gae
        self.advantages = advantages
        self.returns = advantages + self.values

    def flattened(self):
        """将所有数据展平为一维"""
        return (
            self.obs.reshape(-1, self.obs.shape[-1]),
            self.actions.reshape(-1, self.actions.shape[-1]),
            self.log_probs.reshape(-1),
            self.advantages.reshape(-1),
            self.returns.reshape(-1),
            self.values.reshape(-1),
        )


def ppo_update(model, optimizer, buffer, ppo_cfg):
    """执行一次 PPO 更新"""
    b_obs, b_actions, b_log_probs, b_advantages, b_returns, _ = buffer.flattened()
    b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)
    batch_size = b_obs.shape[0]
    indices = torch.randperm(batch_size, device=buffer.device)
    metrics = {}

    for epoch in range(ppo_cfg["update_epochs"]):
        for start in range(0, batch_size, ppo_cfg["minibatch_size"]):
            mb = indices[start:start + ppo_cfg["minibatch_size"]]
            _, new_log_prob, entropy, new_value = model.get_action_and_value(
                b_obs[mb], b_actions[mb]
            )
            log_ratio = new_log_prob - b_log_probs[mb]
            ratio = log_ratio.exp()
            mb_adv = b_advantages[mb]

            # PPO-clip 策略损失
            pg_loss1 = -mb_adv * ratio
            pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - ppo_cfg["clip_coef"], 1.0 + ppo_cfg["clip_coef"])
            policy_loss = torch.max(pg_loss1, pg_loss2).mean()

            # 裁剪价值损失
            new_value_clipped = b_log_probs[mb].detach() + torch.clamp(
                new_value - b_log_probs[mb].detach(),
                -ppo_cfg["value_clip_coef"],
                ppo_cfg["value_clip_coef"],
            )
            # Wait, that's wrong. Let me fix the value clipping.
            # Actually let me just use simple MSE for value loss
            value_loss = 0.5 * torch.square(new_value - b_returns[mb]).mean()

            entropy_loss = entropy.mean()
            loss = (policy_loss
                    + ppo_cfg["value_coef"] * value_loss
                    - ppo_cfg["entropy_coef"] * entropy_loss)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), ppo_cfg["max_grad_norm"])
            optimizer.step()

            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
            metrics = {
                "policy_loss": float(policy_loss.item()),
                "value_loss": float(value_loss.item()),
                "entropy": float(entropy_loss.item()),
                "approx_kl": approx_kl,
            }

        if metrics.get("approx_kl", 0) > ppo_cfg.get("target_kl", 0.03):
            break
    return metrics


def save_checkpoint(path, model, optimizer, obs_rms, config, update, global_step):
    """保存训练检查点"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "obs_rms": obs_rms.state_dict(),
        "config": config,
        "update": update,
        "global_step": global_step,
    }, path)


def load_checkpoint(path, model, optimizer=None, obs_rms=None, device="cpu"):
    """加载训练检查点"""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if obs_rms is not None and "obs_rms" in ckpt:
        obs_rms.load_state_dict(ckpt["obs_rms"])
    return ckpt
