"""
训练 Unitree G1 行走 (PPO)

用法:
  python train.py                              # 使用默认配置训练
  python train.py --total-timesteps 5000000     # 自定义步数
  python train.py --resume outputs/checkpoint_10.pt  # 断点续训
"""
from __future__ import annotations
import argparse
import math
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.optim as optim
import yaml

from rl.env import G1WalkingEnv
from rl.ppo import (
    ActorCritic, RolloutBuffer, RunningMeanStd,
    ppo_update, save_checkpoint, load_checkpoint,
)

_PROJECT_ROOT = Path(__file__).resolve().parent


def make_envs(config, num_envs, seed=42):
    """创建并行环境列表"""
    return [G1WalkingEnv(config, seed=seed + i, render=False) for i in range(num_envs)]


def train(args):
    # 加载配置
    config_path = args.config
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    ppo_cfg = config["ppo"]

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(ppo_cfg.get("seed", 42))
    np.random.seed(ppo_cfg.get("seed", 42))

    output_dir = _PROJECT_ROOT / "outputs"
    model_dir = output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    # 创建环境
    num_envs = args.num_envs or ppo_cfg.get("num_envs", 8)
    envs = make_envs(config, num_envs, ppo_cfg.get("seed", 42))

    obs = np.stack([env.reset() for env in envs], axis=0)
    obs_dim = envs[0].obs_dim
    action_dim = envs[0].action_dim

    # 观测归一化
    obs_rms = RunningMeanStd((obs_dim,))
    obs_rms.update(obs)

    # 模型和优化器
    model = ActorCritic(obs_dim, action_dim, ppo_cfg.get("hidden_size", 256)).to(device)
    optimizer = optim.Adam(model.parameters(), lr=ppo_cfg.get("learning_rate", 3e-4), eps=1e-5)

    # 断点续训
    start_update = 1
    global_step = 0
    if args.resume:
        ckpt_path = Path(args.resume)
        if ckpt_path.exists():
            ckpt = load_checkpoint(ckpt_path, model, optimizer, obs_rms, device)
            start_update = int(ckpt.get("update", 0)) + 1
            global_step = int(ckpt.get("global_step", 0))
            print(f"[resume] 加载 {ckpt_path}, 从 update={start_update}, step={global_step} 继续")

    # 训练参数
    total_steps = args.total_timesteps or ppo_cfg.get("total_timesteps", 10_000_000)
    rollout_steps = args.rollout_steps or ppo_cfg.get("rollout_steps", 2048)
    steps_per_update = rollout_steps * num_envs
    updates = math.ceil((total_steps - global_step) / steps_per_update)

    episode_returns = np.zeros(num_envs, dtype=np.float32)
    episode_lengths = np.zeros(num_envs, dtype=np.int32)
    completed_returns = []
    completed_lengths = []
    start_time = time.time()

    print(f"[train] device={device}, obs_dim={obs_dim}, action_dim={action_dim}")
    print(f"[train] num_envs={num_envs}, total_steps={total_steps}")
    print(f"[train] 预计更新次数={updates}")

    for update in range(start_update, start_update + updates):
        buffer = RolloutBuffer(rollout_steps, num_envs, obs_dim, action_dim, device)
        norm_obs = obs_rms.normalize(obs)

        for step in range(rollout_steps):
            global_step += num_envs
            obs_t = torch.as_tensor(norm_obs, dtype=torch.float32, device=device)

            with torch.no_grad():
                actions_t, log_probs_t, _, values_t = model.get_action_and_value(obs_t)

            actions = actions_t.cpu().numpy()
            next_obs_list = []
            rewards_list = []
            dones_list = []

            for i, env in enumerate(envs):
                n_obs, reward, done, _ = env.step(actions[i])
                episode_returns[i] += reward
                episode_lengths[i] += 1
                if done:
                    completed_returns.append(float(episode_returns[i]))
                    completed_lengths.append(int(episode_lengths[i]))
                    episode_returns[i] = 0.0
                    episode_lengths[i] = 0
                    n_obs = env.reset()
                next_obs_list.append(n_obs)
                rewards_list.append(reward)
                dones_list.append(done)

            next_obs = np.stack(next_obs_list, axis=0)
            obs_rms.update(next_obs)

            buffer.obs[step].copy_(obs_t)
            buffer.actions[step].copy_(actions_t)
            buffer.log_probs[step].copy_(log_probs_t)
            buffer.rewards[step].copy_(torch.as_tensor(rewards_list, dtype=torch.float32, device=device))
            buffer.dones[step].copy_(torch.as_tensor(dones_list, dtype=torch.float32, device=device))
            buffer.values[step].copy_(values_t)
            obs = next_obs
            norm_obs = obs_rms.normalize(obs)

        # GAE
        with torch.no_grad():
            last_obs_t = torch.as_tensor(norm_obs, dtype=torch.float32, device=device)
            last_values = model.get_value(last_obs_t)
        last_dones = torch.as_tensor(dones_list, dtype=torch.float32, device=device)
        buffer.compute_gae(last_values, last_dones, ppo_cfg["gamma"], ppo_cfg["gae_lambda"])

        # PPO 更新
        metrics = ppo_update(model, optimizer, buffer, ppo_cfg)

        # 统计
        if completed_returns:
            mean_return = float(np.mean(completed_returns[-20:]))
            mean_length = float(np.mean(completed_lengths[-20:]))
        else:
            mean_return = float(np.mean(episode_returns))
            mean_length = float(np.mean(episode_lengths))

        fps = int(global_step / max(time.time() - start_time, 1e-6))
        print(
            f"upd={update:04d} step={global_step:09d} "
            f"ret={mean_return:7.2f} len={mean_length:5.0f} fps={fps:5d} "
            f"pi={metrics['policy_loss']:+.3f} vf={metrics['value_loss']:.3f} "
            f"ent={metrics['entropy']:.3f} kl={metrics['approx_kl']:.5f}"
        )

        # 保存检查点
        save_interval = ppo_cfg.get("save_interval", 10)
        if update % save_interval == 0:
            save_checkpoint(
                model_dir / f"checkpoint_{update}.pt",
                model, optimizer, obs_rms, config, update, global_step,
            )

    # 保存最终模型
    final_path = model_dir / "checkpoint_final.pt"
    save_checkpoint(final_path, model, optimizer, obs_rms, config, update, global_step)
    print(f"[train] 训练完成! 最终模型: {final_path}")
    for env in envs:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="训练 Unitree G1 行走 (PPO)")
    parser.add_argument("--config", type=str, default=str(_PROJECT_ROOT / "config.yaml"),
                        help="配置文件路径")
    parser.add_argument("--total-timesteps", type=int, default=None,
                        help="总训练步数 (覆盖配置文件)")
    parser.add_argument("--num-envs", type=int, default=None,
                        help="并行环境数 (覆盖配置文件)")
    parser.add_argument("--rollout-steps", type=int, default=None,
                        help="每次 rollout 步数 (覆盖配置文件)")
    parser.add_argument("--resume", type=str, default=None,
                        help="从检查点继续训练")
    parser.add_argument("--cpu", action="store_true",
                        help="强制使用 CPU")
    args = parser.parse_args()
    train(args)
