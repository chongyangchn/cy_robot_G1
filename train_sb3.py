"""
Phase 1: 使用 Stable-Baselines3 PPO 训练 G1 行走

先验证环境和奖励正确，再替换为自定义 PPO。

用法:
  python train_sb3.py                          # 默认参数训练
  python train_sb3.py --total-timesteps 5000000 # 自定义步数
  python train_sb3.py --resume outputs/sb3_model.zip  # 续训
  python train_sb3.py --eval                    # 评估已训练的模型
"""
from __future__ import annotations
import argparse
from pathlib import Path
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parent


def train_sb3(args):
    """使用 SB3 PPO 训练"""
    # 加载配置
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    ppo_cfg = config["ppo"]

    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
    from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
    from stable_baselines3.common.env_util import make_vec_env
    from rl.gym_env import G1GymEnv

    num_envs = args.num_envs or ppo_cfg.get("num_envs", 8)
    total_steps = args.total_timesteps or ppo_cfg.get("total_timesteps", 10_000_000)

    output_dir = _PROJECT_ROOT / "outputs"
    model_dir = output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = output_dir / "tensorboard"
    tb_dir.mkdir(parents=True, exist_ok=True)

    # 创建向量化环境
    def make_env_fn(rank):
        def _init():
            return G1GymEnv(config, seed=ppo_cfg.get("seed", 42) + rank)
        return _init

    env = SubprocVecEnv([make_env_fn(i) for i in range(num_envs)])
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    # 创建评估环境 (单环境)
    eval_env = SubprocVecEnv([make_env_fn(999)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0)

    # 模型参数
    policy_kwargs = dict(
        net_arch=dict(pi=[256, 256, 128], vf=[256, 256, 128]),
    )

    if args.resume:
        # 续训
        model = PPO.load(args.resume, env=env)
        print(f"[SB3] 续训: {args.resume}")
    else:
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            n_steps=ppo_cfg.get("rollout_steps", 2048),
            batch_size=ppo_cfg.get("minibatch_size", 512),
            n_epochs=ppo_cfg.get("update_epochs", 5),
            gamma=ppo_cfg.get("gamma", 0.99),
            gae_lambda=ppo_cfg.get("gae_lambda", 0.95),
            clip_range=ppo_cfg.get("clip_coef", 0.2),
            ent_coef=ppo_cfg.get("entropy_coef", 0.005),
            vf_coef=ppo_cfg.get("value_coef", 0.5),
            max_grad_norm=ppo_cfg.get("max_grad_norm", 0.5),
            policy_kwargs=policy_kwargs,
            verbose=1,
            tensorboard_log=str(tb_dir),
            seed=ppo_cfg.get("seed", 42),
            device="auto",
        )

    # 回调: 保存检查点
    checkpoint_callback = CheckpointCallback(
        save_freq=ppo_cfg.get("save_interval", 10) * num_envs * ppo_cfg.get("rollout_steps", 2048),
        save_path=str(model_dir / "sb3_checkpoints"),
        name_prefix="g1_ppo",
    )
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(model_dir / "sb3_best"),
        log_path=str(tb_dir),
        eval_freq=num_envs * ppo_cfg.get("rollout_steps", 2048),
        n_eval_episodes=3,
        deterministic=True,
        verbose=1,
    )

    print(f"[SB3] 开始训练: total_timesteps={total_steps}, num_envs={num_envs}")
    print(f"[SB3] 日志: {tb_dir}")

    model.learn(
        total_timesteps=total_steps,
        callback=[checkpoint_callback, eval_callback],
        tb_log_name="g1_ppo",
        reset_num_timesteps=not bool(args.resume),
    )

    # 保存最终模型
    final_path = str(model_dir / "sb3_ppo_final")
    model.save(final_path)
    env.save(str(model_dir / "sb3_vec_normalize.pkl"))
    print(f"[SB3] 训练完成! 模型保存至: {final_path}.zip")

    env.close()
    eval_env.close()


def eval_sb3(args):
    """评估已训练的 SB3 模型"""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from rl.gym_env import G1GymEnv

    # 加载配置
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # 加载模型和归一化参数
    model_path = args.resume
    if model_path:
        model_dir = Path(model_path).parent
        vec_norm_path = model_dir / "sb3_vec_normalize.pkl"
        if not vec_norm_path.exists():
            vec_norm_path = None
    else:
        model_dir = _PROJECT_ROOT / "outputs" / "models"
        model_path = str(model_dir / "sb3_ppo_final.zip")
        vec_norm_path = model_dir / "sb3_vec_normalize.pkl"

    model = PPO.load(model_path)

    # 创建环境
    env = DummyVecEnv([lambda: G1GymEnv(config, seed=42)])
    if vec_norm_path and vec_norm_path.exists():
        env = VecNormalize.load(str(vec_norm_path), env)
        env.training = False
        env.norm_reward = False

    import time
    obs = env.reset()
    ep_reward = 0.0
    step = 0
    start = time.time()

    print(f"[SB3] 评估模型: {model_path}")
    for _ in range(1000):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
        ep_reward += float(reward[0])
        step += 1
        if done:
            x_vel = info[0].get("x_velocity", 0.0)
            print(f"  reward={ep_reward:7.2f}  steps={step:4d}  x_vel={x_vel:.2f} m/s")
            ep_reward = 0.0
            step = 0
            obs = env.reset()

    print(f"  评估耗时: {time.time() - start:.1f}s")
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 1: SB3 PPO 训练 G1 行走")
    parser.add_argument("--config", type=str, default=str(_PROJECT_ROOT / "config.yaml"))
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None, help="续训: sb3_model.zip 路径")
    parser.add_argument("--eval", action="store_true", help="评估模式 (需要 --resume)")
    args = parser.parse_args()

    if args.eval:
        eval_sb3(args)
    else:
        train_sb3(args)
