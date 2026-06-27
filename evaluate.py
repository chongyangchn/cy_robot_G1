"""
评估训练好的策略并录制视频 (离屏渲染，无需显示器)

用法:
  python evaluate.py outputs/models/checkpoint_final.pt
  python evaluate.py outputs/models/checkpoint_final.pt --video walk.mp4 --episodes 5
  python evaluate.py outputs/models/checkpoint_final.pt --format gif --video walk.gif
"""
from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path
import numpy as np
import torch
import yaml

# 添加项目根目录到 Python 路径
_PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_ROOT))

from rl.env import G1WalkingEnv
from rl.ppo import ActorCritic, RunningMeanStd, load_checkpoint


def evaluate(args):
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"检查点不存在: {checkpoint_path}")

    # 从检查点目录向上找 config.yaml
    config_path = _PROJECT_ROOT / "config.yaml"
    if not config_path.exists():
        config_path = checkpoint_path.parent.parent / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    env_cfg = config["env"]

    # 创建环境
    env = G1WalkingEnv(config, seed=42, render=False)

    # 加载模型
    obs_dim = env.obs_dim
    action_dim = env.action_dim
    hidden_size = config["ppo"].get("hidden_size", 256)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ActorCritic(obs_dim, action_dim, hidden_size).to(device)
    obs_rms = RunningMeanStd((obs_dim,))
    load_checkpoint(checkpoint_path, model, obs_rms=obs_rms, device=device)
    model.eval()

    print(f"[evaluate] 加载检查点: {checkpoint_path}")
    print(f"[evaluate] device={device}")

    # 设置视频录制
    import mujoco
    import imageio

    output_path = Path(args.video)
    if args.format == "gif":
        output_path = output_path.with_suffix(".gif")
    elif not output_path.suffix:
        output_path = output_path.with_suffix(".mp4")

    fps = args.fps
    width, height = args.width, args.height

    # MuJoCo 离屏渲染器
    renderer = mujoco.Renderer(env.model, width=width, height=height)
    renderer.camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
    renderer.camera.fixedcamid = 0
    renderer.camera.distance = 2.5
    renderer.camera.azimuth = 45
    renderer.camera.elevation = -20
    renderer.camera.lookat = np.array([0.0, 0.0, 0.5])

    writer = imageio.get_writer(
        str(output_path),
        fps=fps,
        codec="libx264" if output_path.suffix == ".mp4" else None,
        quality=8,
    )

    total_frames = 0
    num_episodes = args.episodes
    start_time = time.time()

    for ep in range(1, num_episodes + 1):
        obs = env.reset()
        ep_reward = 0.0
        step = 0

        while step < env.cfg.get("episode_length", 1000):
            # 策略推理
            norm_obs = obs_rms.normalize(obs)
            obs_t = torch.as_tensor(norm_obs[None, :], dtype=torch.float32, device=device)
            with torch.no_grad():
                action = model.act_deterministic(obs_t).squeeze(0).cpu().numpy()

            obs, reward, done, info = env.step(action)
            ep_reward += reward
            step += 1

            # 离屏渲染
            renderer.update_scene(env.data, camera="track" if hasattr(renderer.camera, 'fixedcamid') else None)
            try:
                frame = renderer.render()
                writer.append_data(frame)
                total_frames += 1
            except Exception:
                pass

            if done:
                x_vel = info.get("x_velocity", 0.0)
                print(f"  episode {ep}: reward={ep_reward:7.2f}  steps={step:4d}  "
                      f"x_vel={x_vel:.2f} m/s")
                break

    writer.close()
    elapsed = time.time() - start_time
    print(f"\n[完成] 视频已保存: {output_path.resolve()}")
    print(f"  {total_frames} 帧, {total_frames//fps} 秒 @ {fps}fps, 渲染耗时 {elapsed:.1f}s")

    renderer.close()
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="评估 Unitree G1 行走策略并录制视频")
    parser.add_argument("checkpoint", type=str, help="模型检查点路径 (*.pt)")
    parser.add_argument("--video", type=str, default="g1_walking.mp4", help="输出视频路径")
    parser.add_argument("--episodes", type=int, default=3, help="录制 episode 数")
    parser.add_argument("--fps", type=int, default=30, help="视频帧率")
    parser.add_argument("--width", type=int, default=1280, help="画面宽度")
    parser.add_argument("--height", type=int, default=720, help="画面高度")
    parser.add_argument("--format", choices=["mp4", "gif"], default="mp4", help="视频格式")
    args = parser.parse_args()
    evaluate(args)
