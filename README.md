# Unitree G1 行走控制 — 双阶段实现

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![SB3](https://img.shields.io/badge/SB3-2.0+-orange)
![MuJoCo](https://img.shields.io/badge/MuJoCo-3.0+-green)

基于 **PPO 算法**实现 **Unitree G1 人形机器人行走控制**，分两个阶段：

## 方案

| 阶段 | 内容 | 目标 |
|------|------|------|
| **Phase 1** | 用 Stable-Baselines3 PPO 训练 | ✓ 验证环境和奖励函数正确 |
| **Phase 2** | 替换为自定义 PPO 实现 | ✓ 理解算法细节，展示深度 |

先用成熟库跑通，再自己重写——这是工业界建立 baselines 的标准做法。

## 项目结构

```
robot/
├── train.py              # Phase 2: 自定义 PPO 训练
├── train_sb3.py          # Phase 1: SB3 PPO 训练
├── evaluate.py           # 评估 + 视频录制
├── config.yaml           # 训练配置 (两阶段共用)
├── rl/
│   ├── env.py            # G1 MuJoCo 行走环境
│   ├── gym_env.py        # Gymnasium 包装器 (供 SB3 使用)
│   ├── ppo.py            # Phase 2: 自定义 PPO 算法
│   └── __init__.py
├── resources/unitree_g1/ # 机器人模型 (XML + STL)
└── outputs/              # 模型保存位置
```

## 安装

```bash
pip install -r requirements.txt
```

## Phase 1: SB3 PPO 训练（快速验证）

```bash
# 训练 (8 并行环境，1000 万步)
python train_sb3.py --num-envs 8

# 自定义步数
python train_sb3.py --total-timesteps 5000000

# 评估已训练的模型
python train_sb3.py --eval --resume outputs/models/sb3_ppo_final.zip
```

SB3 会自动处理观测归一化、向量化环境、tensorboard 日志等。
模型保存在 `outputs/models/sb3_ppo_final.zip`。

## Phase 2: 自定义 PPO（理解算法细节）

```bash
# 训练
python train.py --num-envs 8

# 断点续训
python train.py --resume outputs/models/checkpoint_10.pt
```

## 录制视频（两阶段通用）

```bash
# Phase 1 模型录视频
python evaluate.py outputs/models/sb3_ppo_final.zip  --video g1_walking.mp4

# Phase 2 模型录视频
python evaluate.py outputs/models/checkpoint_final.pt --video g1_walking.mp4

# 录成 GIF (适合简历)
python evaluate.py --format gif --video walk.gif outputs/models/sb3_ppo_final.zip
```

## 技术细节

### 观测 (104维)
机体速度(3) + 角速度(3) + 重力(3) + 指令(2) + 关节位置(29) + 关节速度(29) + 上一动作(29) + 脚部接触(2) + 步态相位(2) + 高度/直立(2)

### 动作 (29维)
各关节位置偏移 [-1, 1] → 关节角度

### 奖励函数
速度跟踪 + 直立 + 高度 + 步态 + 摆动离地 − 动作率 − 抖动 − 侧滑

### PPO 超参数
gamma=0.99, gae_lambda=0.95, lr=3e-4, clip=0.2, hidden=256
