# Unitree G1 行走控制 - PPO 从零实现

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red)
![MuJoCo](https://img.shields.io/badge/MuJoCo-3.0+-green)

基于 **PPO 算法**从零实现的 **Unitree G1 人形机器人行走控制**项目。

## 项目特点

- **从零实现 PPO** - 不依赖 stable-baselines3 等 RL 框架，完整实现 Actor-Critic、GAE、PPO-clip
- **真实机器人模型** - 使用宇树科技 Unitree G1 真机模型 (29 自由度)
- **云端可训** - MuJoCo 物理引擎 + PyTorch，可在 AutoDL 等云 GPU 平台训练
- **本地视频校验** - 离屏渲染，无需显示器也能录制行走视频

## 项目结构

```
robot/
├── train.py              # 训练入口
├── evaluate.py           # 评估 + 视频录制入口
├── config.yaml           # 训练配置
├── requirements.txt      # 依赖
├── rl/
│   ├── env.py            # G1 MuJoCo 行走环境
│   └── ppo.py            # PPO 算法 (ActorCritic, Buffer, GAE, 更新)
├── resources/
│   └── robots/unitree_g1/  # G1 机器人模型 (XML + STL)
├── outputs/              # 训练输出 (模型保存位置)
└── README.md
```

## 安装

```bash
pip install -r requirements.txt
```

依赖: `mujoco`, `torch`, `numpy`, `imageio`, `imageio-ffmpeg`, `pyyaml`

## 训练

```bash
# 使用默认配置训练 (1000 万步)
python train.py

# 自定义训练步数
python train.py --total-timesteps 5000000

# 使用 4 个并行环境
python train.py --num-envs 4

# 断点续训
python train.py --resume outputs/models/checkpoint_10.pt
```

训练过程中会实时打印奖励和损失，模型保存在 `outputs/models/`。

## 评估与视频录制 (无需显示器)

在云服务器上训练完成后，可以用离屏渲染录制行走视频：

```bash
# 录制 MP4 视频
python evaluate.py outputs/models/checkpoint_final.pt --video g1_walking.mp4

# 录制 GIF (文件小，适合简历)
python evaluate.py outputs/models/checkpoint_final.pt --format gif --video g1_walking.gif

# 录制 5 个 episode
python evaluate.py outputs/models/checkpoint_final.pt --episodes 5
```

视频保存在本地后，用播放器打开即可查看机器人的行走效果。

## 在 AutoDL 上运行

1. SSH 连接到 AutoDL 实例
2. 上传项目或 git clone
3. 安装依赖: `pip install -r requirements.txt`
4. 开始训练: `python train.py --num-envs 8`

建议使用 `screen` 保持训练在后台运行:
```bash
screen -S train        # 创建会话
python train.py ...    # 开始训练
# Ctrl+A, D 断开
screen -r train        # 重新连接
```

## 技术细节

### 观测空间 (104 维)
- 机体线速度 (3) + 角速度 (3) + 重力方向 (3)
- 速度指令 (2): 前向速度 + 偏航角速度
- 关节位置 (29) + 关节速度 (29)
- 上一帧动作 (29)
- 脚部接触 (2) + 步态相位 (2) + 高度/直立 (2)

### 动作空间 (29 维)
各关节位置偏移 [-1, 1]，映射到关节角度范围

### 奖励函数
- 速度跟踪 (指数奖励): 前向 + 偏航
- 直立奖励: 保持上身直立
- 高度奖励: 维持目标高度
- 步态奖励: 双脚交替着地
- 摆动离地: 摆动脚抬离地面
- 惩罚项: 动作变化率、关节偏差、抖动等

### PPO 超参数
- gamma=0.99, gae_lambda=0.95
- clip_epsilon=0.2, 学习率 3e-4
- 每轮 5 个 epoch, minibatch 大小 512
- 隐藏层 256 维, 正交初始化

## 许可

本项目仅供学习和研究使用。Unitree G1 模型文件版权归宇树科技所有。
