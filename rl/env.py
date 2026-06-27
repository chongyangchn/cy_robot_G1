"""
Unitree G1 人形机器人 MuJoCo 行走环境

观测: 机体速度(3) + 角速度(3) + 重力(3) + 指令(2) +
      关节位置(29) + 关节速度(29) + 上一动作(29) +
      脚部接触(2) + 步态相位(2) + 高度/直立(2) = 104维
动作: 29维关节位置偏移 [-1, 1]
"""
from __future__ import annotations
import math
import numpy as np
import mujoco
from pathlib import Path
from typing import Tuple


def _quat_to_rotmat(q):
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w)],
        [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)],
    ], dtype=np.float32)


def _exp_reward(error, sigma):
    return float(np.exp(-(error * error) / (sigma * sigma)))


_PROJECT_ROOT = Path(__file__).resolve().parents[1]


class G1WalkingEnv:
    """Unitree G1 人形机器人 MuJoCo 行走环境"""

    def __init__(self, config, seed=0, render=False):
        self.cfg = config["env"]
        self.rng = np.random.default_rng(seed)
        self.render_enabled = render
        self.viewer = None

        xml_path = _PROJECT_ROOT / "resources" / "robots" / "unitree_g1" / "scene.xml"
        if not xml_path.exists():
            raise FileNotFoundError("模型不存在: " + str(xml_path))
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.dt = float(self.model.opt.timestep * self.cfg.get("frame_skip", 10))

        self.nu = int(self.model.nu)
        self.nq = int(self.model.nq)
        self.num_joints = self.nq - 7

        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "stand")
        if sid < 0:
            raise ValueError("缺少 keyframe 'stand'")
        self.default_qpos = self.model.key_qpos[sid].copy()
        self.default_ctrl = self.model.key_ctrl[sid].copy()

        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()
        finite = np.isfinite(self.ctrl_low) & np.isfinite(self.ctrl_high)
        self.ctrl_low = np.where(finite, self.ctrl_low, self.default_ctrl - 0.5)
        self.ctrl_high = np.where(finite, self.ctrl_high, self.default_ctrl + 0.5)

        self.left_foot_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
        self.right_foot_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
        self.torso_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "imu_in_torso")
        if min(self.left_foot_site, self.right_foot_site, self.torso_site) < 0:
            raise ValueError("缺少站点 left_foot / right_foot / imu_in_torso")

        self.left_foot_body = self.model.site_bodyid[self.left_foot_site]
        self.right_foot_body = self.model.site_bodyid[self.right_foot_site]

        self.action_dim = self.nu
        self.obs_dim = (3 + 3 + 3 + 2 + self.num_joints + self.num_joints
                        + self.nu + 2 + 2 + 2)

        self.step_count = 0
        self.prev_action = np.zeros(self.action_dim, dtype=np.float32)
        self.command = np.array([
            self.cfg.get("command_x", 0.25),
            0.0,
            self.cfg.get("command_yaw", 0.0),
        ], dtype=np.float32)

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.default_qpos
        self.data.qvel[:] = 0.0
        noise = self.cfg.get("reset_noise", 0.01)
        if noise > 0:
            self.data.qpos[7:] += self.rng.normal(0, noise, self.num_joints)
            self.data.qvel[6:] = self.rng.normal(0, 0.02, self.num_joints)
        self.data.ctrl[:] = self.default_ctrl
        mujoco.mj_forward(self.model, self.data)
        self.step_count = 0
        self.prev_action.fill(0.0)
        if self.cfg.get("randomize_commands", True):
            xr = self.cfg.get("command_x_range", [0.10, 0.45])
            yr = self.cfg.get("command_yaw_range", [-0.25, 0.25])
            self.command[0] = float(self.rng.uniform(*xr))
            self.command[2] = float(self.rng.uniform(*yr))
        return self._get_obs()

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        scale = self.cfg.get("action_scale", 0.18)
        arm_s = self.cfg.get("arm_scale", 0.35)
        target = self.default_ctrl + scale * action
        target[15:] = self.default_ctrl[15:] + arm_s * scale * action[15:]
        self.data.ctrl[:] = np.clip(target, self.ctrl_low, self.ctrl_high)
        for _ in range(self.cfg.get("frame_skip", 10)):
            mujoco.mj_step(self.model, self.data)
        self.step_count += 1
        reward, terms = self._compute_reward(action)
        terminated = self._check_termination()
        truncated = self.step_count >= self.cfg.get("episode_length", 1000)
        done = terminated or truncated
        if terminated:
            reward -= 15.0
        obs = self._get_obs()
        info = {"x_velocity": terms["x_velocity"], "command_x": float(self.command[0])}
        self.prev_action = action.copy()
        return obs, float(reward), bool(done), info

    def _get_obs(self):
        qp, qv = self.data.qpos, self.data.qvel
        rot = _quat_to_rotmat(qp[3:7])
        lv = rot.T @ qv[:3]
        aw = rot.T @ qv[3:6]
        gv = rot.T @ np.array([0, 0, -1], dtype=np.float32)
        jp = qp[7:] - self.default_qpos[7:]
        jv = qv[6:] * 0.05
        fc = self._get_foot_contacts()
        ph = self._get_phase()
        ht = float(qp[2]) - self.cfg.get("target_height", 0.79)
        up = self._get_upright()
        return np.concatenate([
            lv.astype(np.float32), aw.astype(np.float32), gv.astype(np.float32),
            self.command[[0, 2]].astype(np.float32), jp.astype(np.float32),
            jv.astype(np.float32), self.prev_action.astype(np.float32),
            fc.astype(np.float32),
            np.array([math.sin(ph), math.cos(ph)], dtype=np.float32),
            np.array([ht, up], dtype=np.float32),
        ])

    def _compute_reward(self, action):
        qp, qv = self.data.qpos, self.data.qvel
        rot = _quat_to_rotmat(qp[3:7])
        lv = rot.T @ qv[:3]
        aw = rot.T @ qv[3:6]
        x_vel = float(lv[0])
        v = _exp_reward(np.linalg.norm(lv[:2] - [self.command[0], 0]), 0.35)
        y = _exp_reward(float(aw[2] - self.command[2]), 0.45)
        up = self._get_upright()
        hr = _exp_reward(float(qp[2] - self.cfg.get("target_height", 0.79)), 0.12)
        phase = self._get_phase()
        ld = 1.0 if math.sin(phase) > 0 else 0.0
        fc = self._get_foot_contacts()
        gr = max(0.0, 1.0 - 0.5*(abs(fc[0]-ld) + abs(fc[1]-(1-ld))))
        lz = float(self.data.site_xpos[self.left_foot_site][2])
        rz = float(self.data.site_xpos[self.right_foot_site][2])
        sc = 0.0
        if fc[0] < 0.5: sc += _exp_reward(lz - 0.08, 0.08)
        if fc[1] < 0.5: sc += _exp_reward(rz - 0.08, 0.08)
        je = qp[7:] - self.default_qpos[7:]
        ar = float(np.mean(np.square(action - self.prev_action)))
        am = float(np.mean(np.square(action)))
        jv = float(np.mean(np.square(qv[6:])))
        le = float(np.mean(np.square(je[:12])))
        ue = float(np.mean(np.square(je[12:])))
        r = (2.5*v + 0.7*y + 1.25*max(0,up) + 0.8*hr + 0.25*gr + 0.15*sc + 0.05
             - 0.25*ar - 0.05*am - 0.4*le - 0.7*ue - 0.01*jv
             - 0.2*abs(float(lv[1])) - 0.1*(abs(float(aw[0]))+abs(float(aw[1]))))
        return float(r), {"reward": float(r), "vel_track": float(v), "x_velocity": x_vel}

    def _check_termination(self):
        h = float(self.data.qpos[2])
        hr = self.cfg.get("healthy_height_range", [0.58, 1.05])
        return h < hr[0] or h > hr[1] or self._get_upright() < self.cfg.get("terminate_upright", 0.55)

    def _get_upright(self):
        xmat = self.data.site_xmat[self.torso_site].reshape(3, 3)
        return float(np.dot(xmat[:, 2], np.array([0, 0, 1], dtype=np.float32)))

    def _get_foot_contacts(self):
        c = np.zeros(2, dtype=np.float32)
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            b1 = self.model.geom_bodyid[con.geom1]
            b2 = self.model.geom_bodyid[con.geom2]
            if b1 == self.left_foot_body or b2 == self.left_foot_body: c[0] = 1.0
            if b1 == self.right_foot_body or b2 == self.right_foot_body: c[1] = 1.0
        return c

    def _get_phase(self):
        return 2.0 * math.pi * (self.step_count * self.dt / self.cfg.get("gait_period", 0.8))

    def render(self):
        if not self.render_enabled:
            return
        if self.viewer is None:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self.viewer.sync()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
