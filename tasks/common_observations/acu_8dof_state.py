# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0  
"""acu_8dof state
针灸机器人 8 DoF 状态导出与 DDS 发布工具。

- 提供关节名称列表：get_acu_joint_names
- 提供关节状态获取与 DDS 写入：get_acu_joint_states
- 复用 g1 实现中的 IMU 计算逻辑，以便上位机获得位姿+加速度+角速度。

注意：
1. 这里默认针灸机器人在 env.scene["robot"] 下，且关节顺序为 8DoF 串联：
   其中第 7 个关节为传动关节，其余为旋转关节。
2. 关节名称 joint1~joint8 为占位，请改成与你的 URDF / USD 中的真实名称。
3. DDS 对象名使用 "acu8"，需要在 dds_master 注册对应对象，并实现 write_robot_state 接口。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List
import os
import sys
import time

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# =========================
# 关节名定义
# =========================


def get_acu_joint_names() -> List[str]:
    """返回针灸机器人 8 个关节名称列表。

    请根据实际 URDF/USD 中的关节名修改此列表。
    当前为占位命名：joint1~joint8，其中 joint7 为传动关节。
    """

    return [
        "joint0",  # 旋转关节 1
        "joint1",  # 旋转关节 2
        "joint2",  # 旋转关节 3
        "joint3",  # 旋转关节 4
        "joint4",  # 旋转关节 5
        "joint5",  # 旋转关节 6
        "joint6",  # 传动关节
        "joint7",  # 旋转关节 8
    ]


# =========================
# DDS 相关与观测缓存
# =========================

from dds.dds_master import dds_manager

_acu_robot_dds = None
_dds_initialized = False

# 观测与 DDS 限速缓存
_obs_cache = {
    "device": None,
    "batch": None,
    "joint_idx_t": None,
    "joint_idx_batch": None,
    "pos_buf": None,
    "vel_buf": None,
    "torque_buf": None,
    "combined_buf": None,
    "dds_last_ms": 0,
    "dds_min_interval_ms": 20,  # 50 Hz
}

# IMU 加速度缓存（直接复用 g1_29dof_state 的逻辑）
_imu_acc_cache = {
    "prev_vel": None,
    "dt": 0.01,
    "initialized": False,
}


def _get_acu_robot_dds_instance():
    """延迟获取针灸机器人 DDS 实例。

    这里假定 dds_master 中注册名为 "acu8" 的对象，
    且提供 write_robot_state(pos, vel, torque, imu) 方法。

    重要：不要在这里动态修改 sys.path 再导入 dds.dds_master。
    否则容易导致模块被重复加载，出现多个 dds_manager 实例，
    从而表现为“注册过但 get_object 取不到（objects 为空）”。
    """

    global _acu_robot_dds, _dds_initialized

    if not _dds_initialized or _acu_robot_dds is None:
        try:
            obj = dds_manager.get_object("acu8")
            if obj is None:
                # dds_manager.get_object 会打印一次 not found。
                # 这里不再重复刷屏，直接禁用。
                _acu_robot_dds = None
            else:
                _acu_robot_dds = obj
                print("[acu_state] Acupuncture robot DDS instance obtained (key='acu8')")

        except Exception as e:
            print(f"[acu_state] Failed to get acupuncture robot DDS instance: {e}")
            _acu_robot_dds = None

        _dds_initialized = True

    return _acu_robot_dds


# =========================
# 关节状态读取 + DDS 写入
# =========================


def get_acu_joint_states(env: ManagerBasedRLEnv, enable_dds: bool = True) -> torch.Tensor:
    """获取针灸机器人 8DoF 关节状态（位置、速度、力矩），并可选写入 DDS。

    返回张量形状: [batch, 8*3] = [q(8), dq(8), tau(8)]
    """

    # 所有关节的数据（假定 env.scene["robot"] 是针灸机器人）
    data = env.scene["robot"].data
    joint_pos = data.joint_pos  # [B, N]
    joint_vel = data.joint_vel  # [B, N]
    joint_torque = data.applied_torque  # [B, N]

    device = joint_pos.device
    batch = joint_pos.shape[0]

    # 根据关节名获得索引
    joint_names = list(data.joint_names)
    acu_joint_names = get_acu_joint_names()

    try:
        idx_list = [joint_names.index(name) for name in acu_joint_names]
    except ValueError as e:
        print(f"[acu_state] Joint name mismatch, please check acu_8dof_state.get_acu_joint_names(): {e}")
        # 回退：如果索引失败，返回全部 joint 状态
        return torch.cat([joint_pos, joint_vel, joint_torque], dim=1)

    idx_t = torch.tensor(idx_list, dtype=torch.long, device=device)
    n = idx_t.numel()

    global _obs_cache
    # 若设备变化或还未初始化，更新缓存
    if _obs_cache["device"] != device or _obs_cache["joint_idx_t"] is None:
        _obs_cache["joint_idx_t"] = idx_t
        _obs_cache["device"] = device
        _obs_cache["batch"] = None

    idx_t = _obs_cache["joint_idx_t"]

    # 预分配 / 复用 batch 形状索引和缓冲
    if _obs_cache["batch"] != batch or _obs_cache["joint_idx_batch"] is None:
        _obs_cache["joint_idx_batch"] = idx_t.unsqueeze(0).expand(batch, n)
        _obs_cache["pos_buf"] = torch.empty(batch, n, device=device, dtype=joint_pos.dtype)
        _obs_cache["vel_buf"] = torch.empty(batch, n, device=device, dtype=joint_pos.dtype)
        _obs_cache["torque_buf"] = torch.empty(batch, n, device=device, dtype=joint_pos.dtype)
        _obs_cache["combined_buf"] = torch.empty(batch, n * 3, device=device, dtype=joint_pos.dtype)
        _obs_cache["batch"] = batch

    idx_batch = _obs_cache["joint_idx_batch"]
    pos_buf = _obs_cache["pos_buf"]
    vel_buf = _obs_cache["vel_buf"]
    torque_buf = _obs_cache["torque_buf"]
    combined_buf = _obs_cache["combined_buf"]

    # 按索引截取 8 个关节的状态
    try:
        torch.gather(joint_pos, 1, idx_batch, out=pos_buf)
        torch.gather(joint_vel, 1, idx_batch, out=vel_buf)
        torch.gather(joint_torque, 1, idx_batch, out=torque_buf)
    except TypeError:
        pos_buf.copy_(torch.gather(joint_pos, 1, idx_batch))
        vel_buf.copy_(torch.gather(joint_vel, 1, idx_batch))
        torque_buf.copy_(torch.gather(joint_torque, 1, idx_batch))

    combined_buf[:, 0:n].copy_(pos_buf)
    combined_buf[:, n : 2 * n].copy_(vel_buf)
    combined_buf[:, 2 * n : 3 * n].copy_(torque_buf)

    # DDS 写入（限速）
    if enable_dds and combined_buf.shape[0] > 0:
        try:
            now_ms = int(time.time() * 1000)
            if now_ms - _obs_cache["dds_last_ms"] >= _obs_cache["dds_min_interval_ms"]:
                acu_robot_dds = _get_acu_robot_dds_instance()
                if acu_robot_dds:
                    imu_data = get_acu_imu_data(env)
                    if imu_data.shape[0] > 0:
                        acu_robot_dds.write_robot_state(
                            pos_buf[0].contiguous().cpu().numpy(),
                            vel_buf[0].contiguous().cpu().numpy(),
                            torque_buf[0].contiguous().cpu().numpy(),
                            imu_data[0].contiguous().cpu().numpy(),
                        )
                        _obs_cache["dds_last_ms"] = now_ms
        except Exception as e:
            print(f"[acu_state] Error writing robot state to DDS: {e}")

    return combined_buf


# =========================
# IMU 相关工具（直接复用 g1_29dof_state 实现逻辑）
# =========================


def quat_to_rot_matrix(q: torch.Tensor) -> torch.Tensor:
    """四元数转旋转矩阵，q 形状 [B,4]，假定 (w,x,y,z)。"""

    w = q[:, 0:1]
    x = q[:, 1:2]
    y = q[:, 2:3]
    z = q[:, 3:4]

    ww = w * w
    xx = x * x
    yy = y * y
    zz = z * z
    wx = w * x
    wy = w * y
    wz = w * z
    xy = x * y
    xz = x * z
    yz = y * z

    r00 = ww + xx - yy - zz
    r01 = 2 * (xy - wz)
    r02 = 2 * (xz + wy)

    r10 = 2 * (xy + wz)
    r11 = ww - xx + yy - zz
    r12 = 2 * (yz - wx)

    r20 = 2 * (xz - wy)
    r21 = 2 * (yz + wx)
    r22 = ww - xx - yy + zz

    R = torch.cat(
        [
            torch.cat([r00, r01, r02], dim=1).unsqueeze(1),
            torch.cat([r10, r11, r12], dim=1).unsqueeze(1),
            torch.cat([r20, r21, r22], dim=1).unsqueeze(1),
        ],
        dim=1,
    )

    return R.view(-1, 3, 3)


def ensure_quat_w_first(quat: torch.Tensor, assume_w_first: bool | None = None) -> torch.Tensor:
    """保证四元数为 (w,x,y,z) 排列。

    - assume_w_first=True: 直接返回
    - assume_w_first=False: 认为输入 (x,y,z,w)，重排
    - None: 简单启发式检查第 0/3 维绝对值均值，推断 w 位置
    """

    if assume_w_first is True:
        return quat
    if assume_w_first is False:
        return torch.cat([quat[:, 3:4], quat[:, 0:3]], dim=1)

    mean0 = torch.mean(torch.abs(quat[:, 0]))
    mean3 = torch.mean(torch.abs(quat[:, 3]))
    if mean0 > 0.9:
        return quat
    if mean3 > 0.9:
        return torch.cat([quat[:, 3:4], quat[:, 0:3]], dim=1)
    return quat


def get_acu_imu_data(env: ManagerBasedRLEnv, use_torso_imu: bool = True, quat_w_first: bool | None = None) -> torch.Tensor:
    """获取针灸机器人 IMU 数据，形状 [B,13] = pos(3) | quat(wxyz,4) | acc_body(3) | gyro_body(3)。"""

    data = env.scene["robot"].data
    global _imu_acc_cache

    # --- dt ---
    dt = _imu_acc_cache["dt"]
    try:
        if hasattr(env, "physics_dt"):
            dt = float(env.physics_dt)
        elif hasattr(env, "step_dt"):
            dt = float(env.step_dt)
        elif hasattr(env, "dt"):
            dt = float(env.dt)
    except Exception:
        pass
    if dt <= 0:
        dt = _imu_acc_cache["dt"]

    # --- pose & vel ---
    if use_torso_imu:
        try:
            body_names = data.body_names
            imu_idx = body_names.index("imu_in_torso")
            body_pose = data.body_link_pose_w  # [B,N,7]
            body_vel = data.body_link_vel_w  # [B,N,6]
            pos = body_pose[:, imu_idx, :3]
            quat = body_pose[:, imu_idx, 3:7]
            lin_vel = body_vel[:, imu_idx, :3]
            ang_vel_world = body_vel[:, imu_idx, 3:6]
        except ValueError:
            use_torso_imu = False

    if not use_torso_imu:
        root_state = data.root_state_w  # [B,13]
        pos = root_state[:, :3]
        quat = root_state[:, 3:7]
        lin_vel = root_state[:, 7:10]
        ang_vel_world = root_state[:, 10:13]

    device = lin_vel.device if isinstance(lin_vel, torch.Tensor) else torch.device("cpu")
    quat = quat.to(device)
    lin_vel = lin_vel.to(device)
    ang_vel_world = ang_vel_world.to(device)

    # 初始化 prev_vel
    if _imu_acc_cache["prev_vel"] is None:
        _imu_acc_cache["prev_vel"] = lin_vel.clone().detach().to(device)
        _imu_acc_cache["initialized"] = False
    else:
        if _imu_acc_cache["prev_vel"].device != device:
            _imu_acc_cache["prev_vel"] = _imu_acc_cache["prev_vel"].to(device)

    a_world = (lin_vel - _imu_acc_cache["prev_vel"]) / dt

    g_world = torch.zeros_like(a_world)
    g_world[:, 2] = -9.81

    a_world_corrected = a_world - g_world

    quat_wxyz = ensure_quat_w_first(quat, assume_w_first=quat_w_first)

    R_body_to_world = quat_to_rot_matrix(quat_wxyz)
    R_world_to_body = R_body_to_world.transpose(1, 2)

    a_body = torch.bmm(R_world_to_body, a_world_corrected.unsqueeze(-1)).squeeze(-1)
    omega_body = torch.bmm(R_world_to_body, ang_vel_world.unsqueeze(-1)).squeeze(-1)

    if not _imu_acc_cache["initialized"]:
        a_body = torch.bmm(R_world_to_body, (-g_world).unsqueeze(-1)).squeeze(-1)
        _imu_acc_cache["initialized"] = True

    _imu_acc_cache["prev_vel"] = lin_vel.clone().detach()
    _imu_acc_cache["dt"] = dt

    imu_data = torch.cat([pos, quat_wxyz, a_body, omega_body], dim=1)
    return imu_data
