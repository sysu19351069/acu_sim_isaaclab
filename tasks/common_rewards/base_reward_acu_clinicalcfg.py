from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# 全局缓存 DDS 实例（与 base_reward_pickplace_cylindercfg 相同通道 "rewards"）
_rewards_dds = None
_dds_initialized = False


def _get_rewards_dds_instance():
    """延迟初始化奖励 DDS 通道（key="rewards"）。"""
    global _rewards_dds, _dds_initialized

    if not _dds_initialized or _rewards_dds is None:
        try:
            # 动态导入 DDS 模块
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "dds"))
            from dds.dds_master import dds_manager

            _rewards_dds = dds_manager.get_object("rewards")
            print("[Acu Rewards] DDS communication instance obtained")

            # 注册清理函数
            import atexit

            def cleanup_dds():
                try:
                    if _rewards_dds:
                        dds_manager.unregister_object("rewards")
                        print("[Acu Rewards] DDS communication closed correctly")
                except Exception as e:
                    print(f"[Acu Rewards] Error closing DDS: {e}")

            atexit.register(cleanup_dds)

        except Exception as e:
            print(f"[Acu Rewards] Failed to get DDS instance: {e}")
            _rewards_dds = None

        _dds_initialized = True

    return _rewards_dds


def compute_reward(
    env: ManagerBasedRLEnv,
    # 针尖和目标点在 scene 中的配置名称，需在具体任务 cfg 中保证存在
    tip_cfg: SceneEntityCfg = SceneEntityCfg("acu_tip"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("acu_target"),
    # 深度（沿 z 轴）目标值范围
    target_min_depth: float = 0.01,
    target_max_depth: float = 0.03,
    # 权重
    w_dist: float = 1.0,
    w_depth: float = 0.5,
    w_smooth: float = 0.001,
) -> torch.Tensor:
    """针灸临床场景奖励函数。

    设计思路：
    - 主要关心针尖与目标点的距离是否接近（横向偏差）
    - 以及针尖在 z 方向上的“深度”是否落在一个合理区间内
    - 可选增加关节速度惩罚作为平滑项

    返回: [num_envs] 的 reward 张量。
    """

    # 支持 env 内部 reward 频率缩放（与原 pickplace 奖励保持一致）
    interval = getattr(env, "_reward_interval", 1) or 1
    counter = getattr(env, "_reward_counter", 0)
    last = getattr(env, "_reward_last", None)
    if interval > 1 and last is not None and counter % interval != 0:
        env._reward_counter = counter + 1
        return last

    device = env.device

    # 1. 从场景中获取针尖和目标两个刚体/标记物（RigidObject 或其它支持 root_pos_w 的实体）
    try:
        tip_obj: RigidObject = env.scene[tip_cfg.name]
        target_obj: RigidObject = env.scene[target_cfg.name]
    except KeyError as e:
        # 配置不完整时直接返回 0 奖励，避免崩溃
        print(f"[Acu Rewards] Scene entity missing: {e}")
        reward = torch.zeros(env.num_envs, device=device, dtype=torch.float)
        env._reward_last = reward
        env._reward_counter = counter + 1
        return reward

    tip_pos = tip_obj.data.root_pos_w  # [B,3]
    target_pos = target_obj.data.root_pos_w  # [B,3]

    # 2. 计算针尖与目标点的水平平面距离（x,y）
    diff_xy = tip_pos[:, :2] - target_pos[:, :2]
    dist_xy = torch.norm(diff_xy, dim=1)  # [B]

    # 3. 计算“深度”奖励：针尖 z 相对目标 z 的差值
    depth = tip_pos[:, 2] - target_pos[:, 2]  # >0 表示比目标更深

    # 深度处在 [target_min_depth, target_max_depth] 区间最好
    depth_center = 0.5 * (target_min_depth + target_max_depth)
    depth_half_range = 0.5 * (target_max_depth - target_min_depth)
    # 归一化偏差，控制在 [-1,1] 左右
    depth_error_norm = (depth - depth_center) / (depth_half_range + 1e-6)

    # 4. 平滑项：关节速度 L2 范数惩罚（可选）
    try:
        joint_vel = env.scene["robot"].data.joint_vel  # [B, N]
        vel_norm = torch.norm(joint_vel, dim=1)
    except Exception:
        vel_norm = torch.zeros(env.num_envs, device=device)

    # 5. 组合奖励
    #   - 距离项: 越近越好 -> -dist_xy
    #   - 深度项: 希望 depth_error_norm 接近 0 -> -|depth_error_norm|
    #   - 平滑项: 惩罚速度 -> -vel_norm
    r_dist = -dist_xy
    r_depth = -torch.abs(depth_error_norm)
    r_smooth = -vel_norm

    reward = w_dist * r_dist + w_depth * r_depth + w_smooth * r_smooth

    # 6. 通过 DDS 通道发送奖励（与原 pickplace 奖励复用 "rewards" 通道）
    rewards_dds = _get_rewards_dds_instance()
    if rewards_dds is not None:
        try:
            rewards_dds.write_rewards_data(reward)
        except Exception as e:
            print(f"[Acu Rewards] Failed to write rewards to DDS: {e}")

    env._reward_last = reward
    env._reward_counter = counter + 1
    return reward
