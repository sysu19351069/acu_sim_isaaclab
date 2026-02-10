from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def reset_acu_estimate(
    env: ManagerBasedRLEnv,
    tip_cfg: SceneEntityCfg = SceneEntityCfg("acu_tip"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("acu_target"),
    safe_radius: float = 0.05,
    max_depth: float = 0.04,
) -> torch.Tensor:
    """针灸临床任务终止条件。

    返回形状为 [num_envs] 的 bool 张量：
    - True 表示该 env 需要 reset（episode 结束）

    判定逻辑（最小版本）：
    - 如果针尖与目标点的水平距离 dist_xy 大于 safe_radius，或
    - 针尖在 z 方向相对目标点的深度 depth 大于 max_depth，
      则认为该条 env 需要结束（越界/过深）。
    """

    device = env.device

    try:
        tip_obj: RigidObject = env.scene[tip_cfg.name]
        target_obj: RigidObject = env.scene[target_cfg.name]
    except KeyError as e:
        # 如果场景还没挂上针尖/靶点实体，则不触发终止，返回全 False，避免训练直接崩
        print(f"[Acu Termination] Scene entity missing: {e}")
        return torch.zeros(env.num_envs, device=device, dtype=torch.bool)

    tip_pos = tip_obj.data.root_pos_w  # [B,3]
    target_pos = target_obj.data.root_pos_w  # [B,3]

    # 水平距离
    diff_xy = tip_pos[:, :2] - target_pos[:, :2]
    dist_xy = torch.norm(diff_xy, dim=1)  # [B]

    # 深度：>0 表示比目标更深
    depth = tip_pos[:, 2] - target_pos[:, 2]

    # 超出安全半径或深度超限 -> done
    out_of_region = (dist_xy > safe_radius) | (depth > max_depth)

    return out_of_region
