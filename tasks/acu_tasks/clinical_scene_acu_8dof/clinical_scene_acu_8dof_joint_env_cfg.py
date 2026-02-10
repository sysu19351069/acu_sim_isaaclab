# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0  

import tempfile
import torch
from dataclasses import MISSING

import isaaclab.envs.mdp as base_mdp
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass
from isaaclab.sensors import ContactSensorCfg

# 针灸机器人专用 MDP 函数实现（需要在同目录下提供 acu_mdp.py）
from . import mdp

from tasks.common_config import CameraPresets, AcuRobotPresets  # isort: skip
from tasks.common_event.event_manager import SimpleEvent, SimpleEventManager
# from tasks.common_scene.base_scene_pickplace_cylindercfg import TableCylinderSceneCfg
from robots.unitree import ACUPUNCTURE_ROBOT_CFG

from tasks.common_scene.base_scene_acu_clinicalcfg import AcuClinicalSceneCfg


@configclass
class ObjectTableSceneCfg(AcuClinicalSceneCfg):
    """针灸机器人临床场景配置

    继承针灸临床基础场景，使用针灸 8DoF 串联机器人，
    并配置一个固定在机器人桌子上的世界相机和一个末端手眼相机。
    """

    # 5. 机器人配置：使用针灸机器人预设配置
    robot: ArticulationCfg = AcuRobotPresets.acu_8dof_base(
        # 与 AcuClinicalSceneCfg.packing_table 的位置对齐，并将 z 抬到桌面高度附近。
        # PackingTable init: pos=[0.0, 0.55, -0.2]，桌面高度会略高于 -0.2。
        # 这里先给一个保守值，避免机器人与桌面初始穿透；如需精确可再微调。
        init_pos=(0.55, 0.0, 1.3),
        init_rot=(0.0, 0.0, 0.0, 1.0),
    )

    # 6. 相机配置：针灸专用相机
    # 世界相机：安装在放置针灸机器人的桌子上方，俯视针灸场景
    world_camera = CameraPresets.acu_world_camera()
    # 手眼相机：安装在末端 link8 上，近距离观察针尖与穴位区域
    hand_eye_camera = CameraPresets.acu_hand_eye_camera()

    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/link8",

        # 只对病人模型产生触觉
        filter_prim_paths_expr=[
            "/World/envs/env_.*/Patient/models_topo_blender.*"
        ],

        # 更新频率（Hz）
        update_period=0.0,   # 0 = 每个物理 step 更新

        # 是否输出详细接触信息
        track_contact_points=True,
    )


@configclass
class ActionsCfg:
    """针灸机器人关节空间动作配置

    使用 8 个关节的直接关节角控制（position target）。
    这里 joint_names=[".*"] 先匹配全部关节，具体映射由 acu_mdp.JointPositionActionCfg 决定，
    后续可根据针灸 URDF 中的关节名在 acu_mdp 中做精细筛选和顺序定义。
    """

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=1.0,
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    """针灸机器人观测配置"""

    @configclass
    class PolicyCfg(ObsGroup):
        """策略观测组

        - 针灸机器人 8DoF 关节状态
        - （可选）针尖与目标点的相对位姿
        - 相机图像
        """

        # 针灸机器人关节状态
        acu_joint_state = ObsTerm(func=mdp.get_acu_joint_states)

        # 如需要，也可以加入针尖与目标点的相对位姿、力传感器等观测：
        # acu_tip_pose = ObsTerm(func=mdp.get_acu_tip_pose)

        # 相机图像观测（沿用现有实现）
        camera_image = ObsTerm(func=mdp.get_camera_image)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    # 策略观测组实例
    policy: PolicyCfg = PolicyCfg()


@configclass
class TerminationsCfg:
    """终止条件配置

    目前沿用与抓取任务类似的接口，实现在 acu_mdp.reset_object_estimate 中，
    你可以在该函数内根据针灸任务定义：
    - 是否完成（针尖到达/保持在某个靶点附近）
    - 是否失败（越界、碰撞等）
    """

    success = DoneTerm(func=mdp.reset_acu_estimate)


@configclass
class RewardsCfg:
    """奖励配置

    奖励函数在 acu_mdp.compute_reward 中实现，
    例如：负的针尖与目标点距离、姿态误差、平滑惩罚等。
    """

    reward = RewTerm(func=mdp.compute_reward, weight=1.0)


@configclass
class EventCfg:
    """事件配置

    这里保留与抓取任务类似的“重置物体”事件，
    你也可以在 acu_mdp.reset_root_state_uniform 中加入针灸特有的重置逻辑。
    """

    reset_object = EventTermCfg(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": [-0.05, 0.05],
                "y": [-0.05, 0.05],
            },
            "velocity_range": {},
            # 原先写成 object，但针灸场景中实际是 acu_target
            "asset_cfg": SceneEntityCfg("acu_target"),
        },
    )


@configclass
class ClinicalAcu8DoFJointEnvCfg(ManagerBasedRLEnvCfg):
    """针灸 8DoF 串联机器人临床场景关节控制环境配置

    - 场景：桌面 + 针灸机器人 + 目标/物体（沿用圆柱桌面场景，可按需扩展）
    - 动作：关节空间（8DoF）
    - 观测：关节状态 + 图像（+ 可选针尖位姿等）
    - 适合用于遥操作 / RL / 预训练等场景。
    """

    # 1. 场景设置
    scene: ObjectTableSceneCfg = ObjectTableSceneCfg(
        num_envs=1,
        env_spacing=2.5,
        replicate_physics=True,
    )

    # 2. 基本设置
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()

    # 3. MDP 管理器
    terminations: TerminationsCfg = TerminationsCfg()
    events = EventCfg()
    commands = None
    rewards: RewardsCfg = RewardsCfg()
    curriculum = None

    def __post_init__(self):
        # 通用设置
        self.decimation = 2
        self.episode_length_s = 20.0

        # 仿真设置
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 4
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 16 * 1024
        self.sim.physx.friction_correlation_distance = 0.00625

        # 创建事件管理器
        self.event_manager = SimpleEventManager()

        # 注册“只重置物体”事件
        self.event_manager.register(
            "reset_object_self",
            SimpleEvent(
                func=lambda env: base_mdp.reset_root_state_uniform(
                    env,
                    torch.arange(env.num_envs, device=env.device),
                    pose_range={"x": [-0.05, 0.05], "y": [0.0, 0.05]},
                    velocity_range={},
                    # 原先写成 object，但针灸场景中实际是 acu_target
                    asset_cfg=SceneEntityCfg("acu_target"),
                )
            ),
        )

        # 注册“重置整个场景”事件
        self.event_manager.register(
            "reset_all_self",
            SimpleEvent(
                func=lambda env: base_mdp.reset_scene_to_default(
                    env,
                    torch.arange(env.num_envs, device=env.device),
                )
            ),
        )