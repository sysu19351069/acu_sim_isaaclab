from __future__ import annotations

import os

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.utils import configclass

from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from tasks.common_config import CameraBaseCfg  # isort: skip

project_root = os.environ.get("PROJECT_ROOT")


@configclass
class AcuClinicalSceneCfg(InteractiveSceneCfg):
    """针灸机器人临床场景配置（基于集成 organs.usd 手术场景）

    假设：
    - 手术操作房间、手术床、病人模型等均集成在一个 organs.usd 文件中；
    - 该 USD 内部包含子 prim：OR_Room、Operating_table、organ_shaders、table_shaders、models_topo_blender 等；
    - 本配置将该 organs.usd 作为一个整体场景实例挂载到 /World/envs/env_*/OR_Scene 下。

    另外：
    - 在病人模型上的针刺靶点处放置一个小标记物（acu_target），
    - 在针尖处放置一个小标记物（acu_tip），用于计算针尖位置。
    """

    # 1. 集成手术场景（OR_Room + Operating_table + 病人模型等）
    #    请将 usd_path 指向你的 organs.usd 文件路径
    # or_scene = AssetBaseCfg(
    #     prim_path="/World/envs/env_.*/OR_Scene",
    #     init_state=AssetBaseCfg.InitialStateCfg(
    #         pos=[0.0, 0.0, 0.0],
    #         rot=[1.0, 0.0, 0.0, 0.0],
    #     ),
    #     spawn=UsdFileCfg(
    #         usd_path=f"{project_root}/assets/objects/organs/organs.usd",
    #         rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=False, rigid_body_enabled=True),
    #     ),
    # )
    or_scene = AssetBaseCfg(
        prim_path="/World/envs/env_.*/OR_Scene",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=[0.0, 0.0, 0.0],
            rot=[1.0, 0.0, 0.0, 0.0],
        ),
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{project_root}/assets/objects/organs/organs.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True)

            # activate_contact_sensors = True,  # 激活接触传感器以检测碰撞

            # # 1️⃣ 刚体属性（PhysX → Rigid Body）
            # rigid_props=sim_utils.RigidBodyPropertiesCfg(
            #     rigid_body_enabled=True,
            #     kinematic_enabled=True,     # 医疗场景推荐：不被针推着跑
            #     disable_gravity=True
            # ),

            # # 2️⃣ 碰撞器（PhysX → Colliders）
            # collision_props=sim_utils.CollisionPropertiesCfg(
            #     collision_enabled=True
            # ),
        ),
    )

    patient = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Patient",

        spawn=UsdFileCfg(
            usd_path=f"{project_root}/assets/objects/organs/patient.usd",
            activate_contact_sensors = True,  # 激活接触传感器以检测碰撞
            # 1️⃣ 刚体属性
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                rigid_body_enabled=True,
                kinematic_enabled=True,   # 病人不被针推着跑（强烈推荐）
                disable_gravity=True
            ),

            # 2️⃣ 碰撞器
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True
            ),

            # scale=(0.25, 0.25, 0.25),

            # # 3️⃣ 物理材质（不回弹 + 有摩擦）
            # physics_material=sim_utils.PhysicsMaterialCfg(
            #     dynamic_friction=0.3,
            #     restitution=0.0
            # ),
        ),

        # # 4️⃣ 初始位姿（和你 UI 里完全对应）
        # init_state=RigidObjectCfg.InitialStateCfg(
        #     pos=(-37.0, 37.0, 59.0),
        #     rot=(0.7071068, 0.7071068, 0.0, 0.0),  # X 轴 90° 的四元数
        # ),

        # 4️⃣ 初始位姿（和你 UI 里完全对应）
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(1, 0.0, 0.0, 0.0),  # X 轴 90° 的四元数
        ),
    )

    # 1.5 桌子（PackingTable）：用于放置针灸机器人
    packing_table = AssetBaseCfg(
        prim_path="/World/envs/env_.*/PackingTable",
        init_state=AssetBaseCfg.InitialStateCfg(
            # 如需和 organs.usd 对齐，请按实际坐标再微调
            pos=[0.8, 0.0, 0.3],
            rot=[0.7071, 0.0, 0.0, 0.7071],
        ),
        spawn=UsdFileCfg(
            usd_path=f"{project_root}/assets/objects/PackingTable/PackingTable.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
        ),
    )

    # 2. 针刺目标标记（acu_target）：放在病人模型上的某个靶点附近
    #    位置需要根据 organs.usd 中病人/器官的实际坐标进行微调。
    acu_target = RigidObjectCfg(
        prim_path="/World/envs/env_.*/AcuTarget",
        init_state=RigidObjectCfg.InitialStateCfg(
            # 下面的坐标是示例：假设手术床中心在 (0.0, 0.0, 0.0) 附近，病人上表面略高
            pos=[0.3, 0.0, 0.9],
            rot=[1.0, 0.0, 0.0, 0.0],
        ),
        spawn=sim_utils.SphereCfg(
            radius=0.01,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.01),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0), metallic=0.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="max",
                restitution_combine_mode="min",
                static_friction=0.5,
                dynamic_friction=0.5,
                restitution=0.0,
            ),
        ),
    )

    # 3. 针尖标记（acu_tip）：默认放在机器人工作区上方，任务中可通过 MDP 将其附着到针尖 link
    acu_tip = RigidObjectCfg(
        prim_path="/World/envs/env_.*/AcuTip",
        init_state=RigidObjectCfg.InitialStateCfg(
            # 下面的坐标是假定针灸机器人基座靠近手术床一侧，可根据实际 URDF/摆放调整
            pos=[-0.3, 0.0, 1.0],
            rot=[1.0, 0.0, 0.0, 0.0],
        ),
        spawn=sim_utils.SphereCfg(
            radius=0.005,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.005),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0), metallic=0.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="max",
                restitution_combine_mode="min",
                static_friction=0.5,
                dynamic_friction=0.5,
                restitution=0.0,
            ),
        ),
    )

    # 4. 场景光照（如果 organs.usd 内已有光源，可按需删除或保留为补光）
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )

    # 5. 世界相机（房间一角俯视 OR 场景，可用于全局观测）
    world_camera = CameraBaseCfg.get_camera_config(
        prim_path="/World/PerspectiveCamera",
        pos_offset=(-1.5, 3.0, 2.0),
        rot_offset=(-0.2, 0.2, 0.7, -0.7),
        focal_length=16.5,
    )
