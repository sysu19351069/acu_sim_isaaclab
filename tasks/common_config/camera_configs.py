# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0  
"""
public camera configuration
include the basic configuration for different types of cameras, support scene-specific parameter customization
"""

from __future__ import annotations
import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
import os


@configclass
class CameraBaseCfg:
    """camera base configuration class
    
    provide the default configuration for different types of cameras, support scene-specific parameter customization
    """

    @classmethod
    def get_camera_config(
        cls,
        prim_path: str = "/World/envs/env_.*/Robot/d435_link/front_cam",
        update_period: float = 0.02,
        height: int = 480,
        width: int =  640,
        focal_length: float = 7.6,
        focus_distance: float = 400.0,
        horizontal_aperture: float = 20.0,
        clipping_range: tuple = (0.1, 1.0e5),
        pos_offset: tuple = (0, 0.0, 0),
        rot_offset: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        data_types: list = None,
        rot_offset_input: str = "ros",
    ) -> CameraCfg:
        """get the front camera configuration
        
        Args:
            prim_path: the path of the camera in the scene
            update_period: update period (seconds)
            height: image height (pixels)
            width: image width (pixels)
            focal_length: focal length
            focus_distance: focus distance
            horizontal_aperture: horizontal aperture
            clipping_range: clipping range (near clipping plane, far clipping plane)
            pos_offset: position offset (x, y, z)
            rot_offset: rotation offset quaternion
            data_types: data type list
            rot_offset_input: specifies the input convention for rot_offset
            
        Returns:
            CameraCfg: camera configuration
        """
        if data_types is None:
            data_types = ["rgb"]

        def _quat_wxyz_to_xyzw(q_wxyz: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
            w, x, y, z = q_wxyz
            return (x, y, z, w)

        def _quat_xyzw_to_wxyz(q_xyzw: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
            x, y, z, w = q_xyzw
            return (w, x, y, z)
    
        def _quat_mul_wxyz(
            a: tuple[float, float, float, float],
            b: tuple[float, float, float, float],
        ) -> tuple[float, float, float, float]:
            """Quaternion multiply in (w, x, y, z): return a ⊗ b."""
            aw, ax, ay, az = a
            bw, bx, by, bz = b
            return (
                aw * bw - ax * bx - ay * by - az * bz,
                aw * bx + ax * bw + ay * bz - az * by,
                aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw,
            )
    
        rot_xyzw = rot_offset

        if rot_offset_input.lower() in ("usd_ui", "ui", "usd"):
            # Isaac Sim 文档：
            # - Property 面板对 Camera prim 使用 USD axes: +Y up, -Z forward
            # - ROS axes: -Y up, +Z forward
            #
            # USD -> ROS 的轴变换等价于绕 X 轴旋转 180°（翻转 Y 和 Z）。
            # 即：q_ros = q_flipX(pi) ⊗ q_usd
            #
            # 同时：UI 常显示 quaternion 为 (w,x,y,z)，这里按 wxyz 接收。
            q_usd_wxyz = rot_offset
            q_flip_wxyz = (0.0, 1.0, 0.0, 0.0)  # RotX(pi) in wxyz
            # q_ros_wxyz = _quat_mul_wxyz(q_flip_wxyz, q_usd_wxyz)
            q_ros_wxyz = _quat_mul_wxyz(q_usd_wxyz, q_flip_wxyz)
            rot_xyzw = _quat_wxyz_to_xyzw(q_ros_wxyz)

        elif rot_offset_input.lower() in ("ros", "xyzw"):
            # rot_offset 已经是 ROS axes 的 (x,y,z,w)
            rot_xyzw = rot_offset

        elif rot_offset_input.lower() in ("wxyz",):
            # 用户提供的是 ROS axes 但按 (w,x,y,z) 排列
            rot_xyzw = _quat_wxyz_to_xyzw(rot_offset)

        else:
            raise ValueError(f"Unknown rot_offset_input='{rot_offset_input}'")

        return CameraCfg(
            prim_path=prim_path,
            update_period=update_period,
            height=height,
            width=width,
            data_types=data_types,
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=focal_length,
                focus_distance=focus_distance,
                horizontal_aperture=horizontal_aperture,
                clipping_range=clipping_range
            ),
            offset=CameraCfg.OffsetCfg(
                pos=pos_offset,
                rot=rot_xyzw,
                convention="ros"
            )
        )
    


@configclass
class CameraPresets:
    """camera preset configuration collection
    
    include the common camera configuration preset for different scenes
    """
    
    @classmethod
    def g1_front_camera(cls) -> CameraCfg:
        """front camera configuration"""
        return CameraBaseCfg.get_camera_config()
    @classmethod
    def h12_front_camera(cls) -> CameraCfg:
        """front camera configuration"""
        return CameraBaseCfg.get_camera_config(prim_path = "/World/envs/env_.*/Robot/camera_link/front_cam")
    @classmethod
    def g1_world_camera(cls) -> CameraCfg:
        """front camera configuration"""
        return CameraBaseCfg.get_camera_config(prim_path="/World/envs/env_.*/Robot/d435_link/PerspectiveCamera_robot",
                                                    pos_offset=(-0.9, 0.0, 0.0),
                                                    rot_offset=( -0.51292,0.51292,-0.48674, 0.48674),
                                                    focal_length = 12,
                                                    horizontal_aperture=27)
    @classmethod
    def h12_world_camera(cls) -> CameraCfg:
        """front camera configuration"""
        return CameraBaseCfg.get_camera_config(prim_path="/World/envs/env_.*/Robot/camera_link/PerspectiveCamera_robot",
                                                    pos_offset=(-0.9, 0.0, 0.0),
                                                    rot_offset=( -0.51292,0.51292,-0.48674, 0.48674),
                                                    focal_length = 12,
                                                    horizontal_aperture=27)
    @classmethod
    def left_gripper_wrist_camera(cls) -> CameraCfg:
        """left wrist camera configuration"""
        return CameraBaseCfg.get_camera_config(
            prim_path="/World/envs/env_.*/Robot/left_hand_base_link/left_wrist_camera",
            height=480,
            width=640,
            update_period=0.02,
            data_types=["rgb"],
            focal_length=12,
            focus_distance=400.0,
            horizontal_aperture=20.0,
            clipping_range=(0.1, 1.0e5),
            pos_offset=(0.02541028, 0.045, 0.135),
            rot_offset=(-0.34202, 0.93969, 0, 0),
        )
    @classmethod
    def right_gripper_wrist_camera(cls) -> CameraCfg:
        """right wrist camera configuration"""
        return CameraBaseCfg.get_camera_config(
            prim_path="/World/envs/env_.*/Robot/right_hand_base_link/right_wrist_camera",
            height=480,
            width=640,
            update_period=0.02,
            data_types=["rgb"],
            focal_length=12,
            focus_distance=400.0,
            horizontal_aperture=20.0,
            clipping_range=(0.1, 1.0e5),
            pos_offset=(-0.02541028, 0.045, 0.135),
            rot_offset=(-0.34202, 0.93969, 0, 0),
        ) 
    @classmethod
    def left_dex3_wrist_camera(cls) -> CameraCfg:
        """left wrist camera configuration"""
        return CameraBaseCfg.get_camera_config(
            prim_path="/World/envs/env_.*/Robot/left_hand_camera_base_link/left_wrist_camera",
            height=480,
            width=640,
            update_period=0.02,
            data_types=["rgb"],
            focal_length=12.0,
            focus_distance=400.0,
            horizontal_aperture=20.0,
            clipping_range=(0.1, 1.0e5),
            pos_offset=(-0.04012, -0.07441 ,0.15711),
            rot_offset=(0.00539,0.86024,0.0424, 0.50809),
        )
    @classmethod
    def right_dex3_wrist_camera(cls) -> CameraCfg:
        """right wrist camera configuration"""
        return CameraBaseCfg.get_camera_config(
            prim_path="/World/envs/env_.*/Robot/right_hand_camera_base_link/right_wrist_camera",
            height=480,
            width=640,
            update_period=0.02,
            data_types=["rgb"],
            focal_length=12.0,
            focus_distance=400.0,
            horizontal_aperture=20.0,
            clipping_range=(0.1, 1.0e5),
            pos_offset=(-0.04012, 0.07441 ,0.15711),
            rot_offset=(0.00539,0.86024,0.0424, 0.50809),
        ) 
    
    @classmethod
    def left_inspire_wrist_camera(cls) -> CameraCfg:
        """left wrist camera configuration"""
        return CameraBaseCfg.get_camera_config(
            prim_path="/World/envs/env_.*/Robot/left_hand_camera_base_link/left_wrist_camera",
            height=480,
            width=640,
            update_period=0.02,
            data_types=["rgb"],
            focal_length=12.0,
            focus_distance=400.0,
            horizontal_aperture=20.0,
            clipping_range=(0.1, 1.0e5),
            pos_offset=(-0.04012, -0.07441 ,0.15711),
            rot_offset=(0.00539,0.86024,0.0424, 0.50809),
        )
    @classmethod
    def right_inspire_wrist_camera(cls) -> CameraCfg:
        """right wrist camera configuration"""
        return CameraBaseCfg.get_camera_config(
            prim_path="/World/envs/env_.*/Robot/right_hand_camera_base_link/right_wrist_camera",
            height=480,
            width=640,
            update_period=0.02,
            data_types=["rgb"],
            focal_length=12.0,
            focus_distance=400.0,
            horizontal_aperture=20.0,
            clipping_range=(0.1, 1.0e5),
            pos_offset=(-0.04012, 0.07441 ,0.15711),
            rot_offset=(0.00539,0.86024,0.0424, 0.50809),
        )

    @classmethod
    def acu_world_camera(cls) -> CameraCfg:
        """Acupuncture robot world camera configuration

        支持直接粘贴 Isaac Sim UI（Property 面板）对 Camera prim 显示的 quaternion：
        - UI 对 Camera prim 显示为 USD axes: +Y up, -Z forward
        - 常见显示顺序为 (w,x,y,z)
        这里通过 rot_offset_input="usd_ui" 转换为 OffsetCfg(convention="ros") 需要的 ROS axes (x,y,z,w)。
        """
        return CameraBaseCfg.get_camera_config(
            prim_path="/World/envs/env_.*/AcuWorldCamera",
            height=480,
            width=640,
            update_period=0.02,
            data_types=["rgb"],
            focal_length=16.0,
            focus_distance=400.0,
            horizontal_aperture=27.0,
            clipping_range=(0.1, 1.0e5),
            pos_offset=(0.5, -0.4, 1.7),
            # 这里可直接填 Isaac Sim UI（Property 面板）复制出来的 quaternion（USD axes，通常 wxyz）
            rot_offset=(0.18301, 0.18301, 0.68301, 0.68301),
            rot_offset_input="usd_ui",
        )

    @classmethod
    def acu_hand_eye_camera(cls) -> CameraCfg:
        """Acupuncture robot hand-eye camera configuration

        安装在针灸机器人末端 link8 上的手眼相机，用于近距离观察针尖与穴位区域。
        注意：需要在针灸机器人 USD 中保证下面的 prim_path 父节点存在：
        /World/envs/env_*/Robot/link8
        如果实际末端 link 名称不同，请相应修改 prim_path。
        """
        return CameraBaseCfg.get_camera_config(
            prim_path="/World/envs/env_.*/Robot/link8/acu_hand_eye_camera",
            height=480,
            width=640,
            update_period=0.02,
            data_types=["rgb"],
            focal_length=12.0,
            focus_distance=400.0,
            horizontal_aperture=20.0,
            clipping_range=(0.05, 1.0e3),
            # 相机相对于 link8 略前、略上，具体数值可根据实际模型微调
            pos_offset=(0.0, 0.0, 0.05),
            rot_offset=(1.0, 0.0, 0.0, 0.0),
        )