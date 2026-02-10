#!/usr/bin/env python3
"""简单测试脚本：创建并运行针灸 8DoF 临床任务环境

用法示例：
    python test_acu_env.py \
        --task Isaac-Clinical-Acu-8DoF-Joint \
        --device cpu --headless False

注意：
- 需要在 tasks/config/extension.toml 中已经注册好对应的 task 名字；
- 本脚本不使用 DDS、不创建控制器，只做 Gym 环境基本连通性测试。
"""

import os
import argparse

import gymnasium as gym
import torch

from isaaclab.app import AppLauncher


def parse_args():
    """解析命令行参数，并注入 AppLauncher 需要的参数。"""
    parser = argparse.ArgumentParser("Test Acupuncture 8DoF Clinical Env")

    # 自定义参数
    parser.add_argument(
        "--task",
        type=str,
        default="Isaac-Clinical-Acu-8DoF-Joint",
        help="针灸任务的 Gym 环境名（需在 extension.toml 中已注册）",
    )
    parser.add_argument("--steps", type=int, default=200, help="仿真步数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--num_envs", type=int, default=1, help="并行环境数量")

    # 动作生成模式：用于排查“无外部控制时抖动”
    # - zero: 全零动作（推荐用于资产/驱动稳定性检查）
    # - hold: 保持上一帧动作不变
    # - random: 每步随机采样动作（会导致明显抖动，仅用于连通性测试）
    parser.add_argument(
        "--action_mode",
        type=str,
        default="zero",
        choices=["zero", "hold", "random"],
        help="动作模式：zero/hold/random（默认zero，用于检查资产/驱动是否稳定）",
    )

    # 新增：机器人类型，用于对齐DDS/观测等组件的命名习惯
    parser.add_argument(
        "--robot_type",
        type=str,
        default="acu8",
        help="机器人类型标识（默认acu8）。用于DDS对象key选择/调试输出等。",
    )

    # 新增：DDS 相关开关（仿照 sim_main.py，但默认关闭，避免测试脚本意外占用DDS通道）
    parser.add_argument("--enable_dds", action="store_true", default=False, help="是否创建并启动DDS对象")
    parser.add_argument("--enable_dex1_dds", action="store_true", default=False, help="启用dex1/gripper DDS")
    parser.add_argument("--enable_dex3_dds", action="store_true", default=False, help="启用dex3 DDS")
    parser.add_argument("--enable_inspire_dds", action="store_true", default=False, help="启用inspire DDS")
    parser.add_argument("--enable_wholebody_dds", action="store_true", default=False, help="启用wholebody DDS命令")

    parser.add_argument(
        "--disable_auto_reset",
        action="store_true",
        default=True,
        help="测试脚本默认禁用episode结束后的env.reset()以避免PhysX对kinematic物体设置速度报错；"
        "如需恢复自动reset，请传 --disable_auto_reset False（或在代码中改默认）。",
    )

    parser.add_argument(
        "--or_scene_scale",
        type=float,
        default=0.001,
        help="缩放 OR_Scene 根prim的比例。用于将 organs.usd 的超大尺度缩回米尺度（建议0.001）。",
    )

    # 让 AppLauncher 添加它需要的所有 Isaac Lab / Kit 参数（包括 device/headless 等）
    AppLauncher.add_app_launcher_args(parser)

    args = parser.parse_args()

    # 与 IsaacLab 相机传感器初始化逻辑对齐：如果场景里会spawn相机，则必须启用 enable_cameras。
    # 这里默认帮用户打开（等价于命令行加 --enable_cameras），避免新手直接运行时报错。
    if not hasattr(args, "enable_cameras"):
        # 某些版本的AppLauncher参数名可能不同；这里保持兼容。
        args.enable_cameras = True
    else:
        args.enable_cameras = True

    return args


def main():
    args = parse_args()

    # 保证 PROJECT_ROOT 与 sim_main.py 一致
    project_root = os.path.dirname(os.path.abspath(__file__))
    os.environ["PROJECT_ROOT"] = project_root

    import pinocchio 
    # 使用和 sim_main.py 相同的方式启动 Isaac Lab 应用
    app_launcher = AppLauncher(args)
    sim_app = app_launcher.app

    # 在 App 启动之后再导入依赖 omni.* 的模块
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    import tasks  # 触发任务注册

    # 解析环境配置
    print(f"[test_acu_env] Parsing env cfg for task: {args.task}")
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env_cfg.env_name = args.task
    env_cfg.seed = args.seed

    # 创建环境
    print("[test_acu_env] Creating env...")
    env = gym.make(args.task, cfg=env_cfg).unwrapped
    env.seed(args.seed)

    # --- 打印场景/机器人尺寸（AABB）---
    try:
        import omni.usd
        from pxr import Usd, UsdGeom

        stage = omni.usd.get_context().get_stage()
        mpu = UsdGeom.GetStageMetersPerUnit(stage)
        print(f"[scale] Stage metersPerUnit = {mpu}")

        def _print_aabb(prim_path: str, label: str):
            prim = stage.GetPrimAtPath(prim_path)
            if not prim or not prim.IsValid():
                print(f"[scale] {label}: prim not found: {prim_path}")
                return None
            bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
            b = bbox_cache.ComputeWorldBound(prim)
            r = b.ComputeAlignedRange()
            mn = r.GetMin()
            mx = r.GetMax()
            size = (mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2])
            max_edge = max(size)
            print(f"[scale] {label} AABB min={mn} max={mx} size(m)={size} max_edge(m)={max_edge}")
            return prim

        or_prim_path = "/World/envs/env_0/OR_Scene"
        robot_prim_path = "/World/envs/env_0/Robot"

        # 先打印当前尺寸
        or_prim = _print_aabb(or_prim_path, "OR_Scene")
        _print_aabb(robot_prim_path, "Robot")

        # 对 OR_Scene 做缩放（一次性）
        if or_prim is not None:
            scale = float(getattr(args, "or_scene_scale", 0.001))
            if abs(scale - 1.0) > 1e-9:
                xform = UsdGeom.Xformable(or_prim)
                # 清理已有 scale op 或直接追加
                ops = xform.GetOrderedXformOps()
                scale_ops = [op for op in ops if op.GetOpType() == UsdGeom.XformOp.TypeScale]
                if scale_ops:
                    scale_op = scale_ops[0]
                else:
                    scale_op = xform.AddScaleOp(UsdGeom.XformOp.PrecisionFloat)
                scale_op.Set((scale, scale, scale))
                print(f"[scale] Applied OR_Scene scale: {scale}")

                # 缩放后再打印一次验证
                _print_aabb(or_prim_path, "OR_Scene (scaled)")

    except Exception as e:
        print(f"[scale] failed to print/apply AABB scale: {e}")

    # 仿照 sim_main.py：可选创建/启动 DDS（用于解决 acu8/rewards not found）
    dds_manager = None
    if getattr(args, "enable_dds", False):
        try:
            from dds.dds_create import create_dds_objects

            print(f"[test_acu_env] Creating DDS objects (robot_type={args.robot_type}) ...")
            _, _, dds_manager = create_dds_objects(args, env)
            print("[test_acu_env] DDS started")

            # 注册清理，确保退出时停止DDS线程
            import atexit

            def _cleanup_dds():
                try:
                    if dds_manager is not None:
                        dds_manager.stop_all_communication()
                except Exception:
                    pass

            atexit.register(_cleanup_dds)
        except Exception as e:
            print(f"[test_acu_env] Failed to create DDS objects: {e}")

    print("[test_acu_env] Env created successfully")
    print("[test_acu_env] Observation space:", env.observation_space)
    print("[test_acu_env] Action space:", env.action_space)

    # 重置环境
    obs, info = env.reset()
    print("[test_acu_env] Reset done. Obs type:", type(obs))

    # 简单随机动作测试
    steps = args.steps
    print(f"[test_acu_env] Running {steps} steps (action_mode={args.action_mode}) ...")

    last_action = None
    for i in range(steps):
        # 生成动作：IsaacLab 的 ActionManager 期望 torch.Tensor，并且是 batch 形状 [num_envs, action_dim]
        if args.action_mode == "random":
            if hasattr(env.action_space, "sample"):
                a = env.action_space.sample()
                if isinstance(a, torch.Tensor):
                    action = a
                else:
                    action = torch.as_tensor(a, dtype=torch.float32)
            else:
                action = torch.zeros((args.num_envs, 8), dtype=torch.float32)
        elif args.action_mode == "hold" and last_action is not None:
            action = last_action
        else:
            # zero（默认）：全零动作；对 position-action 来说意味着保持 default_offset 附近
            action_dim = getattr(env.action_space, "shape", (8,))[-1]
            action = torch.zeros((args.num_envs, int(action_dim)), dtype=torch.float32)

        # 适配 batch 维度
        if action.ndim == 1:
            action = action.unsqueeze(0)
        if action.shape[0] != args.num_envs:
            # 尝试广播/截断到 num_envs
            if action.shape[0] == 1 and args.num_envs > 1:
                action = action.expand(args.num_envs, *action.shape[1:]).contiguous()
            else:
                action = action[: args.num_envs]

        last_action = action

        # 放到仿真 device
        try:
            action = action.to(env.device)
        except Exception:
            action = action.to(getattr(env, "device", "cpu"))

        obs, rew, terminated, truncated, info = env.step(action)

        if i % 20 == 0:
            print(f"[step {i}] reward={rew}, terminated={terminated}, truncated={truncated}")

        done = (terminated | truncated)
        if done.any():
            print(f"[test_acu_env] Episode done at step {i}")
            if not getattr(args, "disable_auto_reset", True):
                print("[test_acu_env] resetting env...")
                obs, info = env.reset()
            else:
                # 避免调用env.reset()触发对kinematic刚体设置速度：
                # 这里用若干步零动作“缓冲”一下，让测试继续跑。
                try:
                    zero_action = torch.zeros_like(action)
                    for _ in range(2):
                        env.step(zero_action)
                except Exception:
                    pass

        # 渲染策略与 sim_main 一致，由 App 配置控制；此处简单尝试调用
        try:
            env.render()
        except Exception:
            pass

    print("[test_acu_env] Test run finished, closing env...")
    env.close()
    try:
        if dds_manager is not None:
            dds_manager.stop_all_communication()
    except Exception:
        pass
    sim_app.close()


if __name__ == "__main__":
    main()
