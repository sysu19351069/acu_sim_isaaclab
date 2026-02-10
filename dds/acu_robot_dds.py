from __future__ import annotations

import numpy as np
from typing import Any, Dict, Optional
import copy

from dds.dds_base import DDSObject
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmdAcu_, LowStateAcu_  # idl for Acupuncture robot
from unitree_sdk2py.idl.default import unitree_Acu_msg_dds__LowCmd_, unitree_Acu_msg_dds__LowState_
from unitree_sdk2py.utils.crc import CRC


class AcuRobotDDS(DDSObject):
    """Acupuncture robot DDS communication class

    - 发布针灸机器人状态到 DDS (rt/acu_lowstate)
    - 订阅针灸机器人控制指令 (rt/acu_lowcmd)
    - 通过共享内存与仿真侧交互：
      - 输入：针灸机器人关节状态+IMU，写入到 input_shm
      - 输出：针灸机器人控制指令，从 output_shm 读取
    """

    def __init__(self, node_name: str = "acu_robot"):
        # 避免重复初始化
        if hasattr(self, "_initialized"):
            return

        super().__init__()
        self.node_name = node_name
        self.crc = CRC()
        self.low_state = unitree_Acu_msg_dds__LowState_()
        self._initialized = True
        self._warned_motor_len_mismatch = False
        self._warned_imu_len_mismatch = False

        self._debug_dump_once = True
        self._debug_print_every_n = 200
        self._debug_tick = 0

        self._crc_expected_motor_len: int | None = None

        # 配置共享内存：根据针灸机器人关节数（8 DoF）和IMU数据留足空间
        self.setup_shared_memory(
            input_shm_name="isaac_acu_robot_state",  # 从 Isaac Lab 读入针灸机器人状态
            output_shm_name="dds_acu_robot_cmd",      # 输出到 Isaac Lab 的控制命令
            input_size=2048,
            output_size=2048,
        )

        # 先不管CRC：unitree_sdk2py 的 CRC packer 在某些消息版本上会对 motor_state 做固定长度遍历，
        # 导致 IndexError。默认跳过 CRC 计算/校验以保证仿真链路可跑通。
        self.disable_crc: bool = True

        print(f"[{self.node_name}] Acupuncture robot DDS node initialized")

    def _debug_dump_idl_layout(self):
        """打印IDL消息的关键字段结构，辅助排查是否错误复用G1字段。"""
        try:
            ms = self.low_state.motor_state
            print(f"acu_robot_dds [{self.node_name}] IDL motor_state len={len(ms)}")
            if len(ms) > 0:
                m0 = ms[0]
                # print(
                #     f"acu_robot_dds [{self.node_name}] motor_state[0] fields: "
                #     f"has(q)={hasattr(m0,'q')}, has(dq)={hasattr(m0,'dq')}, "
                #     f"has(tau_est)={hasattr(m0,'tau_est')}, has(tau)={hasattr(m0,'tau')}"
                # )
            imu = getattr(self.low_state, "imu_state", None)
            # print(
            #     f"acu_robot_dds [{self.node_name}] has imu_state={imu is not None}, "
            #     f"imu fields: quat={hasattr(imu,'quaternion') if imu else False}, "
            #     f"acc={hasattr(imu,'accelerometer') if imu else False}, "
            #     f"gyro={hasattr(imu,'gyroscope') if imu else False}"
            # )
        except Exception as e:
            print(f"acu_robot_dds [{self.node_name}] debug dump idl layout failed: {e}")

    def _get_crc_expected_motor_len(self) -> int | None:
        """尝试从 unitree_sdk2py CRC packer 推断它期望遍历的 motor_state 长度。

        目前报错显示 __PackHGLowState 会按固定长度访问 state.motor_state[i].mode。
        这里通过读取 CRC 内部的常量（如果存在）来推断；推断失败则返回 None。
        """
        if self._crc_expected_motor_len is not None:
            return self._crc_expected_motor_len
        try:
            # unitree_sdk2py.utils.crc.CRC 内部实现名不稳定，这里做宽松探测
            # 常见命名：motor_num / kMotorNum / HG_MOTOR_NUM 等
            crc_obj = self.crc
            candidates = []
            for attr in ("motor_num", "kMotorNum", "HG_MOTOR_NUM", "MOTOR_NUM", "_HG_MOTOR_NUM"):
                if hasattr(crc_obj, attr):
                    candidates.append(int(getattr(crc_obj, attr)))
            # 也可能在类上
            for attr in ("motor_num", "kMotorNum", "HG_MOTOR_NUM", "MOTOR_NUM"):
                if hasattr(type(crc_obj), attr):
                    candidates.append(int(getattr(type(crc_obj), attr)))
            self._crc_expected_motor_len = max(candidates) if candidates else None
            return self._crc_expected_motor_len
        except Exception:
            self._crc_expected_motor_len = None
            return None

    def _ensure_motor_state_len_for_crc(self):
        """确保 low_state.motor_state 的长度至少为 CRC packer 期望长度。

        由于 unitree_sdk2py 的 CRC packer 可能按固定长度访问 motor_state[i]，
        即使 IDL 默认 motor_state len=8，也会在 CRC 阶段越界。
        """
        try:
            expected = self._get_crc_expected_motor_len()
            if not expected or expected <= 0:
                return
            ms = self.low_state.motor_state
            cur = len(ms)
            if cur >= expected:
                return

            # 尝试复制一个默认 motor_state 元素作为模板
            template = ms[-1] if cur > 0 else None
            for _ in range(expected - cur):
                if template is not None:
                    try:
                        ms.append(copy.copy(template))
                    except Exception:
                        # 如果IDL容器不支持append(copy)，尝试append(template)
                        ms.append(template)
                else:
                    # 无模板只能跳过
                    break

            # 补齐 mode 字段默认值（CRC 会访问 .mode）
            for i in range(len(ms)):
                m = ms[i]
                if hasattr(m, "mode"):
                    try:
                        _ = m.mode
                    except Exception:
                        try:
                            m.mode = 0
                        except Exception:
                            pass
        except Exception:
            # 安全起见不让DDS线程因这里崩
            return

    # =====================
    # Publisher: 状态发布
    # =====================
    def setup_publisher(self) -> bool:
        """初始化针灸机器人状态Publisher"""
        try:
            # 使用独立通道名，避免与G1冲突
            self.publisher = ChannelPublisher("rt/acu_lowstate", LowStateAcu_)
            self.publisher.Init()
            print(f"[{self.node_name}] State publisher initialized (rt/acu_lowstate)")
            return True
        except Exception as e:
            print(f"acu_robot_dds [{self.node_name}] State publisher initialization failed: {e}")
            return False

    def setup_subscriber(self) -> bool:
        """初始化针灸机器人命令Subscriber"""
        try:
            print(f"[{self.node_name}] Create ChannelSubscriber...")
            self.subscriber = ChannelSubscriber("rt/acu_lowcmd", LowCmdAcu_)
            self.subscriber.Init(lambda msg: self.dds_subscriber(msg, ""), 32)
            return True
        except Exception as e:
            print(f"acu_robot_dds [{self.node_name}] Command subscriber initialization failed: {e}")
            import traceback
            traceback.print_exc()
            return False

    def dds_publisher(self) -> Any:
        """从共享内存读取针灸机器人状态，填充LowStateAcu并发布到DDS。"""
        try:
            data = self.input_shm.read_data()
            if data is None:
                return

            # 在计算CRC前先保证 motor_state 足够长，避免 unitree_sdk2py CRC packer 越界
            self._ensure_motor_state_len_for_crc()

            # debug dump once
            if getattr(self, "_debug_dump_once", False):
                self._debug_dump_idl_layout()
                self._debug_dump_once = False

            self._debug_tick += 1

            motor_state = self.low_state.motor_state
            imu_state = getattr(self.low_state, "imu_state", None)
            num_motors = len(motor_state)

            positions = data.get("joint_positions")
            velocities = data.get("joint_velocities")
            torques = data.get("joint_torques")

            if positions is not None and velocities is not None and torques is not None:
                q_array = np.asarray(positions, dtype=np.float32).reshape(-1)
                dq_array = np.asarray(velocities, dtype=np.float32).reshape(-1)
                tau_array = np.asarray(torques, dtype=np.float32).reshape(-1)

                n = min(len(q_array), len(dq_array), len(tau_array), num_motors)

                for i in range(n):
                    motor = motor_state[i]
                    if hasattr(motor, "q"):
                        motor.q = float(q_array[i])
                    if hasattr(motor, "dq"):
                        motor.dq = float(dq_array[i])
                    if hasattr(motor, "tau_est"):
                        motor.tau_est = float(tau_array[i])
                    elif hasattr(motor, "tau"):
                        motor.tau = float(tau_array[i])

            imu = data.get("imu_data")
            if imu_state is not None and imu is not None:
                imu_array = np.asarray(imu, dtype=np.float32).reshape(-1)
                if len(imu_array) >= 13:
                    # 注意：IDL中quaternion/accelerometer/gyroscope通常是定长数组，
                    # 直接imu_state.quaternion[:] = ... 在某些实现上可能触发越界/类型错误。
                    # 这里改成逐元素赋值以避免底层容器实现差异。
                    if hasattr(imu_state, "quaternion"):
                        q = imu_array[[4, 5, 6, 3]]
                        for k in range(min(4, len(imu_state.quaternion))):
                            imu_state.quaternion[k] = float(q[k])
                    if hasattr(imu_state, "accelerometer"):
                        a = imu_array[7:10]
                        for k in range(min(3, len(imu_state.accelerometer))):
                            imu_state.accelerometer[k] = float(a[k])
                    if hasattr(imu_state, "gyroscope"):
                        g = imu_array[10:13]
                        for k in range(min(3, len(imu_state.gyroscope))):
                            imu_state.gyroscope[k] = float(g[k])

            # debug: 标记CRC与Write阶段，定位越界发生点
            if self._debug_print_every_n > 0 and (self._debug_tick % self._debug_print_every_n) == 0:
                print(f"acu_robot_dds [{self.node_name}] about to crc/write (tick={self.low_state.tick})")

            self.low_state.tick += 1
            if self.disable_crc:
                try:
                    self.low_state.crc = 0
                except Exception:
                    pass
            else:
                self.low_state.crc = self.crc.Crc(self.low_state)

            # print(positions)
            self.publisher.Write(self.low_state)

        except Exception as e:
            print(f"acu_robot_dds [{self.node_name}] Error processing publish data: {e}")
            try:
                import traceback
                traceback.print_exc()
            except Exception:
                pass

    # =====================
    # Subscriber: 命令接收
    # =====================
    def dds_subscriber(self, msg: LowCmdAcu_, datatype: str | None = None) -> Dict[str, Any]:
        """将DDS命令转换为Isaac侧可消费的格式并写入共享内存。

        返回数据格式示例：
        {
            "mode_pr": int,
            "mode_machine": int,
            "motor_cmd": {
                "positions": [...],
                "velocities": [...],
                "torques": [...],
                "kp": [...],
                "kd": [...],
            }
        }
        """
        try:
            # print("i am here!..")
            # CRC 校验（可选跳过）
            if not getattr(self, "disable_crc", False):
                if self.crc.Crc(msg) != msg.crc:
                    print(f"acu_robot_dds [{self.node_name}] Warning: CRC verification failed!")
                    return {}

            # 某些IDL里 motor_cmd 可能不是 list 或名字不同，这里尽量不崩
            motor_cmd = getattr(msg, "motor_cmd", None)
            if motor_cmd is None:
                print(f"acu_robot_dds [{self.node_name}] LowCmdAcu_ has no motor_cmd field")
                return {}

            num_cmd_motors = len(motor_cmd)
            # 订阅侧也做一次性dump，检查字段名
            if getattr(self, "_debug_dump_once", False):
                try:
                    if num_cmd_motors > 0:
                        c0 = motor_cmd[0]
                        # print(
                        #     f"acu_robot_dds [{self.node_name}] motor_cmd[0] fields: "
                        #     f"has(q)={hasattr(c0,'q')}, has(dq)={hasattr(c0,'dq')}, has(tau)={hasattr(c0,'tau')}, "
                        #     f"has(kp)={hasattr(c0,'kp')}, has(kd)={hasattr(c0,'kd')}"
                        # )
                except Exception:
                    pass

            cmd_data = {
                "mode_pr": int(getattr(msg, "mode_pr", 0)),
                "mode_machine": int(getattr(msg, "mode_machine", 0)),
                "motor_cmd": {
                    "positions": [float(motor_cmd[i].q) for i in range(num_cmd_motors) if hasattr(motor_cmd[i], "q")],
                    "velocities": [float(motor_cmd[i].dq) for i in range(num_cmd_motors) if hasattr(motor_cmd[i], "dq")],
                    "torques": [float(motor_cmd[i].tau) for i in range(num_cmd_motors) if hasattr(motor_cmd[i], "tau")],
                    "kp": [float(motor_cmd[i].kp) for i in range(num_cmd_motors) if hasattr(motor_cmd[i], "kp")],
                    "kd": [float(motor_cmd[i].kd) for i in range(num_cmd_motors) if hasattr(motor_cmd[i], "kd")],
                },
            }
            self.output_shm.write_data(cmd_data)
            return cmd_data

        except Exception as e:
            print(f"acu_robot_dds [{self.node_name}] Error processing subscribe data: {e}")
            return {}

    # =====================
    # Isaac <-> DDS 状态桥
    # =====================
    def get_robot_command(self) -> Optional[Dict[str, Any]]:
        """从共享内存读取最新的针灸机器人控制命令。"""
        if self.output_shm:
            return self.output_shm.read_data()
        return None

    def write_robot_state(self, joint_positions, joint_velocities, joint_torques, imu_data):
        """将针灸机器人状态写入共享内存，供 dds_publisher 使用。

        Args:
            joint_positions: 关节位置列表或Tensor
            joint_velocities: 关节速度列表或Tensor
            joint_torques: 关节力矩列表或Tensor
            imu_data: IMU 数据列表或Tensor
        """
        if self.input_shm is None:
            return
        try:
            state_data = {
                "joint_positions": joint_positions.tolist() if hasattr(joint_positions, "tolist") else joint_positions,
                "joint_velocities": joint_velocities.tolist() if hasattr(joint_velocities, "tolist") else joint_velocities,
                "joint_torques": joint_torques.tolist() if hasattr(joint_torques, "tolist") else joint_torques,
                "imu_data": imu_data.tolist() if hasattr(imu_data, "tolist") else imu_data,
            }
            self.input_shm.write_data(state_data)
        except Exception as e:
            print(f"acu_robot_dds [{self.node_name}] Error writing robot state: {e}")
