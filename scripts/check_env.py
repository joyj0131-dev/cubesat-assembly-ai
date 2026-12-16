"""기본 물리 검사와 선택한 장치 및 ROS 2 의존성을 한 프로세스에서 확인한다."""

import argparse
import os
import sys

import mujoco
import numpy as np

from interfaces import CONTROL_HZ, PHYSICS_HZ, RGB_SHAPE, SUBSTEPS


def check_physics(render: bool) -> None:
    model = mujoco.MjModel.from_xml_string(f"""
        <mujoco>
            <option timestep="{1 / PHYSICS_HZ}"/>
            <worldbody>
                <light pos="0 0 2"/>
                <body pos="0 0 0.5">
                    <freejoint/>
                    <geom type="box" size="0.03 0.03 0.06"/>
                </body>
            </worldbody>
        </mujoco>
    """)
    data = mujoco.MjData(model)
    initial_z = data.qpos[2]
    mujoco.mj_step(model, data, nstep=SUBSTEPS)
    if not np.isclose(data.time, 1 / CONTROL_HZ) or not data.qpos[2] < initial_z:
        raise RuntimeError("낙하 운동 또는 시뮬레이션 시간 오류")
    print(f"MuJoCo {mujoco.__version__} | {SUBSTEPS} steps = {data.time:.3f} s")
    if render:
        with mujoco.Renderer(model, height=RGB_SHAPE[0], width=RGB_SHAPE[1]) as renderer:
            renderer.update_scene(data)
            rgb = renderer.render()
            if rgb.shape != RGB_SHAPE or rgb.dtype != np.uint8 or np.ptp(rgb) == 0:
                raise RuntimeError("렌더링 영상 크기, 형식 또는 내용 오류")
            print(f"RGB {rgb.shape} {rgb.dtype}")


def check_cuda() -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 장치를 사용할 수 없습니다")
    result = torch.arange(4, device="cuda").sum().item()
    if result != 6:
        raise RuntimeError("CUDA 연산 오류")
    print(f"PyTorch {torch.__version__} | {torch.cuda.get_device_name()}")


def check_ros() -> None:
    import time

    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from sensor_msgs.msg import JointState
    from trajectory_msgs.msg import JointTrajectory

    from interfaces import Action
    from interfaces.ros2 import (
        COMMAND_TOPIC, JOINTS, STATE_TOPIC, joint_command, parse_command, read_joints,
    )

    if os.getenv("ROS_DISTRO") != "humble":
        raise RuntimeError("ROS 2 Humble 환경을 로드하세요")
    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    rclpy.init(args=[])
    ns = f"/cubesat_check_{os.getpid()}"
    sim = rclpy.create_node("sim", namespace=ns)
    policy = rclpy.create_node("policy", namespace=ns)
    executor = SingleThreadedExecutor()
    try:
        executor.add_node(sim)
        executor.add_node(policy)
        states = sim.create_publisher(JointState, STATE_TOPIC, 1)
        commands = policy.create_publisher(JointTrajectory, COMMAND_TOPIC, 1)
        received = []

        def hold(msg):
            action = Action("joint_target", read_joints(msg.name, msg.position))
            commands.publish(joint_command(action, msg.header.stamp))

        policy.create_subscription(JointState, STATE_TOPIC, hold, 1)
        sim.create_subscription(JointTrajectory, COMMAND_TOPIC, received.append, 1)
        sample = JointState(name=list(JOINTS), position=[0.1, -0.2, 0.3, 0.4, 0.5, 0.6, 0.0425])
        sample.header.stamp.sec = 1
        sim.create_timer(1 / CONTROL_HZ, lambda: states.publish(sample))
        deadline = time.monotonic() + 5
        while not received and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.1)
        if not received or received[0].header.stamp != sample.header.stamp:
            raise RuntimeError("ROS 2 응답 시간 초과 또는 시각 불일치")
        np.testing.assert_allclose(parse_command(received[0]).values, [*sample.position[:6], 0.5])
        print("ROS 2 Humble | JointState → JointTrajectory 왕복 성공")
    finally:
        executor.shutdown()
        policy.destroy_node()
        sim.destroy_node()
        rclpy.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true", help="RGB 렌더링 검사")
    parser.add_argument("--cuda", action="store_true", help="PyTorch GPU 연산 검사")
    parser.add_argument("--ros", action="store_true", help="ROS 2 노드 간 송수신 검사")
    args = parser.parse_args()
    print(f"Python {sys.version.split()[0]} | NumPy {np.__version__}")
    check_physics(args.render)
    if args.cuda:
        check_cuda()
    if args.ros:
        check_ros()


if __name__ == "__main__":
    main()
