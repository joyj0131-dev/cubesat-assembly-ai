"""ROS 2 경계에서만 가상 그리퍼 관절의 개방 폭(m)을 개방 비율로 변환한다."""

import numpy as np
from builtin_interfaces.msg import Duration, Time
from std_msgs.msg import Header
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from interfaces import CONTROL_HZ, Action

JOINTS = ("joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper_width")
MAX_WIDTH_M = 0.085
PERIOD_NS = 1_000_000_000 // CONTROL_HZ
STATE_TOPIC = "joint_states"
COMMAND_TOPIC = "joint_command"


def read_joints(names, positions) -> np.ndarray:
    if tuple(names) != JOINTS or len(positions) != len(JOINTS):
        raise ValueError("관절 상태 순서 또는 개수 오류")
    values = np.array(positions, dtype=float)
    if not np.isfinite(values).all() or not 0 <= values[6] <= MAX_WIDTH_M:
        raise ValueError("관절 값 또는 그리퍼 개방 폭 오류")
    values[6] /= MAX_WIDTH_M
    return values


def joint_command(action: Action, stamp: Time) -> JointTrajectory:
    if action.mode != "joint_target":
        raise ValueError("EEF delta는 IK로 관절 목표로 변환한 뒤 전송하세요")
    point = JointTrajectoryPoint(
        positions=[*action.values[:6].tolist(), float(action.values[6] * MAX_WIDTH_M)],
        time_from_start=Duration(nanosec=PERIOD_NS),
    )
    return JointTrajectory(header=Header(stamp=stamp), joint_names=list(JOINTS), points=[point])


def parse_command(msg: JointTrajectory) -> Action:
    if len(msg.points) != 1 or msg.points[0].time_from_start != Duration(nanosec=PERIOD_NS):
        raise ValueError("목표점은 제어 주기 한 개만 허용합니다")
    return Action("joint_target", read_joints(msg.joint_names, msg.points[0].positions))
