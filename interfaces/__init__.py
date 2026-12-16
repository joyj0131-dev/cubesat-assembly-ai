"""시뮬레이터, 기록기, 정책 및 ROS 2에서 공유하는 한 시점의 데이터."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

PHYSICS_HZ = 500
CONTROL_HZ = 20
SUBSTEPS = PHYSICS_HZ // CONTROL_HZ
RGB_SHAPE = (480, 480, 3)
Vector = NDArray[np.floating]


def _vector(name: str, value: Vector, size: int) -> None:
    if (
        not isinstance(value, np.ndarray)
        or value.shape != (size,)
        or not np.issubdtype(value.dtype, np.floating)
        or not np.isfinite(value).all()
    ):
        raise ValueError(f"{name} requires {size} finite floats")


@dataclass(frozen=True)
class Observation:
    """에피소드 내 시뮬레이션 시각과 행동 적용 직전의 관측."""

    step: int
    timestamp_ns: int
    fixed_rgb: NDArray[np.uint8]
    wrist_rgb: NDArray[np.uint8]
    qpos: Vector  # J1~J6, rad
    qvel: Vector  # J1~J6, rad/s
    gripper: float  # 0 = 닫힘, 1 = 완전히 열림
    tcp_pose: Vector  # base 기준 xyz(m), quaternion xyzw

    def __post_init__(self) -> None:
        if self.step < 0 or self.timestamp_ns < 0:
            raise ValueError("step and timestamp_ns must be nonnegative")
        for image in (self.fixed_rgb, self.wrist_rgb):
            if image.shape != RGB_SHAPE or image.dtype != np.uint8:
                raise ValueError(f"RGB requires uint8 {RGB_SHAPE}")
        _vector("qpos", self.qpos, 6)
        _vector("qvel", self.qvel, 6)
        _vector("tcp_pose", self.tcp_pose, 7)
        if not np.isclose(np.linalg.norm(self.tcp_pose[3:]), 1.0, atol=1e-4):
            raise ValueError("TCP orientation requires a unit quaternion")
        if not 0 <= self.gripper <= 1:
            raise ValueError("gripper must be in [0, 1]")


@dataclass(frozen=True)
class Action:
    """앞 6개는 관절 목표(rad) 또는 base 기준 변위(m)와 회전 벡터(rad)."""

    mode: Literal["joint_target", "eef_delta"]
    values: Vector  # 마지막 값은 두 방식 모두 그리퍼 개방 목표 [0, 1]

    def __post_init__(self) -> None:
        if self.mode not in ("joint_target", "eef_delta"):
            raise ValueError(f"unknown action mode: {self.mode}")
        _vector("action", self.values, 7)
        if not 0 <= self.values[-1] <= 1:
            raise ValueError("gripper target must be in [0, 1]")
