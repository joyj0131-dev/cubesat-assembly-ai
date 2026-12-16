# 큐브샛 모듈 조립 AI

MuJoCo에서 두산 A0912와 Robotiq 2F-85가 모듈을 집어 지그에 삽입하도록 모방학습하는 프로젝트다.
[8단계 개발 계획](PLAN.md#roadmap)에 따라 시뮬레이션과 ROS 2 연동을 함께 검증한다.

현재 실행할 수 있는 범위는 기본 물리 시뮬레이션, 카메라 렌더링, GPU 연산, ROS 2 관절 메시지 왕복 검사다.
조립 모델과 학습 정책은 이후 단계에서 추가한다.

## 기본 검사

Ubuntu 22.04 x86_64, 시스템 Python 3.10, uv를 사용한다. 저장소 루트에서 실행한다.

```bash
git clone https://github.com/joyj0131-dev/cubesat-assembly-ai.git
cd cubesat-assembly-ai
uv sync --locked --python /usr/bin/python3
.venv/bin/python -m scripts.check_env
.venv/bin/python -m unittest discover -s tests -v
```

상자가 중력으로 낙하하고 물리 25스텝이 0.050초에 해당하는지 확인한다.
ROS 2가 없는 환경에서는 관절 메시지 테스트 한 개가 생략된다.

## ROS 2 및 GPU 검사

ROS 2 Humble의 `rclpy`, `sensor_msgs`, `trajectory_msgs`와 NVIDIA 드라이버, EGL이 필요하다.
ROS 2 패키지는 시스템 설치본을 사용한다.

```bash
source /opt/ros/humble/setup.bash
export ROS_LOCALHOST_ONLY=1
uv sync --locked --python /usr/bin/python3 --extra cuda
MUJOCO_GL=egl .venv/bin/python -m scripts.check_env --render --cuda --ros
.venv/bin/python -m unittest discover -s tests -v
```

각 검사 옵션은 따로 실행할 수 있다. GPU 없이 ROS 2만 확인하려면 기본 설치 후
Humble 환경을 로드하고 `.venv/bin/python -m scripts.check_env --ros`를 실행한다.

- `--render`는 480×480 RGB 영상의 형식과 픽셀 변화를 확인한다.
- `--cuda`는 PyTorch로 GPU에서 합계를 계산한다.
- `--ros`는 한 프로세스의 두 테스트 노드가 전용 네임스페이스에서 관절 상태와 유지 명령을 주고받는다.
  관절 순서와 시각을 검사하고 42.5 mm가 정책 입력 0.5로 변환되는지 확인한다.
  실제 로봇에 명령을 보내지 않는다.

공통 관측과 행동은 [interfaces](interfaces/__init__.py), 토픽과 단위는 [ROS 2 설계](PLAN.md#5-ros2-구성)에 정의한다.
