import unittest
from dataclasses import replace
from importlib.util import find_spec

import numpy as np

from interfaces import CONTROL_HZ, PHYSICS_HZ, RGB_SHAPE, SUBSTEPS, Action, Observation


class InterfaceTests(unittest.TestCase):
    def test_control_period(self):
        self.assertEqual(CONTROL_HZ * SUBSTEPS, PHYSICS_HZ)

    def test_observation(self):
        rgb = np.zeros(RGB_SHAPE, dtype=np.uint8)
        obs = Observation(0, 0, rgb, rgb, np.zeros(6), np.zeros(6), 1.0, np.r_[np.zeros(6), 1.0])
        for change in (dict(qpos=np.zeros(7)), dict(wrist_rgb=rgb[:, :, 0]),
                       dict(tcp_pose=np.zeros(7)), dict(gripper=np.nan)):
            with self.assertRaises(ValueError):
                replace(obs, **change)

    def test_actions(self):
        for mode in ("joint_target", "eef_delta"):
            Action(mode, np.zeros(7))
            for values in (np.zeros(6), np.full(7, np.nan), np.ones(7) * 1.1):
                with self.assertRaises(ValueError):
                    Action(mode, values)

    @unittest.skipUnless(find_spec("rclpy"), "ROS 2 미설치")
    def test_command(self):
        from builtin_interfaces.msg import Time
        from interfaces.ros2 import joint_command, parse_command

        values = np.arange(7) / 6
        msg = joint_command(Action("joint_target", values), Time())
        self.assertAlmostEqual(msg.points[0].positions[-1], 0.085)
        np.testing.assert_allclose(parse_command(msg).values, values)
        with self.assertRaises(ValueError):
            joint_command(Action("eef_delta", values), Time())
        msg.points[0].time_from_start.nanosec += 1
        with self.assertRaises(ValueError):
            parse_command(msg)
        msg.points[0].time_from_start.nanosec -= 1
        msg.joint_names.reverse()
        with self.assertRaises(ValueError):
            parse_command(msg)


if __name__ == "__main__":
    unittest.main()
