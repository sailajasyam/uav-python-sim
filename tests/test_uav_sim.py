"""Unit tests for uav_sim dynamics, controllers, and observers."""

import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from uav_sim import (
    QuadrotorParams,
    TanhNLESO,
    ftcsmc_controller,
    pd_controller,
    rk4_step,
    smc_controller,
)


class TestUAVSim(unittest.TestCase):
    def test_hover_equilibrium_and_tracking(self) -> None:
        params = QuadrotorParams()
        dt = 0.005
        ref_pos = np.array([0.0, 0.0, 2.0])
        ref_vel = np.zeros(3)
        ref_acc = np.zeros(3)

        for ctrl in (pd_controller, smc_controller, ftcsmc_controller):
            x = np.zeros(12)
            for _ in range(1200):  # 6 seconds
                u = ctrl(x, ref_pos, ref_vel, ref_acc, 0.0, params)
                x = rk4_step(x, u, dt, params)
            self.assertLess(np.linalg.norm(ref_pos - x[:3]), 0.15)

    def test_tanh_nleso_disturbance_estimation(self) -> None:
        obs = TanhNLESO(omega_o=15.0, b0=1.0, gamma=5.0, num_axes=3)
        dt = 0.005
        pos = np.zeros(3)
        vel = np.zeros(3)
        d_true = np.array([0.5, -0.3, 0.2])

        d_hat = np.zeros(3)
        for _ in range(600):  # 3 seconds
            d_hat = obs.step(pos, np.zeros(3), dt)
            vel = vel + dt * d_true
            pos = pos + dt * vel

        self.assertLess(np.linalg.norm(d_true - d_hat), 0.1)


if __name__ == "__main__":
    unittest.main()
