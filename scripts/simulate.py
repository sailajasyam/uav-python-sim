"""Closed-loop 6-DOF Python quadrotor trajectory tracking demo."""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from uav_sim import QuadrotorParams, rk4_step, smc_controller


def main() -> None:
    params = QuadrotorParams()
    dt = 0.005
    t = np.arange(0.0, 10.0 + dt, dt)

    x = np.zeros(12)
    hist = np.zeros((len(t), 12))
    refs = np.zeros((len(t), 3))

    for idx, tk in enumerate(t):
        ref_pos = np.array([1.5 * np.cos(0.5 * tk), 1.5 * np.sin(0.5 * tk), 2.0])
        ref_vel = np.array([-0.75 * np.sin(0.5 * tk), 0.75 * np.cos(0.5 * tk), 0.0])
        ref_acc = np.array([-0.375 * np.cos(0.5 * tk), -0.375 * np.sin(0.5 * tk), 0.0])

        u = smc_controller(x, ref_pos, ref_vel, ref_acc, 0.0, params)
        d_ext = np.array([0.3, -0.2, 0.1, 0.0, 0.0, 0.0]) if tk >= 4.0 else None

        hist[idx] = x
        refs[idx] = ref_pos
        x = rk4_step(x, u, dt, params, d_ext)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(refs[:, 0], refs[:, 1], refs[:, 2], "k--", label="Reference")
    ax.plot(hist[:, 0], hist[:, 1], hist[:, 2], "b-", linewidth=1.8, label="Quadrotor (SMC)")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("Python 6-DOF Quadrotor 3D Tracking")
    ax.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
