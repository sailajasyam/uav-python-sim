"""Benchmark PD vs SMC vs FTCSMC + TanhNLESO under wind disturbance."""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from uav_sim import (
    QuadrotorParams,
    TanhNLESO,
    ftcsmc_controller,
    pd_controller,
    rk4_step,
    smc_controller,
)


def run_case(mode: str) -> tuple[np.ndarray, np.ndarray]:
    params = QuadrotorParams()
    dt = 0.005
    t = np.arange(0.0, 10.0 + dt, dt)
    x = np.zeros(12)
    obs = TanhNLESO(omega_o=12.0, b0=1.0, gamma=5.0, num_axes=3)
    errors = np.zeros(len(t))

    for idx, tk in enumerate(t):
        ref_pos = np.array([1.5 * np.cos(0.5 * tk), 1.5 * np.sin(0.5 * tk), 2.0])
        ref_vel = np.array([-0.75 * np.sin(0.5 * tk), 0.75 * np.cos(0.5 * tk), 0.0])
        ref_acc = np.array([-0.375 * np.cos(0.5 * tk), -0.375 * np.sin(0.5 * tk), 0.0])

        d_est_pos = obs.step(x[:3], ref_acc, dt)
        d_hat = np.concatenate([d_est_pos * params.mass, np.zeros(3)])

        if mode == "PD":
            u = pd_controller(x, ref_pos, ref_vel, ref_acc, 0.0, params)
        elif mode == "SMC":
            u = smc_controller(x, ref_pos, ref_vel, ref_acc, 0.0, params)
        else:
            u = ftcsmc_controller(x, ref_pos, ref_vel, ref_acc, 0.0, params, d_hat)

        d_ext = np.array([0.4, -0.3, 0.2, 0.0, 0.0, 0.0]) if tk >= 4.0 else None
        errors[idx] = float(np.linalg.norm(ref_pos - x[:3]))
        x = rk4_step(x, u, dt, params, d_ext)

    return t, errors


def main() -> None:
    plt.figure(figsize=(8, 4.5))
    for mode in ("PD", "SMC", "FTCSMC+NLESO"):
        t, err = run_case(mode)
        plt.plot(t, err, linewidth=1.6, label=mode)
    plt.xlabel("Time (s)")
    plt.ylabel("Position Error Norm (m)")
    plt.title("Quadrotor Position Tracking Error under Wind Disturbance (t >= 4s)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
