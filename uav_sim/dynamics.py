"""6-DOF nonlinear quadrotor UAV dynamics and RK4 integration."""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class QuadrotorParams:
    mass: float = 1.2
    gravity: float = 9.81
    inertia: np.ndarray = field(
        default_factory=lambda: np.diag([0.0114, 0.0114, 0.0225])
    )
    t_max: float = 30.0
    tau_max: np.ndarray = field(default_factory=lambda: np.array([1.5, 1.5, 0.8]))


def quadrotor_dynamics(
    x: np.ndarray,
    u: np.ndarray,
    params: QuadrotorParams,
    d_ext: np.ndarray | None = None,
) -> np.ndarray:
    """Compute state derivative for 12-state quadrotor model."""
    if d_ext is None:
        d_ext = np.zeros(6)

    vel = x[3:6]
    phi, theta, psi = x[6:9]
    omega = x[9:12]

    thrust = float(np.clip(u[0], 0.0, params.t_max))
    tau = np.clip(u[1:4], -params.tau_max, params.tau_max)

    cph, sph = np.cos(phi), np.sin(phi)
    cth, sth = np.cos(theta), np.sin(theta)
    cps, sps = np.cos(psi), np.sin(psi)

    rot = np.array([
        [cth * cps, sph * sth * cps - cph * sps, cph * sth * cps + sph * sps],
        [cth * sps, sph * sth * sps + cph * cps, cph * sth * sps - sph * cps],
        [-sth, sph * cth, cph * cth],
    ])

    pos_dot = vel
    vel_dot = (rot @ np.array([0.0, 0.0, thrust]) + d_ext[:3]) / params.mass - np.array(
        [0.0, 0.0, params.gravity]
    )

    w_mat = np.array([
        [1.0, sph * np.tan(theta), cph * np.tan(theta)],
        [0.0, cph, -sph],
        [0.0, sph / cth, cph / cth],
    ])
    eul_dot = w_mat @ omega

    j_omega = params.inertia @ omega
    omega_dot = np.linalg.solve(
        params.inertia, tau + d_ext[3:6] - np.cross(omega, j_omega)
    )

    return np.concatenate([pos_dot, vel_dot, eul_dot, omega_dot])


def rk4_step(
    x: np.ndarray,
    u: np.ndarray,
    dt: float,
    params: QuadrotorParams,
    d_ext: np.ndarray | None = None,
) -> np.ndarray:
    """Advance quadrotor state by dt using 4th-order Runge-Kutta."""
    k1 = quadrotor_dynamics(x, u, params, d_ext)
    k2 = quadrotor_dynamics(x + 0.5 * dt * k1, u, params, d_ext)
    k3 = quadrotor_dynamics(x + 0.5 * dt * k2, u, params, d_ext)
    k4 = quadrotor_dynamics(x + dt * k3, u, params, d_ext)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
