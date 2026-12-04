"""Flight controllers (Cascaded PD and Sliding Mode Control) for quadrotor UAV."""

import numpy as np
from .dynamics import QuadrotorParams


def _desired_attitude(a_des: np.ndarray, psi_d: float) -> tuple[float, float]:
    ux, uy, uz = a_des[0], a_des[1], max(a_des[2], 0.1)
    phi_d = float(np.arctan2(ux * np.sin(psi_d) - uy * np.cos(psi_d), uz))
    theta_d = float(np.arctan2(ux * np.cos(psi_d) + uy * np.sin(psi_d), uz))
    return phi_d, theta_d


def pd_controller(
    x: np.ndarray,
    ref_pos: np.ndarray,
    ref_vel: np.ndarray,
    ref_acc: np.ndarray,
    psi_d: float,
    params: QuadrotorParams,
) -> np.ndarray:
    """Cascaded PD position and attitude controller."""
    pos, vel, eul, omega = x[:3], x[3:6], x[6:9], x[9:12]

    kp_pos = np.array([2.5, 2.5, 4.0])
    kd_pos = np.array([2.0, 2.0, 3.0])
    a_des = (
        ref_acc
        + kp_pos * (ref_pos - pos)
        + kd_pos * (ref_vel - vel)
        + np.array([0.0, 0.0, params.gravity])
    )
    thrust = float(params.mass * np.linalg.norm(a_des))

    phi_d, theta_d = _desired_attitude(a_des, psi_d)
    e_att = np.array([phi_d, theta_d, psi_d]) - eul
    e_att[2] = np.arctan2(np.sin(e_att[2]), np.cos(e_att[2]))

    tau = np.array([0.6, 0.6, 0.4]) * e_att - np.array([0.15, 0.15, 0.12]) * omega
    return np.concatenate([[thrust], tau])


def smc_controller(
    x: np.ndarray,
    ref_pos: np.ndarray,
    ref_vel: np.ndarray,
    ref_acc: np.ndarray,
    psi_d: float,
    params: QuadrotorParams,
) -> np.ndarray:
    """Sliding Mode Controller with smooth tanh boundary layer."""
    pos, vel, eul, omega = x[:3], x[3:6], x[6:9], x[9:12]

    c_pos = np.array([2.2, 2.2, 3.0])
    k_pos = np.array([3.0, 3.0, 4.5])
    e_pos = ref_pos - pos
    e_vel = ref_vel - vel
    s_pos = e_vel + c_pos * e_pos

    a_des = (
        ref_acc
        + c_pos * e_vel
        + k_pos * np.tanh(s_pos / 0.25)
        + np.array([0.0, 0.0, params.gravity])
    )
    thrust = float(params.mass * np.linalg.norm(a_des))

    phi_d, theta_d = _desired_attitude(a_des, psi_d)
    e_att = np.array([phi_d, theta_d, psi_d]) - eul
    e_att[2] = np.arctan2(np.sin(e_att[2]), np.cos(e_att[2]))

    c_att = np.array([6.0, 6.0, 4.0])
    k_att = np.array([0.8, 0.8, 0.5])
    s_att = -omega + c_att * e_att
    tau = params.inertia @ (c_att * (-omega) + k_att * np.tanh(s_att / 0.15)) + np.cross(
        omega, params.inertia @ omega
    )
    return np.concatenate([[thrust], tau])


def _sig_pow(v: np.ndarray, p: float) -> np.ndarray:
    return (np.abs(v) ** p) * np.tanh(v / 0.05)


def ftcsmc_controller(
    x: np.ndarray,
    ref_pos: np.ndarray,
    ref_vel: np.ndarray,
    ref_acc: np.ndarray,
    psi_d: float,
    params: QuadrotorParams,
    d_hat: np.ndarray | None = None,
) -> np.ndarray:
    """Fixed-Time Terminal Sliding Mode Controller (FTCSMC) with disturbance feedforward."""
    if d_hat is None:
        d_hat = np.zeros(6)

    pos, vel, eul, omega = x[:3], x[3:6], x[6:9], x[9:12]
    alpha, beta = 0.7, 1.3

    c1_p = np.array([2.0, 2.0, 2.8])
    k1_p = np.array([2.5, 2.5, 3.5])
    k2_p = np.array([1.2, 1.2, 1.8])

    e_pos = ref_pos - pos
    e_vel = ref_vel - vel
    s_pos = e_vel + c1_p * (_sig_pow(e_pos, alpha) + _sig_pow(e_pos, beta))

    a_des = (
        ref_acc
        + c1_p * e_vel
        + k1_p * _sig_pow(s_pos, alpha)
        + k2_p * _sig_pow(s_pos, beta)
        + np.array([0.0, 0.0, params.gravity])
        - d_hat[:3] / params.mass
    )
    thrust = float(params.mass * np.linalg.norm(a_des))

    phi_d, theta_d = _desired_attitude(a_des, psi_d)
    e_att = np.array([phi_d, theta_d, psi_d]) - eul
    e_att[2] = np.arctan2(np.sin(e_att[2]), np.cos(e_att[2]))

    c1_a = np.array([5.5, 5.5, 3.8])
    k1_a = np.array([0.7, 0.7, 0.45])
    k2_a = np.array([0.3, 0.3, 0.2])
    s_att = -omega + c1_a * (_sig_pow(e_att, alpha) + _sig_pow(e_att, beta))

    tau = (
        params.inertia
        @ (
            c1_a * (-omega)
            + k1_a * _sig_pow(s_att, alpha)
            + k2_a * _sig_pow(s_att, beta)
        )
        + np.cross(omega, params.inertia @ omega)
        - d_hat[3:6]
    )
    return np.concatenate([[thrust], tau])
