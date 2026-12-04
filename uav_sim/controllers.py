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
