"""Extended State Observers (LESO and smooth tanh NLESO) for quadrotor UAVs."""

import numpy as np


class LinearESO:
    """Bandwidth-parameterized 2nd-order Linear Extended State Observer."""

    def __init__(self, omega_o: float = 12.0, b0: float = 1.0, num_axes: int = 3):
        self.omega_o = omega_o
        self.b0 = b0
        self.beta1 = 3.0 * omega_o
        self.beta2 = 3.0 * omega_o**2
        self.beta3 = omega_o**3
        self.z = np.zeros((3, num_axes))

    def step(self, y: np.ndarray, u_channel: np.ndarray, dt: float) -> np.ndarray:
        """Update observer state and return estimated lumped disturbance."""
        e = y - self.z[0]
        dz0 = self.z[1] + self.beta1 * e
        dz1 = self.z[2] + self.b0 * u_channel + self.beta2 * e
        dz2 = self.beta3 * e
        self.z[0] += dt * dz0
        self.z[1] += dt * dz1
        self.z[2] += dt * dz2
        return self.z[2].copy()


class TanhNLESO(LinearESO):
    """Smooth tanh-based Nonlinear Extended State Observer (NLESO)."""

    def __init__(
        self,
        omega_o: float = 12.0,
        b0: float = 1.0,
        gamma: float = 5.0,
        num_axes: int = 3,
    ):
        super().__init__(omega_o=omega_o, b0=b0, num_axes=num_axes)
        self.gamma = gamma

    def step(self, y: np.ndarray, u_channel: np.ndarray, dt: float) -> np.ndarray:
        """Update NLESO state with smooth tanh feedback and return disturbance."""
        e = y - self.z[0]
        phi_e = e + 0.5 * np.tanh(self.gamma * e)
        dz0 = self.z[1] + self.beta1 * e
        dz1 = self.z[2] + self.b0 * u_channel + self.beta2 * phi_e
        dz2 = self.beta3 * phi_e
        self.z[0] += dt * dz0
        self.z[1] += dt * dz1
        self.z[2] += dt * dz2
        return self.z[2].copy()
