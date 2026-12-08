# Python 6-DOF Quadrotor UAV Simulator

A lightweight, pure-Python (**NumPy + Matplotlib**) 6-DOF nonlinear quadrotor simulator with **PD**, **SMC**, **FTCSMC**, **LESO**, **Tanh-NLESO**, and automated unit tests.

---

## 1. Module & I/O Specification

| Module | File | Method / Formulation | Inputs (`in`) | Outputs (`out`) |
| :--- | :--- | :--- | :--- | :--- |
| **6-DOF Plant & RK4** | `uav_sim/dynamics.py` | Newton–Euler + 4th-order Runge–Kutta | $x \in \mathbb{R}^{12}, u \in \mathbb{R}^4, \Delta t, d_{\text{ext}}$ | $\dot{x} \in \mathbb{R}^{12}$, $x_{k+1}$ |
| **PD Controller** | `uav_sim/controllers.py` | Cascaded outer/inner PD | $x$, `ref_pos`, `ref_vel`, `ref_acc`, $\psi_d$ | $u = [T, \tau_\phi, \tau_\theta, \tau_\psi]^T$ |
| **SMC Controller** | `uav_sim/controllers.py` | `tanh` boundary-layer SMC | $x$, `ref_pos`, `ref_vel`, `ref_acc`, $\psi_d$ | $u \in \mathbb{R}^4$ |
| **FTCSMC Controller** | `uav_sim/controllers.py` | Bi-power fixed-time SMC + $-\hat{d}/m$ | $x$, `ref`, $\psi_d$, `params`, $\hat{d}$ | $u \in \mathbb{R}^4$ |
| **LESO / Tanh-NLESO** | `uav_sim/observers.py` | 3rd-order extended state observer | $y \in \mathbb{R}^3, u_{\text{ch}}, \Delta t$ | $\hat{d} \in \mathbb{R}^3$ |
| **Unit Tests** | `tests/test_uav_sim.py` | Hover convergence & NLESO accuracy | — | `unittest` pass/fail (`2/2` OK) |

---

## 2. Key Parameters

| Parameter | Value | Description |
| :--- | :--- | :--- |
| $m, g$ | $1.2\text{ kg}, 9.81\text{ m/s}^2$ | Quadrotor mass & gravity |
| $\omega_o, \gamma$ | $12.0\text{ rad/s}, 5.0$ | NLESO bandwidth & `tanh` gain |
| $\Delta t$ | $0.005\text{ s}$ | RK4 simulation step size |

---

## 3. Run & Test Commands

```bash
pip install -r requirements.txt
python scripts/simulate.py
python scripts/compare_controllers.py
python -m unittest discover -s tests -v
```

## License
MIT License — **Sailaja Kolluru** ([@sailajasyam](https://github.com/sailajasyam)).
