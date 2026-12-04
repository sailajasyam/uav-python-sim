# Python 6-DOF Quadrotor UAV Simulator

A lightweight, pure-Python (**NumPy + Matplotlib**) 6-DOF nonlinear quadrotor dynamics and flight control simulator.

## Structure

```text
uav-python-sim/
├── uav_sim/
│   ├── __init__.py
│   ├── dynamics.py      # 6-DOF nonlinear quadrotor plant & RK4 integrator
│   └── controllers.py   # Cascaded PD and Sliding Mode controllers
├── scripts/
│   └── simulate.py      # Closed-loop 3D trajectory tracking demo
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Getting Started

```bash
pip install -r requirements.txt
python scripts/simulate.py
```

## Author

- **Sailaja Kolluru** ([@sailajasyam](https://github.com/sailajasyam))

## License

MIT License — see [LICENSE](LICENSE).
