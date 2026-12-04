# Python 6-DOF Quadrotor UAV Simulator

A lightweight, pure-Python (**NumPy + Matplotlib**) 6-DOF nonlinear quadrotor dynamics, flight control, and disturbance observer simulator.

## Structure

```text
uav-python-sim/
├── .github/workflows/
│   └── ci.yml           # Automated unit test workflow
├── uav_sim/
│   ├── __init__.py
│   ├── dynamics.py      # 6-DOF nonlinear quadrotor plant & RK4 integrator
│   ├── controllers.py   # Cascaded PD, SMC, and FTCSMC controllers
│   └── observers.py     # LinearESO and smooth tanh NLESO observers
├── scripts/
│   ├── simulate.py            # Closed-loop 3D trajectory tracking demo
│   └── compare_controllers.py # Benchmark PD vs SMC vs FTCSMC + NLESO
├── tests/
│   └── test_uav_sim.py  # Unit tests for tracking & observer convergence
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Getting Started

```bash
pip install -r requirements.txt
python scripts/simulate.py
python scripts/compare_controllers.py
python -m unittest discover -s tests -v
```

## Author

- **Sailaja Kolluru** ([@sailajasyam](https://github.com/sailajasyam))

## License

MIT License — see [LICENSE](LICENSE).
