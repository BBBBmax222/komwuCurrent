from __future__ import annotations

from rt_komwu_experiment import parse_args, run_experiment


if __name__ == "__main__":
    path = run_experiment(parse_args())
    print(f"Saved pilot-grid and long-run outputs to {path}")
