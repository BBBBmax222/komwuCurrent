from __future__ import annotations

import argparse

from rt_komwu_experiment import parse_args as parse_experiment_args, run_experiment


def build_arg_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        description=(
            "Compatibility wrapper. Use rt_komwu_experiment.py for the cleaned RT/localized-EO harness."
        )
    )


if __name__ == "__main__":
    args = parse_experiment_args()
    run_experiment(args)
