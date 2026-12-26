"""Deterministic synthetic-data analysis fixture for runner self-tests.

This module intentionally reuses the real analysis boundary so the self-test
exercises the same CLI, artifact, and integrity paths as a real run.  It is not
a research result and must not be cited as one.
"""

from experiments.analysis import build_dataset, future_perturbation_control, run_walk_forward

__all__ = ["build_dataset", "run_walk_forward", "future_perturbation_control"]