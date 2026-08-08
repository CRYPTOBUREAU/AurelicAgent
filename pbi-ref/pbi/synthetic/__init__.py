"""Synthetic worlds with hidden ground truth."""

from .world import (
    DEFAULT_SEED,
    REGIME_SPECS,
    SCENARIOS,
    GroundTruth,
    RegimeSpan,
    WorldData,
    interleaved_times,
    periodic_times,
    poisson_times,
    scenario_baseline_poisoning,
    scenario_coincidence,
    scenario_collision,
    scenario_confounding,
    scenario_mimicry,
    scenario_regime_sequence,
    scenario_sparse_sampling,
)

__all__ = [
    "WorldData",
    "GroundTruth",
    "RegimeSpan",
    "SCENARIOS",
    "REGIME_SPECS",
    "DEFAULT_SEED",
    "periodic_times",
    "poisson_times",
    "interleaved_times",
    "scenario_regime_sequence",
    "scenario_mimicry",
    "scenario_confounding",
    "scenario_coincidence",
    "scenario_baseline_poisoning",
    "scenario_sparse_sampling",
    "scenario_collision",
]
