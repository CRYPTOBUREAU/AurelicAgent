"""Shared fixtures.

The pipeline fixtures use a deliberately small world and reduced permutation
counts.  Both are recorded in the artifacts' provenance, so a test run and a
benchmark run are distinguishable from their outputs rather than from a
comment.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pbi import pipeline as pipeline_mod  # noqa: E402
from pbi.changepoint import ChangePointConfig  # noqa: E402
from pbi.detection import RelationalConfig  # noqa: E402
from pbi.models import Sensor, Target  # noqa: E402
from pbi.provenance import ArtifactStore  # noqa: E402
from pbi.synthetic import scenario_regime_sequence  # noqa: E402


@pytest.fixture
def store() -> ArtifactStore:
    return ArtifactStore(":memory:", run_id="test-run")


@pytest.fixture
def target() -> Target:
    return Target(id="target-test", name="target-test")


@pytest.fixture
def sensor() -> Sensor:
    return Sensor(
        id="sensor-test",
        name="sensor-test",
        modality="synthetic",
        nominal_sampling_interval_s=60.0,
        channels=["latency"],
    )


@pytest.fixture
def fast_config() -> pipeline_mod.PipelineConfig:
    config = pipeline_mod.PipelineConfig()
    config.changepoint = ChangePointConfig(n_permutations=99, seed=7)
    config.relational = RelationalConfig(n_permutations=99, permutation_seed=7)
    return config


@pytest.fixture
def small_world():
    """Two regimes over two hours each: enough to change, quick to analyse."""
    return scenario_regime_sequence(span_s=3600.0, order=("A", "B"))


@pytest.fixture
def pipeline_run(store, fast_config, small_world):
    target = Target(id="target-alpha", name="target-alpha")
    sensor = Sensor(id="sensor-1", name="sensor-1", modality="synthetic", channels=["latency"])
    result = pipeline_mod.run(
        store, small_world.records, target, {sensor.id: sensor}, fast_config
    )
    return store, result, small_world.ground_truth
