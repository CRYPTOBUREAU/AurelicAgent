"""Shared harness for the evaluation experiments.

The single most important property of this module is what it does *not* do:
:func:`run_world` receives a :class:`WorldData` and passes only
``world.records`` into the pipeline.  The ground truth stays in the caller's
hands and is used exclusively for scoring after the run has finished.
"""

from __future__ import annotations

from dataclasses import dataclass

from pbi import pipeline as pipeline_mod
from pbi.models import Sensor, Target
from pbi.provenance import ArtifactStore
from pbi.synthetic import GroundTruth, WorldData


@dataclass
class RunOutcome:
    store: ArtifactStore
    result: pipeline_mod.PipelineResult
    truth: GroundTruth | None


def declare(world: WorldData) -> tuple[Target, dict[str, Sensor]]:
    target_id = sorted({str(r["target_id"]) for r in world.records})[0]
    target = Target(id=target_id, name=target_id)
    sensors: dict[str, Sensor] = {}
    for sensor_id in sorted({str(r["sensor_id"]) for r in world.records}):
        channels = sorted(
            {str(r["channel"]) for r in world.records if str(r["sensor_id"]) == sensor_id}
        )
        sensors[sensor_id] = Sensor(
            id=sensor_id, name=sensor_id, modality="synthetic", channels=channels
        )
    return target, sensors


def run_world(
    world: WorldData,
    config: pipeline_mod.PipelineConfig | None = None,
    run_id: str = "experiment",
) -> RunOutcome:
    """Run the pipeline over a world's records; keep truth out of the pipeline."""
    target, sensors = declare(world)
    store = ArtifactStore(":memory:", run_id=run_id)
    result = pipeline_mod.run(store, world.records, target, sensors, config)
    return RunOutcome(store=store, result=result, truth=world.ground_truth)


def heading(title: str) -> str:
    return f"\n{'=' * 78}\n{title}\n{'=' * 78}"


def bullet(text: str, indent: int = 2) -> str:
    return " " * indent + "- " + text
