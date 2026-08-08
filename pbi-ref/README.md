# pbi-ref — PBI-REF-001 Candidate Implementation

**Passive Behavioral Intelligence reference implementation.**
Independent candidate for the Chamber of Intelligence. **NOT CANONICAL.**

A small, executable, inspectable analytical pipeline that infers behavioral
properties from passively observed data — and that is built so that the
difference between *what was observed*, *what was derived*, *what was inferred*,
*what was hypothesized*, *what was attributed* and *what was concluded* is
enforced by the type system rather than by developer discipline.

---

## Installation

Python 3.11+.

```bash
cd pbi-ref
pip install -e ".[dev]"
```

Two runtime dependencies: `pydantic` and `numpy`. Persistence is stdlib
`sqlite3`. No distributed infrastructure, no cloud services, no GPUs.

## Quick start

```bash
# 1. generate a synthetic world (records and hidden ground truth, separate files)
python -m pbi.cli synth --scenario regime_sequence --out datasets/synthetic

# 2. ingest raw records into an append-only store
python -m pbi.cli ingest --db pbi.db \
    --records datasets/synthetic/regime_sequence.records.jsonl

# 3. fit baselines and see their contamination reports
python -m pbi.cli baseline --db pbi.db

# 4. run the analytical pipeline
python -m pbi.cli analyze --db pbi.db

# 5. read the assessment
python -m pbi.cli assess --db pbi.db

# 6. reconstruct the evidentiary chain behind it
python -m pbi.cli explain --db pbi.db
```

The full worked example, stage by stage:

```bash
python examples/run_pipeline.py
```

Evaluations:

```bash
python -m experiments.blind_eval      # ground truth withheld from the pipeline
python -m experiments.adversarial     # the eight hazards of PBI-ARCH-001 §22
python -m pytest -q                   # 148 tests, ~2 minutes
```

## The epistemic ladder

```
O0   Observation          what a sensor recorded
O0D  Derived measurement  arithmetic over observations           [added, D-02]
O1   Pattern              structure claimed within a series
O2   Relationship         structure claimed between series
O3   State inference      a latent regime attributed to a span
O4   Hypothesis           a candidate explanation
O5   Attribution          an explanation bound to an actor        [never generated]
O6   Conclusion           a position adopted                      [never generated]
```

Two rules, enforced in the base artifact's constructor:

- **PROMOTE** — an artifact sits exactly one rung above its highest input.
- **LATERAL** — an artifact sits at the same rung as its highest input.

Anything else raises `EpistemicViolation` before the object exists. So:

```python
>>> Hypothesis(provenance=Provenance(..., inputs=[observation.ref()]), ...)
EpistemicViolation: Hypothesis: illegal promotion O0 -> O4. Promotion moves
exactly one rung; this skips 4 rung(s). Build the intermediate artifact
explicitly instead.
```

**Confidence and epistemic level are independent.** A 0.999-confidence pattern
is still a pattern. This is asserted, not assumed
(`tests/test_epistemics.py::test_confidence_does_not_change_epistemic_level`).

## What the system will not say

- It will not return an unexplained score. `Uncertainty.basis` is a required
  non-empty string, and `DetectionRecord.limitations` is a required non-empty
  list — a detector whose author cannot name one way it fails cannot be built.
- It will not conclude. `PBIAssessment.is_conclusion` is `Literal[False]`, and
  no code path produces an O5 or O6 artifact.
- It will not claim that behavioral similarity implies common origin.
  `FingerprintComparison.causal_claim` is `Literal["NONE"]`; there is no field
  in which the opposite could be recorded.
- It will not overwrite an observation. The store's SQLite triggers reject
  `UPDATE` and `DELETE`; correction is `A → invalidated → B`, three records.
- It will not pick a winner it cannot justify. When the margin between the two
  best hypotheses is below threshold, the set names no leader and carries an
  `Unknown` saying which two the data failed to separate, and what would
  separate them.

## Repository structure

```
pbi-ref/
├── README.md
├── pyproject.toml
├── docs/
│   ├── PBI-ARCH-001.md      reconstructed architecture (see D-01)
│   ├── PBI-SCHEMA-001.md    the data model as implemented
│   ├── PBI-REF-001.md       this candidate: status, recommendations, future work
│   ├── deviations.md        every interpretation and departure, with consequences
│   ├── methodology.md       what each method computes and how it fails
│   ├── benchmark.md         synthetic world, blind evaluation, adversarial suite
│   └── limitations.md       failure analysis and the §31 self-audit
├── pbi/
│   ├── models/              typed, frozen, content-addressed artifacts
│   │   ├── epistemics.py    the ladder and the rules that police it
│   │   ├── base.py          Artifact, Provenance, Uncertainty, Unknown, …
│   │   ├── core.py          Observation → Feature → Pattern → State
│   │   ├── hypothesis.py    Hypothesis, Evidence, falsification, Attribution
│   │   ├── fingerprint.py   structured behavioral description
│   │   └── assessment.py    the reporting object
│   ├── observation/         ingest, validate, normalize, invalidate
│   ├── features/            O0D extraction + numeric primitives
│   ├── baseline/            historical, rolling, contextual + contamination
│   ├── detection/           anomaly, periodicity, recurrence, drift, relational
│   ├── changepoint/         binary segmentation with a permutation null
│   ├── state/               regimes (O2) → states (O3) → transitions
│   ├── hypothesis/          generation, falsification, adjudication
│   ├── evidence/            links + independence accounting
│   ├── fingerprint/         build and compare
│   ├── provenance/          append-only store + lineage graph
│   ├── assessment/          build, render, explain
│   ├── synthetic/           worlds with hidden ground truth
│   ├── pipeline.py          the stage sequence
│   └── cli.py               pbi synth|ingest|baseline|analyze|…
├── schemas/                 generated JSON Schema + _index.json
├── datasets/synthetic/      generated records and truth (separate files)
├── experiments/             blind_eval.py, adversarial.py
├── tests/                   148 tests
└── examples/run_pipeline.py
```

## Reproducibility

Artifact ids are `blake2b` digests of the artifact's semantic content, with
wall-clock fields excluded. Two runs over the same records with the same method
versions and parameters produce **byte-identical ids**, so a divergence in ids
is by construction a divergence in content. A change to any parameter changes
the assessment id. Both are tested.

## Honest summary of results

From `docs/benchmark.md`:

| | |
| --- | --- |
| change-point recall (primary scenario) | **1.000** (precision 0.600) |
| state classification | 1.000 duration-weighted, **+2 over-segmentation** the metric refuses to penalise |
| hypothesis families decided | 7 / 9; the 2 undecided are the 2 spurious change points |
| under 82% event loss | returns `INSUFFICIENT_DATA`, claims nothing |
| adversarial mimicry | **fooled** (similarity 0.782) and says so; refuses the identity claim |
| symmetric excursion A→B→A | **missed entirely**, and the miss is silent — the most serious gap |
| baseline poisoning | 1 of 4 baselines flags itself; the suppressed anomalies are unrecoverable |
| evidence double-counting | naive support 5.35 → independent support 0.60 |
| confidence calibration | measured for change points only; `calibrated=False` everywhere |

Nothing here was tuned against the benchmark. Four changes were made after
seeing benchmark output, all correctness fixes, all disclosed in
`docs/benchmark.md` §4. Two known failures were left unfixed deliberately so
that the Chamber sees them.

## Scope

Synthetic data only. No active probing, no privileged access, no target
manipulation, no attribution. See PBI-ARCH-001 §18–19 as reconstructed in
`docs/PBI-ARCH-001.md`.

## Status

**Independent candidate.** The canonical implementation will be determined by
the Chamber after comparative synthesis across participating systems. Read
`docs/deviations.md` first — particularly D-01, which explains that the
authoritative input specifications were never supplied and that this candidate
was built against a reconstruction.
