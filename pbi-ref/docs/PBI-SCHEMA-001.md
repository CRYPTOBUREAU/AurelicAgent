# PBI-SCHEMA-001 — Canonical Data Model (as implemented)

> **RECONSTRUCTED DOCUMENT.**
>
> The authoritative PBI-SCHEMA-001 was not supplied (see `deviations.md`,
> D-01). This file documents the data model `pbi-ref` actually implements,
> derived from the object list and requirements in the PBI-BUILD-001A brief.
> Machine-readable JSON Schema for every type is generated from the code by
> `python schemas/generate.py`; `schemas/_index.json` is the index.

---

## 1. Artifact taxonomy

Every persisted object is an **Artifact**: frozen, content-addressed, carrying
provenance. Three categories:

| category | examples | identity |
| --- | --- | --- |
| **Declarations** | `Target`, `Sensor` | analyst-supplied or content-derived |
| **Artifacts** | everything else | content digest of the semantic payload |
| **Runtime views** | `FeatureSeries`, `FeatureBundle` | not persisted |

## 2. Epistemic level assignment

| kind | level | mode | notes |
| --- | --- | --- | --- |
| `Observation` | O0 | ROOT | immutable; carries `raw` verbatim |
| `NormalizedObservation` | O0 | LATERAL | restates a raw record |
| `ObservationInvalidation` | O0 | LATERAL | additive exclusion |
| `Feature` | **O0D** | PROMOTE | derived measurement (D-02) |
| `Baseline` | **O0D** | LATERAL | expected behavior |
| `Pattern` | O1 | PROMOTE | incl. `COVARIATION`, `SYNCHRONY` (D-03) |
| `ChangePoint` | O1 | PROMOTE | separate from Pattern; consumed structurally |
| `Relationship` | O2 | PROMOTE | the claim, with confounding check (D-03) |
| `BehavioralRegime` | O2 | PROMOTE | similarity class over segments (D-04) |
| `BehavioralState` | O3 | PROMOTE | latent regime attributed to a span |
| `StateTransition` | O3 | LATERAL | joins two states |
| `Hypothesis` | O4 | PROMOTE | must be anchored at O3 |
| `Evidence` | = source | LATERAL | link, with observational basis |
| `FalsificationEvaluation` | = hypothesis | LATERAL | predicate outcome |
| `HypothesisRevision` | = hypothesis | LATERAL | immutable status change |
| `HypothesisSet` | = members | LATERAL | family + adjudication |
| `Attribution` | O5 | PROMOTE | **schema only, never generated** |
| `Conclusion` | O6 | PROMOTE | **schema only, never generated** |
| `BehavioralFingerprint` | = max input | LATERAL | structured description |
| `FingerprintComparison` | = max input | LATERAL | `causal_claim: NONE` |
| `PBIAssessment` | = max input | LATERAL | `is_conclusion: False` (D-06) |
| `Supersession` | = max input | LATERAL | replacement record |

**Derivation modes.** `ROOT` = no inputs, O0 only. `PROMOTE` = exactly one rung
above the highest input. `LATERAL` = same rung as the highest input. Any other
combination raises `EpistemicViolation` at construction.

## 3. Universal artifact fields

```
id                content digest, e.g. "pat:3f9c…"
kind              stable type name
epistemic_level   O0 | O0D | O1 | O2 | O3 | O4 | O5 | O6
derivation_mode   ROOT | PROMOTE | LATERAL
provenance        Provenance (required)
uncertainty       Uncertainty (required at O1 and above)
unknown           Unknown | null
supersedes        artifact id | null
created_at        wall clock — excluded from identity
```

## 4. Value objects

### `Provenance`
```
method             e.g. "detection.anomaly.robust_z"
method_version     e.g. "1.1.0"
parameters         full parameter set of the computation
inputs             [InputRef{id, kind, level, role}]
assumptions        [Assumption{name, statement, violated_if}]
code_version       "pbi-ref/0.1.0"
run_id             volatile — excluded from identity
created_at         volatile — excluded from identity
```

### `Uncertainty`
```
confidence   float in [0, 1]
basis        REQUIRED non-empty string: how the number was produced
interval     (lo, hi) | null
calibrated   bool — always False in this implementation (D-08)
caveats      [str]
```

### `Unknown`
```
code              UNKNOWN | UNRESOLVED | NON_IDENTIFIABLE
                  | INSUFFICIENT_DATA | AMBIGUOUS | CONFOUNDED
statement         what is not known
blocking_factors  why
resolved_by       what would settle it
scope             where it applies
```

### `Identifiability`
```
status               IDENTIFIABLE | PARTIALLY_IDENTIFIABLE
                     | NON_IDENTIFIABLE | CONFOUNDED
discriminating_power normalised separation of best vs second-best, in [0, 1]
candidates_considered
confounders_present
reason
```

### `Observability`
```
window_start / window_end
sensors / channels
coverage_fraction
nominal_sampling_interval_s / observed_sampling_interval_s
gaps             [ObservationGap{start, end, reason}]
blind_spots / limitations
```

### `DetectionRecord`
```
method / method_version / parameters
statistic / statistic_name / threshold
limitations      REQUIRED, non-empty (D-07)
```

## 5. Identity and reproducibility

Ids are `blake2b-128` digests over canonical JSON of the artifact's semantic
payload, with volatile fields stripped and floats rounded to 9 decimals. Two
runs over the same records with the same method versions and parameters produce
byte-identical ids, so a divergence in ids is by construction a divergence in
content. Verified by `tests/test_integration.py::test_identical_inputs_reproduce_identical_artifact_ids`.

## 6. Storage invariants

SQLite, append-only, enforced by triggers:

```sql
CREATE TRIGGER artifacts_no_update BEFORE UPDATE ON artifacts
BEGIN SELECT RAISE(ABORT, 'artifacts are append-only: UPDATE is forbidden'); END;
```

The same applies to `DELETE`, to `edges` (provenance) and to `entities`
(declarations). Writes are idempotent: re-inserting identical content is a
no-op; inserting different content under an existing id would mean the digest
function is broken and raises.

## 7. Observation lifecycle

```
Observation A                     (O0, ROOT, immutable, raw retained)
     ├── NormalizedObservation    (O0, LATERAL, cites A)
     └── ObservationInvalidation  (O0, LATERAL, cites A)
              └── Observation B   (O0, ROOT, supersedes = A.id)
```

`store.effective_observations()` applies invalidations at read time. Everything
remains retrievable by id forever.

## 8. Hypothesis lifecycle

Status is not a field. It is a fold over `HypothesisRevision` artifacts ordered
by `sequence`:

```
PROPOSED → ACTIVE → SUPPORTED → WEAKENED → REJECTED → REOPENED → …
```

`Evidence` records point *at* hypotheses, so contradictory evidence found later
requires no mutation. This is what makes `SUPPORTED → WEAKENED` expressible at
all (D-09).

## 9. Evidence independence

```
Evidence.root_observation_ids   the O0 set the source artifact rests on
Evidence.basis_size             its cardinality
```

`aggregate()` credits `weight × novel_fraction` and drops items whose basis is
already ≥80% counted (D-10).
