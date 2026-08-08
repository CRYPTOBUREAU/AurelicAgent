# PBI-ARCH-001 — Foundational Architecture

> **RECONSTRUCTED DOCUMENT.**
>
> The authoritative PBI-ARCH-001 was not supplied with the task (see
> `deviations.md`, D-01). This file is a reconstruction of the architecture
> from the requirements stated in the PBI-BUILD-001A brief, and it is the
> specification `pbi-ref` was actually built against. Section numbers follow
> the brief. Where this document states something the brief did not, it is
> marked **[reconstruction]** and the reasoning is given.
>
> This is not the canonical PBI-ARCH-001 and must not be cited as such.

---

## 1. Purpose

Passive Behavioral Intelligence infers properties of a target system from
observable behavior alone, without intervention, privileged access or
manipulation of the target. The architecture exists to make the *epistemic
status* of every output explicit and mechanically checkable.

## 2. Primary engineering principle

The system must structurally preserve the distinction between:

```
WHAT WAS OBSERVED  ≠  WHAT WAS DERIVED   ≠  WHAT WAS INFERRED
                   ≠  WHAT WAS HYPOTHESIZED
                   ≠  WHAT WAS ATTRIBUTED ≠  WHAT WAS CONCLUDED
```

The distinction must be enforced by types, schemas, validation rules and
lifecycle states — not by developer discipline.

## 3. Pipeline

```
INGEST → VALIDATE → NORMALIZE → FEATURE EXTRACTION → BASELINE
      → PATTERN / ANOMALY DETECTION → CHANGE-POINT DETECTION
      → STATE ESTIMATION → HYPOTHESIS REPRESENTATION
      → EVIDENCE / PROVENANCE → BEHAVIORAL FINGERPRINT → PBI ASSESSMENT
```

Stages are one-directional. No stage may consume an artifact produced by a
later stage. **[reconstruction]** — the brief gives the order; the
one-directionality is inferred from it, and is what makes the ladder climbable
exactly once.

## 4. Core objects

`Target`, `Sensor`, `Observation`, `Feature`, `Baseline`, `Pattern`,
`Relationship`, `ChangePoint`, `BehavioralRegime`, `BehavioralState`,
`StateTransition`, `Hypothesis`, `HypothesisSet`, `Evidence`,
`FalsificationCondition`, `BehavioralFingerprint`, `PBIAssessment`,
`Provenance`, `Uncertainty`, `Identifiability`, `Observability`, `Unknown`.

Not every object requires sophisticated behavior in an MVP, but the schema
relationships must exist.

## 5. Immutability

Raw observations are immutable. An observation determined to be invalid is
never overwritten:

```
Observation A → Invalidated → Observation B
```

Derived objects may be superseded, but historical lineage must remain
reconstructable.

## 6. Provenance

Every derived artifact must be traceable to its inputs, and the system must be
able to answer:

1. Why does this hypothesis exist?
2. What observations support it?
3. Which algorithm produced the pattern?
4. Which version of that algorithm was used?
5. What assumptions were active?
6. What evidence contradicts it?

A system that cannot answer these is incomplete.

## 7. The epistemic ladder

```
O0 — Observation
O1 — Pattern
O2 — Correlation / Relationship
O3 — State inference
O4 — Hypothesis
O5 — Attribution
O6 — Conclusion
```

Levels may not be silently promoted. **Confidence and epistemic level are
independent axes**: `O1 + high confidence` does not imply `O4 + high
confidence`.

**[reconstruction]** The brief does not define what a legal promotion looks
like. `pbi-ref` adopts: promotion moves exactly one rung, aggregation is
lateral, anything else is an error (deviation D-05). It also inserts a rung
`O0D` for derived measurement (deviation D-02).

## 8. Unknown is a valid result

The system must be able to return `UNKNOWN`, `UNRESOLVED`, `NON_IDENTIFIABLE`,
`INSUFFICIENT_DATA`, `AMBIGUOUS`, `CONFOUNDED`.

The inference engine must not be designed around the assumption that every
observation requires an explanation. *"The available observations do not
discriminate between the candidate explanations"* is a correct answer, and this
behavior must be tested.

**[reconstruction]** `pbi-ref` additionally requires every `Unknown` to carry
`resolved_by` — a statement of what would settle it. An unknown that cannot say
what would resolve it is a shrug rather than an analytical output.

## 9. Falsification

Every significant hypothesis carries supporting evidence, contradictory
evidence, competing hypotheses, falsification conditions and discriminating
observations. Hypotheses move between `PROPOSED`, `ACTIVE`, `SUPPORTED`,
`WEAKENED`, `REJECTED`, `UNRESOLVED`, `REOPENED`. A one-way
"confidence increases forever" model is forbidden.

**[reconstruction]** `pbi-ref` requires falsification conditions to be
*machine-evaluable predicates* rather than prose. Prose conditions cannot fail,
and a condition that cannot fail is decoration.

## 10. Baselines

At minimum historical, rolling and (if practical) contextual baselines. A
baseline records its observation window, feature definitions, distributions,
expected behavior, tolerance, contamination controls and version. **How
baseline contamination could occur must be documented.**

## 11. Features

Temporal (frequency, periodicity, inter-event interval, latency, jitter, burst
density), statistical (mean, variance, quantiles, entropy, distributional
characteristics), recurrence (recurrence interval, repeated motif, event
density), relational (correlation, lagged correlation, synchronization) and
drift (distribution change, feature drift).

## 12. Detection

At minimum anomaly, recurrence, periodicity and change-point detection. Every
detection identifies its method, method version, parameters, inputs, output,
confidence and limitations. Unexplained scores are forbidden.

## 13. State

A minimal state inference mechanism able to represent distinct states, an
unknown state, and transitions between them. The estimator exposes supporting
evidence, candidate states, confidence, transition evidence and competing
interpretations. **A state label is never ground truth** unless explicitly
supplied as external ground truth.

## 14. Hypotheses

A structured hypothesis representation and a simple generation mechanism driven
by detected patterns and state transitions. If natural-language generation is
used it must *consume* structured evidence, never create it.

## 15. Fingerprints

A structured behavioral representation containing temporal signature, response
distribution, recurrence profile, entropy profile, synchronization profile,
anomaly profile, transition history, dependency graph, drift profile,
confidence, evidence and unknowns; plus target, observation window, version,
observability and provenance. **A fingerprint is not a hash.**

Comparison identifies similarity, divergence, shared features, distinct
features, confidence and observability limitations. Behavioral similarity does
**not** establish common causation or common identity.

## 16. Assessment

`OBSERVED`, `DETECTED`, `INFERRED`, `HYPOTHESES`, `COMPETING_HYPOTHESES`,
`IDENTIFIABILITY`, `UNKNOWN`, `FALSIFICATION`, `CONFIDENCE`, `PROVENANCE` —
machine-readable and human-readable.

## 17. Explainability

`pbi explain <assessment_id>` must reconstruct the evidentiary chain from an
assessment down through hypotheses, evidence, patterns, features and
observations, including competing hypotheses and falsification conditions.
This is a core capability, not a cosmetic one.

## 18. Exclusions

Out of scope for PBI-REF-001: autonomous active probing, ABI, production-scale
distributed processing, real-time surveillance infrastructure, proprietary
model introspection, model-weight analysis, cryptographic compromise,
privileged target access, autonomous attribution systems.

## 19. Security and ethical boundary

Synthetic, public, legally accessible and non-invasive data only. The
implementation must not be designed around unauthorized access or target
manipulation.

## 20. Optimisation target

Traceability, reproducibility, epistemic discipline, modularity, testability,
falsifiability — not impressive output. A system that honestly returns
*"insufficient evidence to distinguish H1 from H2"* is more successful than one
that confidently invents H1.
