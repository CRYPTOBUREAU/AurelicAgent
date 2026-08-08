# PBI-REF-001 — Reference Implementation (Independent Candidate)

**Status: independent candidate. NOT CANONICAL.**

One implementation's answer to PBI-BUILD-001A, entering the Chamber's
comparative evaluation. Its value lies as much in the places it fails as in
the places it works, and both are documented.

---

## 1. What was built

An executable analytical pipeline over synthetic behavioral data:

```
INGEST → VALIDATE → NORMALIZE → FEATURES → BASELINE → DETECTION
      → CHANGE POINTS → STATE → HYPOTHESES → EVIDENCE → FALSIFICATION
      → ADJUDICATION → FINGERPRINT → ASSESSMENT
```

Two runtime dependencies (`pydantic`, `numpy`), SQLite for persistence, 148
tests, and a command-line interface that runs the whole thing without touching
an internal object.

## 2. The central design decision

The brief asks that the distinction between observed, derived, inferred,
hypothesized, attributed and concluded be made *structurally difficult to
violate*. This implementation takes that literally: the distinction is enforced
by the constructor of the base artifact class.

Every artifact declares a level and a derivation mode. `PROMOTE` moves exactly
one rung; `LATERAL` moves none; anything else raises `EpistemicViolation`
before the object exists.

The consequence is that several designs became impossible and had to be
rebuilt, and the rebuilt versions are better:

- A `Hypothesis` cannot be built from `Observation`s. It must cite something at
  O3. Operationally: *you may not explain behavior you have not first committed
  to a reading of.*
- A correlation coefficient and the claim that two channels are related had to
  become two objects, because one is a measurement and the other is an
  assertion. The confounding check then had an obvious home: the promotion
  between them.
- A regime (a similarity class over segments) and a state (a latent condition
  attributed to a span) had to separate for the same reason. The state
  engine's decision to decline then had an obvious home too.

Rung-skipping errors were not obstacles to route around. Each one pointed at a
conflation in the design.

## 3. Status of each requirement

| § | requirement | status |
| --- | --- | --- |
| 6 | all core data objects | **IMPLEMENTED** — 22 artifact types + 2 declarations |
| 7 | raw observation immutability | **IMPLEMENTED** — frozen models, SQLite triggers, A→invalidated→B |
| 8 | provenance answers six questions | **IMPLEMENTED** — all six tested |
| 9 | epistemic ladder, no silent promotion | **IMPLEMENTED** — enforced at construction, 8 rungs (D-02) |
| 10 | UNKNOWN is a valid result | **IMPLEMENTED** — 6 codes, each with `resolved_by`, tested |
| 11 | falsification and lifecycle | **IMPLEMENTED** — 7 machine-evaluable predicates, status as an immutable fold |
| 12 | baseline engine | **IMPLEMENTED** — historical, rolling, contextual; contamination reported on every fit |
| 13 | feature vocabulary | **IMPLEMENTED** — 5 families, 19 feature types; relational realised at O1/O2 (D-03) |
| 14 | detection engine | **IMPLEMENTED** — anomaly, periodicity, recurrence, burst, drift, covariation, synchrony, change point |
| 15 | state engine | **IMPLEMENTED** — regimes, states, transitions, UNKNOWN, competing interpretations |
| 16 | hypothesis engine | **IMPLEMENTED** — rule-based, 3 families, competitors generated first |
| 17 | behavioral fingerprint | **IMPLEMENTED** — all 12 profiles, structured, never a hash |
| 18 | fingerprint comparison | **IMPLEMENTED** — per profile, `causal_claim: NONE` unrepresentable otherwise |
| 19 | PBI assessment | **IMPLEMENTED** — all 10 sections, machine- and human-readable |
| 20 | synthetic world with hidden truth | **IMPLEMENTED** — regimes A/B/C/D, 8 scenarios |
| 21 | blind evaluation | **IMPLEMENTED** — 4 scenarios, all metrics, optimisation disclosed |
| 22 | adversarial tests | **IMPLEMENTED** — all 8 hazards, exposed rather than claimed defeated |
| 23 | testing standard | **IMPLEMENTED** — unit, integration, schema, provenance, epistemic, adversarial, reproducibility |
| 24 | CLI | **IMPLEMENTED** — 9 subcommands |
| 25 | explainability | **IMPLEMENTED** — `pbi explain` reconstructs the chain to O0 |
| 26 | documentation | **IMPLEMENTED** — this file plus 6 others |
| — | O5 attribution generator | **NOT IMPLEMENTED** — schema present, deliberately unreachable (D-06, §27) |
| — | O6 conclusion generator | **NOT IMPLEMENTED** — same |
| — | calibrated confidence | **PARTIAL** — measured for change points only; `calibrated=False` everywhere |
| — | contextual baselines in the pipeline | **PARTIAL** — implemented and tested, not wired into `pipeline.run` |
| — | bimodality test for regime straddling | **PROPOSED** — see `docs/limitations.md` |
| — | excursion-aware change-point model | **PROPOSED** — the most valuable single fix |
| — | coverage against a declared nominal rate | **PROPOSED** — the second most valuable |

## 4. What the benchmark showed

Full numbers in `docs/benchmark.md`. The four results worth carrying into a
comparison:

**It found the changes it was designed to find.** Recall 1.000 on the primary
scenario, zero localisation error, and it recognised the return to a previously
seen regime.

**It declined where declining was right.** The two spurious change points
produced two *undecided* hypothesis families; the system refused to explain
changes that did not happen. Under 82% event loss it returned
`INSUFFICIENT_DATA` rather than inventing structure.

**It was fooled by adversarial mimicry and said so.** Regime D scores 0.996
similarity on the temporal signature against the genuine regime A. That is the
correct result — passive observation of arrival times cannot distinguish one
clock from two interleaved clocks — and the comparison refuses to convert it
into an identity claim.

**It failed silently on symmetric excursions.** A → B → A produces no change
point, one state and no hypotheses, and nothing in the output distinguishes
that from a genuinely stable record. This is the most serious gap in the
candidate and it was left unfixed deliberately, so the Chamber sees it.

## 5. Recommended changes to PBI-ARCH-001

1. **Add a rung for derived measurement (O0D).** A `Feature` is neither an
   observation nor a pattern, and forcing it into either destroys the
   observed/derived distinction §2 requires. (D-02)

2. **Define what a legal promotion is.** "Do not silently promote" is not
   checkable. *Promotion moves exactly one rung; aggregation is lateral;
   anything else is an error* is checkable, and it caught three real design
   conflations in this implementation. (D-05)

3. **Split "correlation / relationship" across O1 and O2.** The coefficient is a
   measurement; the relationship is a claim. Keeping them at one level makes the
   confounding check homeless. (D-03)

4. **Separate `BehavioralRegime` (O2) from `BehavioralState` (O3).** §6 lists
   them together; they make different claims. (D-04)

5. **State that the assessment is not a conclusion.** §19's structure reads like
   a verdict while §9 places conclusions two rungs above what an MVP can reach.
   Make `is_conclusion` explicit in the specification. (D-06)

6. **Require every `Unknown` to state what would resolve it.** An unknown that
   cannot name its resolver is a shrug.

7. **Require falsification conditions to be machine-evaluable.** Prose
   conditions cannot fail, and a condition that cannot fail is decoration.

8. **Add a requirement that detectors declare their blind spots as data.**
   §14's "limitations" should be a non-empty required field, not prose in a
   report. It forces each author to name one way their detector is wrong, and
   those admissions end up in the assessment where a reader sees them.

## 6. Recommended changes to PBI-SCHEMA-001

1. **`Uncertainty.basis` mandatory and non-empty.** §14 forbids unexplained
   scores; the schema should make an unexplained score unrepresentable. (D-07)

2. **`Uncertainty.calibrated` defaulting to `False`,** with calibration a claim
   that must be earned by measurement. (D-08)

3. **Evidence as a separate artifact pointing at hypotheses,** not a field on
   them. A frozen hypothesis with an evidence list cannot express
   `SUPPORTED → WEAKENED`. (D-09)

4. **Hypothesis status as a fold over immutable revisions,** not a field. This
   is what makes the one-way-confidence model unrepresentable rather than
   merely discouraged. (D-09)

5. **`Evidence.root_observation_ids` as a required field.** Without the
   observational basis on the evidence object, independence cannot be computed
   and support scores measure pipeline depth. (D-10)

6. **`causal_claim` and `identity_claim` as `Literal["NONE"]` on fingerprint
   comparisons.** A comparison that *could* record a causal reading eventually
   will.

7. **`Target` and `Sensor` as declarations outside the artifact taxonomy.** They
   have no provenance and no confidence; giving them artifact status invites
   treating a declaration as a finding. (D-11)

8. **Content-addressed ids.** Making identity a digest of semantic content
   turns reproducibility from a property to be tested into a property that
   cannot fail silently.

## 7. Future work

Ordered by value to a next iteration:

1. **Excursion-aware change-point detection** — the single most valuable fix.
2. **Coverage relative to a declared nominal rate** — the `Sensor` field already
   exists and is unused.
3. **A "detector blind spot" `Unknown`** — so a missed excursion produces
   `UNKNOWN: this detector cannot see shape X` rather than silence.
4. **Block-permutation nulls** to respect autocorrelation in every permutation
   test.
5. **Calibration across all detectors**, measured on a larger synthetic corpus,
   with `calibrated=True` earned rather than assumed.
6. **A cross-run regime registry** so fingerprint transition histories become
   comparable between targets.
7. **Variance and distribution-shape change-point statistics** alongside the
   mean-shift one.
8. **Bimodality testing in baseline fitting** to detect regime straddling
   (contamination mechanism 2).
9. **Contextual baselines wired into the pipeline** — implemented and tested,
   currently reachable only through the API.
10. **An excursion / multi-scale segmentation benchmark suite** larger than the
    four scenarios currently scored.
