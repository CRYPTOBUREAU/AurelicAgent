# Analytical Methodology

What each stage computes, what it assumes, and how it can be wrong. Every
method name and version below appears verbatim in artifact provenance.

---

## 1. Ingest — `observation.ingest` v1.0.0

Validates required fields, numeric types, finiteness, declared value range,
declared channels and (optionally) timestamp monotonicity. A failing record
becomes a `Rejection` with a reason and is reported; it never becomes a
low-quality observation.

Exact duplicates collapse by content identity — two byte-identical records
produce one artifact. This removes the commonest source of double-counted
evidence at the earliest possible point. **Near**-duplicates are not collapsed
and remain a live hazard.

Declared assumptions: `sensor_timestamps_trusted`, `record_completeness`.

## 2. Normalisation — `observation.normalize` v1.0.0

Emits a new O0 artifact per raw record. Unit rescaling and time offsetting
only. The raw record is never edited.

## 3. Features — `features.extract` v1.1.0

Tumbling windows aligned to an absolute grid (`floor(t/W)*W`), default
`W = 600 s`. Windows with no observations emit nothing (D-12).

| family | features |
| --- | --- |
| TEMPORAL | `event_count`, `event_rate`, `mean_iei`, `iei_jitter_s`, `iei_cv`, `burst_density`, `spectral_period_s`, `spectral_peak_ratio` |
| STATISTICAL | `value_mean`, `value_std`, `value_median`, `value_q25`, `value_q75`, `value_entropy_bits` |
| RECURRENCE | `motif_count`, `motif_coverage`, `recurrence_interval_s` |
| DRIFT | `drift_js` |
| RELATIONAL | `synchrony_with_<channel>` |

`iei_cv` is the workhorse: ≈0 for a clock, ≈1 for a Poisson process. It is what
lets the periodicity detector refuse the spectral peaks a bursty memoryless
process produces.

`spectral_peak_ratio` is the largest non-DC peak's share of total power in the
binned event-count spectrum (64 bins per window). It is a descriptive statistic,
not a p-value.

`drift_js` is the Jensen–Shannon divergence between a window's value histogram
and the previous window's, on globally fixed bins.

Declared assumptions: `window_alignment`, `global_discretization`,
`absence_is_not_evidence`.

**Cost.** Every feature cites every observation in its window as a provenance
input. A 60-observation window produces 60 edges per feature. This is why
"can every feature be traced to its observations?" is answered mechanically
rather than argued — and it is why the store holds ~2,400 artifacts and ~40,000
edges for a 623-observation benchmark.

## 4. Baselines — `baseline.fit` v1.0.0

Three kinds: `HISTORICAL` (a declared prefix), `ROLLING` (the *k* windows
strictly preceding the point being judged), `CONTEXTUAL` (per context key).

Fitting uses robust estimators on a trimmed sample:
```
expected  = median(trimmed)
tolerance = median(trimmed) ± 3.5 × MAD(trimmed)
```
Both robust *and* classical summaries are recorded, because their disagreement
is the contamination signal.

### How baselines get contaminated

This is not a hypothetical hazard. Four mechanisms, and what this
implementation can and cannot see:

1. **Anomalous history.** The fitting window contains the behavior the baseline
   is supposed to treat as exceptional. *Detectable:* trimmed and untrimmed
   estimates diverge and `suspect_fraction` rises. Measured in the
   `baseline_poisoning` benchmark: 1 of 4 baselines flagged itself, with a
   robust-vs-classical shift of 7.5 MADs.
2. **Regime straddling.** The fitting window spans a change point, so the
   baseline describes a mixture that never occurred. *Partly detectable:* MAD
   inflates and the distribution goes bimodal, but no bimodality test is run in
   the MVP.
3. **Rolling self-poisoning.** A rolling baseline absorbs the drift it is meant
   to flag, so a slow move is never anomalous with respect to itself.
   **Not detectable from inside the rolling baseline.** Mitigated only by
   excluding the judged point from its own fit, and by also fitting a
   historical baseline for comparison.
4. **Adversarial conditioning.** A process deliberately shifts slowly enough to
   move the baseline. **Indistinguishable from (3) by construction.**

`fit_fraction` (default 0.35) is the single most consequential parameter in the
pipeline: it decides what "normal" means. It is recorded in provenance for
exactly that reason.

## 5. Anomaly detection — `detection.anomaly.robust_z` v1.1.0

Robust z against the baseline centre and MAD, threshold 3.5.

Confidence is an **empirical exceedance rate**, not a Gaussian tail:
```
p          = (#baseline windows at least as extreme + 1) / (n + 1)
confidence = 1 − p, capped at 1 − 1/(n+1)
```
This makes no normality assumption and is *bounded by the baseline sample
size*. A baseline of 8 windows cannot express more than 0.89 confidence, which
is right: 8 windows cannot tell you something happens less than once in fifty.
A detector mapping z to a Gaussian tail would report 0.9999 from the same data.

If the baseline flagged itself as contaminated, every anomaly derived from it
carries that caveat.

## 6. Periodicity — `detection.periodicity.spectral_cv_agreement` v1.1.0

Requires *agreement* between two independent statistics: the spectral peak
share (≥0.20) and the interval CV (≤0.45). Requiring agreement costs
sensitivity and buys the thing that matters — a bursty Poisson process produces
spectral peaks readily, and CV near 1.0 refuses them. Verified in
`tests/test_analytics.py::test_periodicity_requires_spectral_and_interval_agreement`.

Known ambiguity, asserted in the tests rather than hoped for: a spectral peak
at period *P* cannot be separated from one at *P*/2 or *P*/3 when harmonics
carry comparable power.

## 7. Recurrence and bursts

`detection.recurrence.motif` v1.0.0 — repeated 3-grams over interval symbols
quantised on globally fitted breakpoints. No chance-level correction for
sequence length, so short windows are over-credited; this is stated in the
detector's limitations and in its confidence basis.

`detection.burst.interval_density` v1.0.0 — fraction of intervals shorter than
0.5× the window median.

## 8. Drift — `detection.drift.js_threshold` v1.0.0

Per-window JS divergence above 0.25 bits. Compares each window only with its
predecessor, so a slow monotone drift produces small per-step divergences and
may be missed entirely while the endpoints differ completely.

## 9. Change points — `changepoint.binary_segmentation.permutation` v1.1.0

Binary segmentation. At each level, the split maximising

```
sqrt(k(n−k)/n) × |mean_left − mean_right| / sd_total
```

is found, and the **maximised** statistic is compared against its own
permutation distribution (499 permutations, fixed seed). Testing the maximum
rather than a pre-chosen split is what keeps the p-value honest; scanning n−1
splits and reporting the best without correction manufactures change points in
white noise.

Confidence = 1 − p, capped at 1 − 1/(n_permutations+1).
Temporal resolution is one feature window and is reported as
`time_uncertainty_s`.

**Known failure — symmetric excursion.** A → B → A of comparable durations is
frequently missed *entirely*. No single split separates such a series, so the
maximised statistic is small while the permutation null over the same bimodal
values is large. Demonstrated in the `regime_excursion` benchmark scenario
(recall 0.000) and asserted in
`tests/test_adversarial.py::test_a_symmetric_excursion_is_missed_and_the_miss_is_documented`.

## 10. Covariation and relationship

`detection.covariation.lagged_pearson` v1.0.0 (O1) — best |r| over integer lags
in ±3 windows, with a permutation p-value. The lag is selected by scanning,
which inflates |r|; that is stated in the confidence caveats.

`relationship.promote` v1.0.0 (O2) — the promotion is where the number becomes
a claim, and therefore where three questions are answered on the record:

- **Confounding:** each measured control series is linearly partialled out of
  both sides; the largest attenuation is recorded. A large attenuation does not
  prove confounding and a small one does not rule it out, so the output is
  `confounding_plausible`, never `confounded`. Unmeasured confounders are
  outside the reach of any procedure that only sees measured series.
- **Stability:** r recomputed on disjoint halves.
- **Identifiability:** direction of dependence is never identifiable from
  passive observation and is always reported as such.

## 11. Synchrony

`detection.synchrony.coincidence_ratio` v1.0.0 (O1) — per window, the fraction
of left-channel events with a right-channel event within ±3 s, compared with the
Poisson independence expectation `1 − exp(−2·tolerance·rate)`.

Scored **per window, not pooled.** Two independent streams at near-equal periods
average out to no excess over a long record while spending individual windows
locked together; pooling first hides exactly the effect the coincidence hazard
is about.

`relationship.promote_synchronization` v1.0.0 (O2) — if both channels are
independently periodic with periods within 15% of each other, the excess is
attributed to period proximity, the relationship is marked `CONFOUNDED` and its
confidence is cut to a quarter. This does not prove the streams are
independent; it states that the observations do not distinguish synchronisation
from period proximity.

## 12. State estimation

Three steps, deliberately not one classifier.

**Segmentation.** Change-point times become segment boundaries. No change
points means one segment — a finding, not a failure.

**Regimes** (`state.regime.agglomerative` v1.0.0, O2) — complete-linkage
agglomeration of segment vectors in robust-z feature space under a distance
threshold of 1.5. Labels are ordinal (`REGIME_1`) and never drawn from the
world.

**States** (`state.assign.nearest_regime` v1.1.0, O3) — a span is assigned to
its nearest regime only if the normalised margin to the next-nearest exceeds
`discrimination_margin` (default 0.12). Otherwise the label is `UNKNOWN`, the
`Unknown` code is `AMBIGUOUS`, and identifiability is `NON_IDENTIFIABLE`.

Two honesty corrections that the tests forced (D-14):
- A span that is the sole member of the regime it matched is reported at
  **zero confidence** — the match is definitional, not evidential.
- When only one regime exists over the whole record, the margin is `0.0`, not
  `1.0`, and identifiability is `NON_IDENTIFIABLE`.

## 13. Hypotheses — `hypothesis.generate.rule_based` v1.1.0

Rule-based. Every hypothesis is produced by a named rule that also names its
competitors, so alternatives exist *before* any evidence is weighed. That
ordering is the defence against lock-in: there is no code path in which a first
hypothesis is scored and a rival invented afterwards to justify the score.

Three families:

| family | members |
| --- | --- |
| `REGIME_CHANGE@t` | `H_REGIME_TRANSITION`, `H_OBSERVATION_ARTIFACT`, `H_STOCHASTIC_FLUCTUATION` |
| `TIMING_CHANGE@t` | `H_PROCESS_RETIMED`, `H_SAMPLING_ALIAS` |
| `REGIME_IDENTITY@s` | `H_GENERATED_BY_<regime>` for each of the top two candidates |

The third family exists specifically to produce sets that *cannot* be
adjudicated. An implementation that only generates hypotheses it can settle
never demonstrates the behavior the architecture requires.

## 14. Falsification — `hypothesis.falsify` v1.0.0

Seven machine-evaluable predicates (`CHANGEPOINT_ABSENT_IN_WINDOW`,
`STATE_LABELS_EQUAL`, `FEATURE_SHIFT_BELOW`, `ANOMALY_RATE_ABOVE`,
`OBSERVATION_COUNT_BELOW`, `PERIODICITY_PERSISTS_ACROSS`,
`RELATIONSHIP_SURVIVES_CONTROL`), each optionally negated.

Three outcomes, all recorded: `TRUE` (effect applied), `FALSE`,
`NOT_EVALUABLE`. **`NOT_EVALUABLE` is not a pass** — a hypothesis whose
falsifiers are all non-evaluable is treated as untested, not as unfalsified.

A condition that holds also emits contradictory `Evidence`, so falsification
flows into the same accounting as support and cannot be lost.

## 15. Adjudication — `hypothesis.adjudicate` v1.1.0

Support and contradiction are aggregated **separately** and never netted before
comparison: "two strong supports and two strong contradictions" is a different
situation from "no evidence", and one number cannot tell them apart.

Both are computed over *independent observational basis* (§16 below).

A family is decided only if the leading net support is ≥0.3 and the normalised
margin over the runner-up is ≥0.20. Otherwise no leader is named and the set
carries an `Unknown` naming the two hypotheses the data failed to separate and
what would separate them.

Order-invariance: members are processed in sorted label order, and an exact tie
is undecided — there is no tiebreak on order, index or id.

## 16. Evidence independence — `evidence.attach` v1.0.0

An anomaly, the change point beside it, and the transition inferred from that
change point are three artifacts and one observation set. Each `Evidence`
carries the O0 set its source rests on; `aggregate()` credits
`weight × novel_fraction` and drops items ≥80% redundant.

In the primary benchmark this turns a naive support of 5.35 into an independent
support of 0.60 for the leading hypothesis. The difference is the length of the
pipeline, not the strength of the case.

**Residual weakness:** novelty is measured on the observation set only. Two
statistics over the same window are correctly discounted; two windows of a
strongly autocorrelated series are not.

## 17. Fingerprints — `fingerprint.build` v1.0.0

Aggregates existing artifacts; computes nothing new and claims nothing new, so
it is lateral. Coverage is estimated as the fraction of the window not inside a
gap, where a gap is an interval longer than 4× the median observed interval.

**This coverage estimator measures observation *regularity*, not *completeness*.**
Uniform thinning is invisible to it: the sparse-sampling benchmark discards 82%
of events and coverage still reads 87%. The number is wrong and is the number
every downstream confidence is implicitly conditioned on.

Comparison (`fingerprint.compare` v1.0.0) is per profile, with
`causal_claim: Literal["NONE"]` and `identity_claim: Literal["NONE"]` — the
schema has no field in which a causal reading could be stored.

## 18. Assessment — `assessment.build` v1.1.0

Sections are separate typed lists at separate levels, so a consumer reading the
JSON cannot mix a detection with an inference. Confidence is reported per
epistemic level and never pooled: a single number spanning O1 and O4 would imply
the levels are commensurable and invite exactly the collapse the architecture
forbids.

The renderer is a pure projection. Every statement in the text appears verbatim
in the object — that constraint is what keeps the language layer from
manufacturing evidence, and it is asserted in
`tests/test_integration.py::test_rendered_text_adds_no_claims_absent_from_the_object`.
