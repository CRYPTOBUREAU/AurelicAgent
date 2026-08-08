# Known Limitations and Failure Analysis

Where this implementation is unreliable, stated plainly. Ordered roughly by
how much damage each could do to a real analysis.

---

## 1. Analytical failures

### 1.1 Symmetric excursions are missed silently · **SEVERE**

A → B → A of comparable durations produces **no** change point, one state and
no hypotheses. See `docs/benchmark.md` §2.2 and the detector's limitations list.

The failure mode is not "poorly localised" but "absent". Worse, the output of a
missed excursion is indistinguishable from the output of a genuinely stable
record: both say one regime, no transitions, no hypotheses. There is no
`Unknown` warning that the detector cannot see this shape.

*Mitigation available but not implemented:* an explicit two-changepoint
(excursion) model tested at the top level of segmentation, or a variance-based
statistic alongside the mean-shift one.

### 1.2 Coverage measures regularity, not completeness · **SEVERE**

`Observability.coverage_fraction` is computed from gaps relative to the
*observed* median inter-event interval. Uniform thinning is therefore invisible:
the sparse-sampling benchmark discards 82% of events and coverage reads 87%.

Every confidence in every assessment is implicitly conditioned on this number.
When it is wrong, it is wrong in the flattering direction.

*Mitigation available but not implemented:* coverage relative to a declared
nominal sampling interval (the `Sensor` field exists and is unused for this),
or a lower bound derived from the sensor's stated delivery guarantees.

### 1.3 Change-point detection sees only the mean

A change in variance, in periodicity, or in distribution shape at constant mean
is invisible to `changepoint.binary_segmentation.permutation`. Regime C in the
benchmark is caught because its *value* mean differs; a regime that changed only
its rhythm would be caught only through the `iei_cv` feature series, and only if
that series' mean moved.

### 1.4 Permutation nulls ignore autocorrelation

Both the change-point and covariation detectors permute windows under an
exchangeability assumption. Feature series are autocorrelated, so the effective
sample size is smaller than the number of windows and every p-value is
optimistic. This is declared as an assumption on the artifacts
(`window_exchangeability`, `exchangeability_under_null`) but not corrected.

### 1.5 Confidence is not calibrated anywhere

`Uncertainty.calibrated` is `False` on every artifact this system produces, and
nothing sets it. The one calibration measurement that exists (change points,
ECE 0.008 over 11 samples in a single bin) has no resolution and grades a
different question from the one the confidence answers.

Confidence values from different detectors are **not comparable**: some are
permutation p-value complements, some are empirical exceedance rates, and some
are a raw statistic capped at an arbitrary ceiling. Each states its basis; none
is on a common scale.

### 1.6 Anomaly detection is per-window and memoryless

A sustained shift produces a run of anomalies rather than one finding, and a
slow drift may produce none. There is no run-length or persistence logic.

### 1.7 Motif recurrence has no null model

`motif_coverage` is taken directly as confidence. Short symbol strings make
repeated 3-grams likely by chance and no length correction is applied, so short
windows are over-credited.

### 1.8 Harmonic ambiguity in periodicity

A peak at period *P* cannot be separated from *P*/2 or *P*/3 when harmonics
carry comparable power. Asserted in the tests rather than merely noted.

### 1.9 The synchrony independence baseline is wrong for periodic streams

`1 − exp(−2·tolerance·rate)` assumes memoryless arrivals. Applied to two
periodic streams — the case the coincidence hazard is about — it is the wrong
null, which inflates the coincidence ratio. The O2 promotion catches the
specific case of near-equal periods; it does not repair the null.

---

## 2. Epistemic and structural limitations

### 2.1 Regime labels are stable within a run, not across runs

`REGIME_1` in one analysis has no relationship to `REGIME_1` in another. There
is no cross-run regime registry, so a fingerprint's `transition_history` cannot
be compared with another target's by label.

### 2.2 Over-segmentation is not penalised anywhere

Neither the state engine nor the blind evaluation penalises splitting one true
regime into several. The primary benchmark reports 4 inferred regimes for 3
hidden ones and still scores 1.000 duration-weighted accuracy.

### 2.3 Evidence independence is measured on observations only

Two statistics over the same window are correctly discounted. Two *windows* of
a strongly autocorrelated series are treated as independent evidence when they
are not. The dedup is a floor on double-counting, not a solution to it.

### 2.4 Hypothesis generation is a closed rule set

Three families, five rule-generated hypothesis types. The true explanation may
be outside the set, and the system has no way to notice that it is. The
`closed_explanation_set` assumption is declared on every hypothesis, which
records the problem without addressing it.

### 2.5 Lock-in is only handled within a run

Adjudication is order-invariant and competitors are generated before evidence
is weighed. Nothing addresses an analyst carrying a conclusion from one
analysis into the next, which is where lock-in usually lives.

### 2.6 Global discretisation leaks across windows

Value bins and interval breakpoints are fitted over the whole analysed span
(D-13). A window's feature values therefore depend weakly on data outside it,
and extending the analysed span changes historical feature values and
historical artifact ids.

### 2.7 No O5 or O6 is reachable

`Attribution` and `Conclusion` exist in the schema and no code path produces
either. This is deliberate (D-06) but it means the epistemic rules governing
those two rungs have never been exercised on real artifacts — only in tests
that assert the promotions are refused.

---

## 3. Engineering limitations

### 3.1 Provenance edge count grows with window size

Each feature cites every observation in its window. A 623-observation benchmark
produces ~2,400 artifacts and ~40,000 edges. At 10⁶ observations this design
does not hold, and the fix — citing an observation *range* rather than each id
— would weaken the traceability guarantee that motivated it.

### 3.2 Everything is in-process and single-threaded

The primary benchmark takes ~11 s, dominated by permutation tests. The full
test suite takes ~2 minutes. Acceptable for a reference implementation and not
a basis for anything larger.

### 3.3 No streaming or incremental analysis

The pipeline is batch. Adding observations means re-running, which — because of
2.6 — changes historical artifact ids.

### 3.4 SQLite append-only enforcement is defeatable by a determined caller

The triggers block `UPDATE` and `DELETE` on the artifact table. They do not
stop someone from opening the file with another tool and dropping the triggers.
This is integrity against accident, not against an adversary with write access.

### 3.5 Near-duplicate records are not detected

Exact duplicates collapse by content identity. A record differing by one
microsecond of timestamp is a separate observation and will be double-counted
as evidence.

---

## 4. Final self-audit (PBI-ARCH-001 §31)

| # | question | answer |
| --- | --- | --- |
| 1 | Can raw observations be independently reconstructed? | **Yes.** `Observation.raw` retains the source record verbatim; the store is append-only. |
| 2 | Can every feature be traced to its observations? | **Yes.** Every feature cites each observation in its window. Tested. |
| 3 | Can every pattern be traced to its features? | **Yes.** Tested via the provenance graph. |
| 4 | Can every state estimate be traced to evidence? | **Yes.** States cite regimes; regimes cite change points and patterns; roots reach O0. |
| 5 | Can every hypothesis be traced to evidence? | **Yes.** Anchored at O3 by the epistemic rules; root observations recoverable. |
| 6 | Can contradictory evidence be represented? | **Yes.** `Evidence.polarity = CONTRADICTS`, aggregated separately and never netted before comparison. |
| 7 | Can competing hypotheses coexist? | **Yes.** `HypothesisSet` holds a family; all members persist regardless of outcome. |
| 8 | Can the system return UNKNOWN? | **Yes.** All six codes are constructible; the primary benchmark returns 2 unknowns, sparse sampling returns 4, and the state engine declines when the margin is not met. |
| 9 | Can a hypothesis be falsified? | **Yes.** Seven machine-evaluable predicates; a holding condition rejects or weakens and emits contradictory evidence. |
| 10 | Can a supported hypothesis be weakened or rejected? | **Yes.** Status is a fold over immutable revisions; tested through `SUPPORTED → WEAKENED → REOPENED`. |
| 11 | Can evidence dependencies prevent double-counting? | **Partly.** Shared observation sets are discounted or dropped (5.35 → 0.60 in the benchmark). Autocorrelation within a series is not handled — see 2.3. |
| 12 | Can fingerprint similarity be distinguished from causal similarity? | **Structurally, yes.** `causal_claim` and `identity_claim` are `Literal["NONE"]`; there is no field in which a causal reading could be stored. The system cannot *detect* the difference — see 13/14. |
| 13 | Can the baseline be contaminated? | **Yes, and it is.** Four mechanisms documented; one detectable, one partly, two not. Measured: 1 of 4 baselines self-flagged under deliberate poisoning. |
| 14 | Can adversarial behavior fool the system? | **Yes.** Regime D fools the fingerprint (similarity 0.782, temporal signature 0.996) and this is the correct outcome for passive observation. Slow adversarial conditioning of a rolling baseline is undetectable by construction. |
| 15 | Can the entire assessment be reproduced? | **Yes** for a fixed input set: ids are content digests and identical inputs reproduce identical ids, tested. **No** across input sets, because of global discretisation (2.6). |

Three answers are qualified rather than "yes": 11, 12 and 15. None is concealed
in the output — each has a corresponding field, caveat or `Unknown` that a
reader of the assessment will encounter.
