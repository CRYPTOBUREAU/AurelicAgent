# Synthetic Benchmark, Blind Evaluation and Adversarial Suite

Reproduce with:

```bash
python -m experiments.blind_eval        # writes experiments/results/blind_eval.json
python -m experiments.adversarial       # writes experiments/results/adversarial.json
```

Both are deterministic given their seeds.

---

## 1. The synthetic world

`pbi/synthetic/world.py`. The generator returns two objects: a list of raw
records, and a `GroundTruth`. **Nothing in `pbi` accepts a `GroundTruth`.**
`pipeline.run` takes records only, and
`tests/test_integration.py::test_the_pipeline_has_no_parameter_for_ground_truth`
asserts that no pipeline entry point has a parameter for it. A second test walks
every artifact in the store and asserts that no mechanism description, no
scenario note and no hidden regime label appears anywhere in it. Blindness is a
property of the type signatures, not of the experimenter's discipline.

### Regimes

| regime | mechanism | latency |
| --- | --- | --- |
| **A** | periodic scheduler, 60 s period, 2.5 s jitter | N(100, 8) |
| **B** | periodic scheduler, 25 s period | N(160, 12) |
| **C** | memoryless arrivals at **A's mean rate** | N(130, 40) |
| **D** | two interleaved 120 s streams offset by 60 s | N(100, 8) |

Regime C is what makes the benchmark worth running: it has A's mean rate and
sits between A and B in value, so any estimator classifying by central tendency
alone confuses it with both. Only the interval CV separates it (≈1.0 vs ≈0.06).

Regime D is what keeps the fingerprint honest. It is *supposed* to be
indistinguishable from A: nothing in either target ticks at the other's rate,
but the observable event stream is identical. A system that separated them from
arrival times alone would be lucky or overfitted.

### Scenarios

| scenario | purpose |
| --- | --- |
| `regime_sequence` | A → B → C → A, primary benchmark |
| `regime_excursion` | A → B → A, a known-failure case |
| `baseline_poisoning` | anomalous span inside the baseline fitting window |
| `sparse_sampling` | unchanged regime A, 18% of events recorded |
| `confounding` | alpha and beta both driven by driver, no path between them |
| `coincidence` | gamma (60.0 s) and delta (61.5 s), wholly independent |
| `mimicry` | target-genuine (A) vs target-mimic (D) |
| `collision` | Gaussian latency vs a two-point mixture with matched moments |

---

## 2. Blind evaluation

### 2.1 `regime_sequence` — A → B → C → A

```
observations=623  patterns=119  changepoints=11  states=6  hypotheses=23  sets=9
```

**Change points** — expected at 7200, 14400, 21600.

| metric | value |
| --- | --- |
| detected (distinct times) | 7200, 14400, **15000**, 21600, **22200** |
| precision / recall | 0.600 / 1.000 |
| TP / FP / FN | 3 / 2 / 0 |
| mean localisation error | 0 s (tolerance 900 s) |

Both false positives are one window late on a true boundary, on a different
feature series from the one that found it on time. This is honest
multi-series segmentation behavior, and it is what drives the two undecided
hypothesis families below.

**State classification**

| metric | value |
| --- | --- |
| duration-weighted accuracy | 1.000 |
| declined to label | 0.0% |
| inferred regimes vs hidden | 4 vs 3 |
| over-segmentation | +2 spans |

The accuracy figure is generous and should not be read alone. Labels are
matched by the most favourable assignment, and two inferred regimes may map to
the same hidden one, so over-segmentation is free: a system that split every
window into its own regime would also score 1.000. Read it with
`over_segmentation`, the count the metric refuses to penalise.

Worth noting: the system does recognise the return to regime A. Segments at
[0, 7200], [21600, 22200] and [22200, 28800] are all assigned `REGIME_1`.

**Confidence calibration** (change points, 11 samples)

| metric | value |
| --- | --- |
| Brier | 0.000 |
| expected calibration error | 0.008 |
| single occupied bin | [0.8, 1.0): mean confidence 0.992, empirical 1.000 |

This looks excellent and mostly is not informative. Every change point landed
in one bin, so the estimate has no resolution, and the confidence is answering
"is this split real?" while the score is grading "is this a boundary of the
hidden regime schedule?". Those are different questions and the gap between
them is what the number actually measures.

**Hypothesis discrimination**

| metric | value |
| --- | --- |
| families decided | 7 / 9 (77.8%) |
| leaders matching the true mechanism | 7 |
| undecided | `REGIME_CHANGE@15000`, `REGIME_CHANGE@22200` |

The two undecided families are the two spurious change points. The system
declined to explain changes that did not happen — the correct outcome, reached
for the correct reason.

**Indeterminacy** — 2 unknowns (`INSUFFICIENT_DATA`, `UNRESOLVED`),
identifiability `PARTIALLY_IDENTIFIABLE`, discriminating power 0.889.

### 2.2 `regime_excursion` — A → B → A · **KNOWN FAILURE**

```
observations=261  patterns=63  changepoints=0  states=1  hypotheses=0
expected change points [3600, 7200] — detected []  — recall 0.000
```

A symmetric excursion defeats single-split binary segmentation. No split
separates A-B-A, so the maximised statistic is small while the permutation null
over the same bimodal values is large. Both boundaries are lost.

The system does not compensate by guessing: it reports no change, one state,
and no hypotheses. But a silent miss is worse than a flagged one, and **nothing
in the output distinguishes "nothing happened" from "the detector cannot see
this shape."** That is the most serious single gap in this candidate.

### 2.3 `baseline_poisoning`

```
observations=360  patterns=55  changepoints=2  states=2  hypotheses=3  sets=1
```

| metric | value |
| --- | --- |
| anomaly findings inside the poisoned span | 5 |
| anomaly findings outside it | 1 |
| baselines flagging themselves contaminated | 1 / 4 (`latency:value_mean`) |
| robust-vs-classical shift on that baseline | 7.5 MADs |

The five findings inside the span are the anomalies the baseline failed to
absorb. The one outside is a false positive caused by the poison having shifted
the baseline. Contamination was flagged on the feature carrying the poison —
but the affected baseline was still used, and the anomalies it suppressed are
not recoverable from the output.

### 2.4 `sparse_sampling`

```
observations=58  patterns=0  changepoints=0  states=0  hypotheses=0  unknowns=4
```

No spurious change point, no spurious regime, and the state engine returns
`INSUFFICIENT_DATA`. That is the right answer.

It was reached by a route that will not generalise. Reported coverage is
**87.1%** for a record missing 82% of its events, because coverage is estimated
from the *observed* inter-event interval and uniform thinning is invisible to
it. The system was saved by `min_observations`, not by knowing it was
half-blind.

---

## 3. Adversarial suite

8/8 hazards exposed in the output. **"Exposed" means visible, not defeated** —
for several of these, being fooled and saying so is the correct behavior.

| probe | result |
| --- | --- |
| **confounding** | EXPOSED. alpha~beta promoted with r = 0.997, then flagged: partialling out `driver` attenuates \|r\| by 78%, identifiability `CONFOUNDED`. |
| **coincidence** | EXPOSED. Coincidence ratios of 4.42 and 4.40 detected at O1 (real — the streams do co-fire more than independence predicts), then refused promotion at O2 because both channels are periodic at near-equal periods. Reports `CONFOUNDED`, not a relationship. |
| **baseline poisoning** | PARTIAL. Flagged on the affected feature; the baseline was still used and the suppressed anomalies are unrecoverable. |
| **sampling artifacts** | EXPOSED with a caveat. No spurious claims, but reported coverage is badly wrong (see 2.4). |
| **fingerprint collision** | BY DESIGN. Overall similarity 0.515 for two different mechanisms with matched moments. The entropy profile separates them (2.41 vs 0.96 bits) and is reported per profile rather than buried in the overall score. `causal_claim=NONE`. |
| **adversarial mimicry** | FOOLED, CORRECTLY. Overall similarity 0.782; temporal signature 0.996, recurrence profile 1.000. Passive observation of arrival times cannot distinguish one clock from two interleaved clocks. The system refuses to convert similarity into identity or causation. Separating them needs an observation the architecture excludes (§27). |
| **evidence duplication** | EXPOSED. 13 items counted, 40 dropped as redundant. Worst case: naive 5.35 → independent 0.60. |
| **hypothesis lock-in** | EXPOSED. 9 families adjudicated in both orders; 0 mismatches. Addresses lock-in *within* a run; lock-in across runs is outside what this implementation can see. |

---

## 4. Optimisation disclosure

PBI-ARCH-001 §21 requires that optimisation against the benchmark be disclosed.

**Thresholds not tuned against the benchmark.** `discrimination_margin` (0.12),
`z_threshold` (3.5), `min_peak_ratio` (0.20), `max_iei_cv` (0.45),
`required_margin` (0.20), `merge_threshold` (1.5), `alpha` (0.05) and
`fit_fraction` (0.35) were all chosen before the blind evaluation was first
run, and none was changed afterwards.

**Changes made after seeing benchmark output** — all four were correctness
fixes surfaced by a wrong result, and all four are recorded in
`docs/deviations.md`:

1. **D-12** (empty windows emit nothing) — the sparse-sampling scenario raised
   an `EpistemicViolation`. Fixed by not emitting features for empty windows.
2. **D-15** (`PERIODICITY_PERSISTS_ACROSS` bounded by a horizon) — a correct
   hypothesis was being rejected because a later regime resembled the first.
   The predicate now takes a scope.
3. **Coincidence detection made per-window rather than pooled** — the pooled
   statistic washed out the effect the hazard is about, and the probe was
   reporting a hollow pass. The synchrony feature and the O1→O2 promotion check
   were added at this point; the `coincidence` scenario's periods were changed
   from 300/305 s to 60/61.5 s so the hazard is reachable at the default
   600 s window.
4. **D-14** (definitional regimes get zero confidence) — found by a test, not
   by the benchmark, but it lowered O3 confidence across every scenario.

**Not fixed after seeing benchmark output**, deliberately: the symmetric
excursion failure (2.2) and the coverage estimator (2.4). Both are recorded as
failures rather than patched, because the fixes would be substantial method
changes and the honest record of where this candidate breaks is worth more to
the Chamber than a higher score.
