# Architecture Deviations — PBI-REF-001 Candidate

Every place where this implementation had to interpret, extend or depart from
the supplied architecture. Each entry states the issue, why it matters, the
modification made, and its consequences.

**Nothing here is a canonical revision.** These are the decisions one
independent implementation had to make in order to execute at all.

---

## D-01 — The authoritative inputs were not supplied (BLOCKING, worked around)

**Issue.** The brief names PBI-ARCH-001 and PBI-SCHEMA-001 as the input
authority. Neither document was present in the repository or attached to the
task. The repository at hand contains an unrelated TypeScript application.

**Why it matters.** This is the deviation that conditions all the others. Every
statement below of the form "the architecture says X" is a statement about a
specification *reconstructed from the brief itself* — its section numbering,
its enumerated object list (§6), its epistemic ladder (§9), its unknown
vocabulary (§10), its falsification lifecycle (§11) and its assessment
structure (§19). Where the brief was silent, the reconstruction had to invent,
and an invented clause cannot contradict a document nobody has read.

**Modification.** `docs/PBI-ARCH-001.md` and `docs/PBI-SCHEMA-001.md` in this
repository are *reconstructions*, clearly marked as such at the top of each
file. They are the specification this implementation was actually built
against.

**Consequences.**
- Comparative evaluation against other Chamber candidates is only meaningful
  to the extent that they reconstructed the same specification. Divergences
  between candidates may be divergences in reconstruction rather than in
  engineering.
- Any clause of the real PBI-ARCH-001 not derivable from the brief is
  unimplemented here and this implementation does not know it is missing.
- **Recommended action for the Chamber:** supply the two documents and re-run
  the comparison. Until then, treat cross-candidate agreement as weaker
  evidence than it appears.

---

## D-02 — The epistemic ladder has no rung for derived measurement

**Issue.** §9 gives seven rungs: O0 observation, O1 pattern, O2 relationship,
O3 state, O4 hypothesis, O5 attribution, O6 conclusion. A `Feature` and a
`Baseline` fit none of them. A feature did not come off a sensor, so it is not
O0. It asserts no structure, so calling it O1 makes every mean and every
quantile into a pattern claim.

**Why it matters.** §2 requires that "observed" and "derived" remain distinct.
Placing features at O0 destroys exactly that distinction; placing them at O1
inflates the pattern layer with arithmetic and makes the O0D→O1 promotion —
the point at which a number becomes a claim — invisible.

**Modification.** A rung `O0D` (*derived measurement*) is inserted between O0
and O1. `Feature` and `Baseline` live there. See `pbi/models/epistemics.py`.

**Consequences.**
- The ladder has eight rungs in this implementation, not seven. Level codes
  are not directly comparable with a candidate that kept seven.
- The promotion `O0D → O1` becomes an explicit, testable step: it is where
  detection methods must supply a confidence, a basis and a limitations list.
- Recommended as a change to PBI-ARCH-001 §9 (see `docs/PBI-REF-001.md`).

---

## D-03 — Covariation and relationship are separated across O1 and O2

**Issue.** §9 places "correlation / relationship" together at O2. But a
correlation coefficient computed over two feature series is a *measurement*,
whereas "these two channels are related" is a *claim*. Under the promotion
rule (D-05), an O2 artifact built directly from O0D features would skip a rung.

**Why it matters.** The rung-skip was not an inconvenience to route around; it
pointed at a real conflation. §22 requires the implementation to expose
confounding, and confounding is precisely the gap between the number and the
claim.

**Modification.** Two objects:
- `Pattern(pattern_type=COVARIATION)` at **O1** — the measured association,
  its best lag, and its permutation p-value.
- `Relationship` at **O2** — promoted from that pattern, and only at this step
  are the confounding check, the split-half stability check and the
  identifiability verdict computed.

The same split applies to synchrony: `Pattern(SYNCHRONY)` at O1 measures
coincidence against a Poisson independence expectation; `Relationship` at O2 is
where near-equal periods are tested as an alternative explanation.

**Consequences.**
- The `PatternType` enum gains `COVARIATION` and `SYNCHRONY`, which a literal
  reading of §13 would have placed among features.
- Relational *features* in the §13 sense exist at O0D only for synchrony
  (`synchrony_with_<channel>`); correlation and lagged correlation are realised
  at O1/O2 because a correlation is not a property of one window of one channel.

---

## D-04 — Behavioral regime is O2; behavioral state is O3

**Issue.** §6 lists `BehavioralRegime` and `BehavioralState` together among the
state objects, and §15 describes both under state inference.

**Why it matters.** They make different claims. "These four time segments
resemble one another in feature space" is a similarity claim about observed
measurements. "This span was in regime R" attributes a latent condition to a
period of time. Only the second is a state inference.

**Modification.** `BehavioralRegime` sits at **O2** (a relationship among
segments, promoted from O1 change points and patterns). `BehavioralState` sits
at **O3** and is promoted from regimes.

**Consequences.**
- Regime labels are ordinal (`REGIME_1`) and never drawn from the world.
- The state engine's decision to decline (`UNKNOWN`) is structurally located at
  the O2→O3 promotion, which is the right place for it: the similarity classes
  are not in doubt, the attribution of one to a span is.

---

## D-05 — Promotion moves exactly one rung; aggregation is lateral

**Issue.** §9 says the implementation "must not silently promote one level to
another" but does not say what a legal promotion looks like.

**Modification.** Two derivation modes, enforced in `Artifact.__init__`:

| mode | rule |
| --- | --- |
| `ROOT` | no inputs; legal only at O0 |
| `PROMOTE` | the artifact sits exactly one rung above its highest input |
| `LATERAL` | the artifact sits at the same rung as its highest input |

Anything else raises `EpistemicViolation` at construction time.

**Consequences.**
- A `Hypothesis` (O4) cannot be built from `Observation`s (O0). It must cite at
  least one O3 artifact. Operationally: *you may not explain behavior you have
  not first committed to a reading of.*
- Lower-level inputs remain permitted alongside — a hypothesis may cite
  observations, features and patterns, as long as something at O3 anchors it.
- Some designs became impossible and had to be rebuilt. D-03 and D-04 are both
  consequences of this rule rather than independent decisions.

---

## D-06 — The assessment is a lateral aggregate, not a conclusion

**Issue.** §19 gives the assessment a `CONFIDENCE` and a shape that reads like
an output verdict, while §9 places conclusions at O6 — two rungs above the
hypotheses the MVP can produce.

**Why it matters.** Emitting an assessment at O6 from O4 inputs would be the
exact silent promotion §9 forbids, performed by the object whose job is to
report that no such promotion occurred.

**Modification.** `PBIAssessment` is `LATERAL`: its epistemic level is the
level of the highest artifact it contains (normally O4), and it carries
`is_conclusion: Literal[False]`. `Attribution` (O5) and `Conclusion` (O6) exist
in the schema; **no code path in this implementation produces either.**
Reaching O6 requires an O5 input, and nothing generates one.

**Consequences.**
- The system reports; it does not conclude. Adopting a position is an act
  reserved to a human analyst, and the schema records that act as a separate
  artifact if it ever happens.
- The assessment's own `Uncertainty.confidence` is `0.0` with a basis
  explaining that an aggregate has no confidence of its own. Confidence is
  reported per level in `ConfidenceSection.by_level` and never pooled.

---

## D-07 — Confidence must state its basis; detections must state a limitation

**Issue.** §14 says "do not return unexplained scores" but the schema in §6
implies a bare confidence field.

**Modification.** `Uncertainty.basis` is a non-empty required string.
`DetectionRecord.limitations` is a non-empty required list. A detector whose
author cannot name one way it fails cannot be constructed.

**Consequences.** Every confidence in every output traces to a sentence
explaining how the number was produced — including the ones that say
"taken directly as confidence, capped at 0.85; no chance-level correction
is applied". Those admissions are visible in the assessment.

---

## D-08 — `calibrated` defaults to False everywhere

**Issue.** Not addressed by the brief.

**Modification.** `Uncertainty.calibrated` defaults to `False`, and nothing in
the pipeline sets it to `True`.

**Consequences.** No number this system emits is a calibrated probability. The
blind evaluation measures the actual calibration error of change-point
confidence and reports it (`docs/benchmark.md`); nothing else has been
measured, so nothing else may claim it.

---

## D-09 — Evidence points at hypotheses, not the reverse

**Issue.** §11 requires a hypothesis to carry supporting and contradictory
evidence, and §11 also requires the status transitions
`SUPPORTED → WEAKENED → REJECTED → REOPENED`. Those two requirements conflict
if evidence is a field on a frozen hypothesis.

**Modification.** `Evidence` is a separate lateral artifact holding
`hypothesis_id`, `polarity` and `weight`. Contradictory evidence discovered
later needs no mutation. Hypothesis status is a *fold* over immutable
`HypothesisRevision` records rather than a field.

**Consequences.**
- A "confidence increases forever" model is not representable: the fold can
  move in either direction and the whole history stays readable.
- Reading a hypothesis's current state requires a query, not a field access.

---

## D-10 — Evidence is scored by novel observational basis

**Issue.** §22 requires the implementation to expose evidence duplication. §11
implies summing supporting evidence.

**Modification.** Each `Evidence` carries `root_observation_ids`, the O0 set its
source artifact ultimately rests on. `pbi.evidence.aggregate` credits each item
`weight × (fraction of its roots not already counted)` and drops items whose
basis is ≥80% already counted, reporting them as redundant.

**Consequences.**
- Naive support of 5.35 for one hypothesis in the primary benchmark becomes an
  independent support of 0.60 (see `experiments/results/adversarial.json`).
  The difference is the length of the pipeline, not the strength of the case.
- The residual weakness is real and documented: novelty is measured on the
  observation set, so two statistics over the same window are correctly
  discounted while two windows of an autocorrelated series are not.

---

## D-11 — Targets and sensors are declarations, not artifacts

**Issue.** §6 lists `Target` and `Sensor` among the core data objects, implying
they belong with the rest.

**Modification.** They are `Entity` value objects in a separate append-only
`entities` table. They carry no provenance chain and no confidence because
nothing was inferred to create them. Their full descriptors are copied into
every observation's `provenance.parameters`, so an observation remains
self-contained for reconstruction.

**Consequences.** The artifact store's epistemic invariants do not apply to
them, which is correct — a declaration is not a finding — but it does mean the
schema index has a third category (`DECLARATION`) beyond the ladder.

---

## D-12 — Empty windows emit nothing rather than zeros

**Issue.** Not addressed by the brief. Discovered while running the
sparse-sampling scenario, where it surfaced as an `EpistemicViolation`: a
zero-valued feature over an empty window had no observations to cite as inputs.

**Modification.** A window with no observations produces no features at all.

**Consequences.**
- Feature series have holes wherever coverage does, and every consumer handles
  missing points.
- This is the correct reading of the declared `absence_is_not_evidence`
  assumption: an empty window means no observations were recorded, not that
  the target was idle. A zero would have smuggled the opposite claim into O0D,
  where the epistemic rules cannot catch it, because arithmetic is allowed to
  say anything.

---

## D-13 — Discretisation parameters are fitted over the whole analysed span

**Issue.** Entropy and motif features need bin edges. Per-window binning makes
windows incomparable; global binning introduces look-ahead.

**Modification.** Value ranges and inter-event-interval breakpoints are fitted
once over the whole analysed span and recorded in every feature's provenance
as a declared assumption (`global_discretization`).

**Consequences.**
- Extending the analysed span changes historical feature values and therefore
  historical artifact ids. Reproducibility holds for a fixed input set, not
  across input sets.
- A window's feature values depend weakly on data outside the window. This is
  a mild contamination of the O0D layer and is listed in
  `docs/limitations.md`.

---

## D-14 — A regime with one member gives its span zero confidence

**Issue.** Not addressed by the brief. Found by a test.

When a time segment is the only member of the regime it is matched to, its
distance to that centroid is zero by construction, the discrimination margin is
1.0, and the state estimator reports maximum confidence for what is a
tautology.

**Modification.** Such an assignment is labelled but reported at confidence
`0.0`, with a basis saying the match is definitional and a caveat noting that a
one-member regime cannot be distinguished from a single outlying segment. The
same applies when only one regime exists over the whole record: the margin is
reported as `0.0`, not `1.0`, and identifiability is `NON_IDENTIFIABLE`.

**Consequences.** Mean O3 confidence in the primary benchmark drops
substantially, which is the correct reading. Three of six spans in the worked
example carry zero confidence for exactly this reason.

---

## D-15 — `PERIODICITY_PERSISTS_ACROSS` is horizon-bounded

**Issue.** Found by inspecting a wrong result. A falsification predicate asking
"does the old period persist after the change?" was searching the entire
remaining record, so a later regime that happened to resemble the first
rejected a correct hypothesis.

**Modification.** The predicate takes an `end` horizon, defaulted to the
hypothesis generator's locality window.

**Consequences.** Falsification predicates are scoped claims about a
neighbourhood, and any future predicate must declare its scope explicitly.
