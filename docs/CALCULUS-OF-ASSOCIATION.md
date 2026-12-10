# The Calculus of Association (Royse, 3rd ed.) - distilled

Source: `The_Calculus_of_Association_3rd_Edition_Royse_2026-10-30.pdf`, 40 pages,
Chris Royse, 30 October 2026. Text extracted with `pypdf` 7.3.1 (this model
cannot open PDFs directly):

```
python -c "from pypdf import PdfReader; r=PdfReader(P); open('out.txt','w').write(''.join(p.extract_text() for p in r.pages))"
```

Every number below is the paper's own terminology: **measured** means the author
read it back from persisted bytes under full-state verification and it is
author-checked, not independently replicated; **projected** means a forward
estimate. Sections 1-7 of this file summarise the paper. Section 8 is my
extrapolation to our engines and is labelled as such.

---

## 1. The claim

> Intelligence is the measurement and composition of associations, and meaning
> is derived from associations among grounded instruments.

The argument starts from a fact about dictionaries: you cannot define a word
with words (Harnad's symbol-grounding problem), yet a dictionary works. Modelled
as a directed graph, ~99% of it is definable by association from a **grounding
kernel of ~1%** (a minimum feedback vertex set) that must be anchored outside
language (Vincent-Lamarre et al. 2016).

So: a single representation means nothing in isolation; meaning is the
*structured relation* between representations, anchored at a small set of
grounded points. A system that can

| verb | operation |
|---|---|
| **measure** | project an object through many frozen instruments |
| **count** | the N + C(N,2) cross-terms within an atom, and the association graph between atoms |
| **differentiate** | keep only instruments that carry new grounded information (in bits) |
| **compose** | name regions, derive the kernel, gate against it |

is running what the paper calls the engine of intelligence.

### Three failures, one cause

1. **The data wall** - pre-training counts Shannon-compressed tokens, not
   associations; synthetic data re-enters the collapse recursion.
2. **Fabrication** - a generator has no built-in way to say "I do not know";
   RAG bolts retrieval onto a plausibility machine with no notion of proof.
3. **The dark half of the data estate** - tables hold most institutional
   knowledge, and a text embedder over a serialised row reads the *description*,
   never the quantity.

Each is a storage/learning layer with no concept of measurement, grounding or
refusal. The calculus replaces proximity with the four verbs, admits
instruments only in bits about real outcomes, and treats "the corpus does not
contain enough to answer this" as a correct answer.

---

## 2. Five principles

**P1 - a frozen embedder is a measuring instrument.** Training an embedder and
freezing it does not store the corpus; it stores the geometry of how everything
in the corpus related to everything else (skip-gram ≈ PMI factorisation; Huh et
al. 2024 for the cross-architecture version). Frozen, the function is
deterministic (same bytes → same vector), auditable (content address over
weights, corpus hash, shape) and **total on its medium** (it returns a
coordinate for every input of that kind). That is what a thermometer is. The
corpus you train on is the perspective you get, so instruments are
*manufacturable*, and there is no principled upper limit on how many a machine
can have.

**P2 - one coordinate is not a meaning.** The axes of an embedding have no
external referent; only relations inside the space carry content, and that
content is "these inputs shared contexts in D". A single reading is an *index*.
A vector database is a one-lens system: it can answer "which stored items are
nearest" but not "nearest in what respect, carrying how much evidence, about
what outcome." Measured consequence: predicting the training mean alone scored
cosine 0.83 against the true next slot, so raw cosines are not evidence and
every slot had to be centred first.

**P3 - meaning is the cross-space binding.** For an atom x read by a panel
Φ = {φ₁ … φ_N}, the constellation is the typed record {(m, φ_m(x))} - never
pooled or concatenated. Its cross-terms are the pairwise bindings ρ_jk(x). The
meaning is

```
M(x) = { φ_m(x) ↦ { φ_k(x) }_{k≠m} }
```

i.e. the meaning of the legal reading is the four other readings. Each
instrument's axes refer only to its own corpus, but the atom is one thing, so
the *relation* between its coordinate in D₁ and in D₂ is a fact about the atom
that neither corpus contains. That is why sarcasm, nervous laughter and genuine
happiness can share an affect coordinate yet differ in the affect-prosody and
affect-visual cross-terms.

**P4 - the anchor and the ceiling.** Association alone is circular; a small
grounded anchor set supplies the bottom. Within that, one inequality rules
everything: for any grounded outcome Y and any deterministic function g of the
panel,

```
I(g(Φ(X)); Y) ≤ I(Φ(X); Y) ≤ I(X; Y)        (data-processing inequality)
```

No cross-term, no abundance and no downstream model can know more about an
outcome than the panel carries, and the panel cannot carry more than the corpus.
The system therefore measures I(Φ;Y) *before* training anything and compares it
to H(Y). When the gate fails it returns **Insufficient with a per-instrument
bit deficit**: a to-do list, not an apology.

**P5 - why unstructured is easy and structured is hard.** Every text instrument
reads every text atom, so the constellation is always fully populated. An
explicit value (a duration of 42, a status) shares no medium with any trained
instrument: a serialised row is read as a surface description and the quantity
is never measured. The remedy that worked was to *commission* an instrument on
the structured domain's own associations - small contrastive encoders (two-layer
set transformers, 64-D, trained on a declared relation) - and to keep
deterministic encoders of explicit fields (z-score, log, rank, cyclic, one-hot,
hashing) as **exact rulers beside the slots**, never as senses.

---

## 3. Formal core

### 3.1 Vocabulary

- **atom** - smallest independently measured unit (sentence, clause, function,
  frame window, one row), keeping its exact source bytes and position.
- **instrument (lens)** - frozen, hash-pinned function to a typed output:
  `Dense` (vector), `Sparse` (learned-lexical activations), `Multi` (token-level
  late-interaction matrix, kept token-level), `Absent` (a typed absence, never
  read as zero).
- **slot** - one instrument's reading of one atom.
- **constellation** - an atom's set of typed slots + exact scalars + verbatim
  metadata + grounded anchors + provenance. **Nothing is averaged into anything
  else.** Pooling a Multi slot, concatenating the panel or storing a fused score
  is defined as a foundational failure that must fail closed.

### 3.2 The differentiation contract (D1-D4)

Information is not additive across instruments:

```
I(Y; φ₁…φ_N) = Σ_i I(Y; φ_i | φ₁…φ_{i-1})
```

A second instrument is a second perspective exactly when its conditional term
is positive. The contract:

| rule | requirement |
|---|---|
| **D1 distinctness** | pairwise redundancy ≤ 0.6 (normalised MI, or Spearman ρ on fixed pairs, after an analytic monotone-twin check: raw/log/z-score/rank of one stream are one lens, not four) |
| **D2 marginal information** | I(Y; φ_i \| panel so far) ≥ **0.05 bits** about a grounded anchor, on the lower confidence bound; ≥ 50 balanced anchors, else the verdict is `UNDERPOWERED` (a third state) |
| **D3 frozen** | ∂φ/∂θ = 0 in every phase; a different runtime is a different instrument |
| **D4 five senses, a floor** | a meaning is asserted only with ≥ 5 admitted instruments for that atom; duplicated lenses do not count; a family that cannot supply five is a named sensory gap, never served |

Five is the minimum, not the maximum - Leapable Law runs 15 lanes, Context
Graph 13, the football programme admitted 57 (behaving like ~21 independent).

### 3.3 Derived Data Abundance (DDA) and the compression axis

For n atoms through N frozen, approximately independent instruments:

```
|D'| = n · ( N + C(N,2) + 1 )
```

(28 at N=7, 91 at N=13, 120 at N=15, 231 at N=21; the +1 is a graph-
foundationality scalar where one exists.) This is a **structural upper bound
under approximate independence** - it counts signals, not information, and the
data-processing inequality still caps what any of them carries. Its value is
sample-complexity reduction: pre-structured coordinates let a learner reach a
target from fewer labels. Honest reporting includes the *effective rank*
(participation ratio over the cross-instrument covariance) and the measured
cumulative gain, not the nominal count.

The paper positions this as a third compression axis beside bits and weights:

| axis | input → output |
|---|---|
| bit | raw bits → compressed bits (gzip, FLAC) |
| weight | parameters → accuracy (GPTQ, distillation) |
| activation | peak runtime memory → quality (**KV-cache quantisation**) |
| **meaning (yield)** | one raw input → N + C(N,2) labelled signals (DDA) |
| **meaning (kernel)** | a corpus of constellations → minimal generating subset at recall ≥ 0.95 |

### 3.4 The sufficiency gate

```
I(Φ; Y) ≥ H(Y)          (no slack term)
```

Evaluated before training, because nothing trained afterwards can exceed it.
On failure: `Insufficient` with the shortfall split across slots inversely to
each slot's marginal bits.

### 3.5 Weave and kernel - the paper's memory model

A corpus of constellations has a directed association graph: an edge y → x when
x is definable from y above a confidence threshold, realised per lens as nearest
neighbours and aggregated across lenses (an edge needs ≥ 2 admitted lenses; the
MNLM keeps one graph per sense with typed evidence paths).

The **kernel** is the graph's minimal generating set: an approximate minimum
feedback vertex set seeded from

```
s(v) = 0.40·deg(v) + 0.40·btw(v) + 0.20·grounded(v)
```

and augmented until it reproduces the full graph's nearest-neighbour structure.
It is accepted only when **kernel-only retrieval recovers held-out queries at
recall ≥ 0.95** against the full index. Measured kernels: 10.3% (court), 11.0%
(clinical), 12% (football), 13.83% (financial), all recall-gated; the financial
kernel *shrank* from 14.67% to 13.83% when the graph went from 7 to 10
differentiated lenses, while a 2-lens graph grew 257 → 311.

The kernel is three things at once, which is why "memory is the kernel" is a
design rule:

- a **compression** - the minimal generating core (10-14% of records so far,
  projecting toward the dictionary's 1% as the panel differentiates);
- an **index** - route queries kernel-first, then walk edges outward with hop
  attenuation (0.9 per hop);
- an **answer path** - an answer is a hop chain through named physical
  constellations, each hop carrying provenance, each endpoint reopenable to its
  stored bytes.

Above the atom the same construction repeats: recurring ordered groups of
constellations are **motifs**, groups of motifs are **skills**, each level with
its own graph and kernel (399,777 chunks → 491 labels → 128 skills).

### 3.6 Instruments for structured data (the recipe that worked, 12 domains)

1. Define the record and the token (team-week and play; window and observation).
2. Bind actors and clocks to every token: typed categorical identities
   (domain-separated hashes, never magnitudes), roles, scope, native clocks with
   precision. Keep a reported zero distinct from a missing cell.
3. Freeze the split with lineage groups before looking at any score (naive
   hashing leaked 610 protected rows in one audit).
4. Build many viewpoints per record: who-and-how beside how-only lenses, plus
   5-10 honest time views (recent change, trend, acceleration, seasonal phase,
   persistence, event spacing, turnover, publication age).
5. Train small lenses by contrast on the declared relation (same actor, same
   entity across measurements, same direction path): 2-layer set transformer,
   64-D, 20-60 epochs, fixed seeds, freeze and hash.
6. Ask questions with exhaustive truth; apply the scarcity exception - when the
   truth has fewer than ten answers return all of them and nothing else, when it
   has none return nothing.
7. Choose a roster **per question** on development data only (≥ 5 families,
   ρ ≤ 0.6).
8. Calibrate stopping with a **global absolute** cutoff learned across all
   sources, so the system can say "nothing here" (relative cutoffs collapse when
   a query has no true match).
9. Run the controls that catch a key: direct-description baseline, exact native-
   key lookup, held-out actors, several question families.
10. Measure admission with the nested all-other statistic; derive and gate the
    kernel on unseen queries; open the sealed test once.

Two measured lessons from this list: adding the *role* field (bid vs ask)
recovered all 10,530 lost slots that no amount of extra epochs could; and
training the lens for the right relation moved direction-path retrieval 4.7% →
100% and a source-date relation 78.7% → 100%.

### 3.7 Teleological Constellation Training and the runtime guard

Training (Phase 2) adds a frozen-instrument term to the generator's loss:

```
L(θ) = L_gen + Σ_m λ_m (1 - cos(φ_m(ŷ), c_m))
```

Gradients flow into θ, never into the frozen instruments; centroid hashes are
checked before and after. Where the backbone is inference-only this reduces to
best-of-K selection.

The runtime guard (Phase 3) is a deterministic test, no auxiliary learned model:

```
G_τ(ŷ; C(P)) = 1[ ∀m: cos(φ_m(ŷ), c_m) ≥ τ_m ]
```

Each slot is scored against its own threshold - there is no averaged gate that a
strong slot can sneak past. Thresholds are calibrated to a percentile of
authentic samples or by conformal calibration to a chosen false-accept rate.
Verdicts are typed: accept, new-region (learn), quarantine, refuse. Every output
carries its cosine trace, instrument hashes, centroid hash, thresholds and
attempt count.

Measured behaviour: the MNLM predictor that regresses the **mean** of a
multimodal next meaning lands off the manifold, so the guard accepted 62.1% of
authentic round trips, 78.3% of kernel-snapped outputs, and **0.0%** of
unsnapped generations. The paper reads that as the gate working, and as the
measurement that says what to change next.

### 3.8 Estimator validity - three controls, all of which fired

- **Monotonicity**: I(φ₁…φ_N;Y) ≥ max_i I(φ_i;Y) always. A joint estimate
  *below* its own best marginal is an estimator artifact. It fired: 10 dense
  instruments at n=192 gave a best single 0.303 bits but a joint 0.060, so no
  aggregate claim was made. Per-instrument admission and pairwise redundancy are
  unaffected (they are conditional and pairwise).
- **Known-zero suite**: candidates with I(X;Y|Z) = 0 by construction (a copy, a
  reflected copy, a scaled copy, a rotated pair). Subtracting a surrogate median
  manufactured > 0.05 bits in 30 of 40 cells (up to 0.69), verdict
  `SURROGATE_CENTERING_UNUSABLE_ON_THIS_POPULATION`.
- **Nested all-other G²** for categorical readings, with effective sample sizes
  (150,547 correlated pairs reduced to 4,074 disjoint), a frozen three-bin
  alphabet, multiplicity correction on an append-only ledger, and a duplicated-
  lens control that must contribute exactly zero.
- **Estimator-free route**: for identity among N candidates, Fano gives
  I ≥ (1-p_e)·log₂N - H_b(p_e); resolving 1 of 109,133 at p_e = 0 is ≥ 16.74
  bits with no density estimate.

Status: per-instrument admission sound, pairwise redundancy sound, identity
capacity sound, **aggregate panel bits provisional**.

### 3.9 Design invariants (enforced in code)

1. **Grounding is mandatory** - ungrounded claims are tagged provisional.
2. **No-flatten** - slots stay typed and separate through storage, search,
   graph, kernel, guard, ledger.
3. **Fail closed** - unknown lens, shape mismatch, uncalibrated guard, non-finite
   value, CPU fallback for a GPU instrument: each returns a structured typed
   error. No silent fallback. A lens that changed runtime is a different
   instrument. (Flattening was measured, not assumed, to destroy meaning: 15.9%
   vs 88.9% from identical information.)
4. **Append-only provenance** - hash-chained ledger, periodic Merkle checkpoints,
   superseded conclusions kept beside their corrections.
5. **Full-state verification** - a result counts only when the real path ran and
   its persisted state was read back at ≥ 3 before/action/after boundaries with
   negative controls.

---

## 4. Measured systems (selection)

| system | scale | headline result |
|---|---|---|
| **ClipCannon** (N=7, video/voice/style) | 4,044 dims, 28 signals/input | voice at SECS **0.961** mean from a 50-clip centroid (9/10 ≥ 0.95); Shakespeare LoRA holds character under prompt injection, emergent Golden-Age Spanish; 12,000 frame constellations → 188 micro-expressions |
| **Context Graph** (N=13, text/code) | 11,008 dense dims + 2 sparse vocabs + 128/token late interaction | 92 signals/input; 399,777 chunks → 491 labels → 128 skills |
| **Calyx** (engine) | ~570,000 lines Rust, 27 crates | constellation as the native record; no-flatten / fail-closed / grounding-mandatory; hash-chained ledger with bit-for-bit reproduce |
| **Leapable Law** (N=15) | 10,798,347 opinions scanned; 109,133 constellations; 75,576 anchors | 15 lanes admitted by measured bits; kernel **1,298/12,596 = 10.3%**, recall 1.0 over 63 held-out queries vs 0.95 gate; 2 planted fabrications → `NOT_IN_CORPUS`, 1 real case on a false proposition → `LOW_SUPPORT`, 3/3 caught; search 18/20 known-item at rank 1, 49.4 GiB → 209.3 MiB peak |
| **Biomedical** | 198,993 records; 2,435,817 edges; 13,133,538 agreement terms | kernel 21,954 (11.0%) perfect held-out recall; 726 falsification-screened hypotheses; 1,750 drug combinations all blocked fail-closed with the missing evidence named; metformin→T2D recovered, null control zero |
| **CalyxCash football** | 955,507 plays; 15,126 team-weeks | same-team-same-season 88.9% vs best single 84.6%, **flattened 15.9%**, table columns 0.8%, text embedder 0.6%, chance 0.5%; actors-on-events team ID 8% → 72% → 93% |
| **CalyxCash funds/records** | 55 sources; 105,746 financial windows; 129,221 recovered rows | P@10 63.4% → **98.5%** dev, 99.93% with stopping on 3,960 queries (all 2,688 scarce/empty cases pass); entity objective 5% → 46% → **98.99%**; identity lens 3.7% on *behaviour* (identity ≠ behaviour) |
| **MNLM ("JIK", from scratch)** | 115,053 docs → 8.19M atoms; 6.36M inputs × 6 instruments | lossless byte reconstruction; 381.6M typed edges; predictor beats copy on **12/12** senses; byte loss 5.875 → 3.971 (shuffled) → **2.169** (correct); guard accepts 62.1% authentic, 78.3% snapped, **0.0%** generated |

## 5. Register of refusals (abridged) - the other half of the evidence

| programme | refused | measured deficit |
|---|---|---|
| ME-JEPA-Code | no pass/fail predictor trained | I(panel; oracle) ≈ 0.46 of the ~1 bit required; signal only in the syntactic class |
| Leapable Law | no judge-outcome product | joint panel **0.060 bits** vs H(Y)=1.585 |
| Leapable Law | dissent-influence score | 0 of 28,834 citation edges attributable to a stored dissent row |
| Calyx biomedical | all 1,750 drug combinations blocked | missing safety/trial evidence; target-match fallacy built in as a gate |
| CalyxCash football | no market-beating forecast | 0.2152 vs sportsbook 0.2117; five tabular FMs correlated 0.984-0.996 (one instrument read five times); text/time-series ≤ 0.03 bits |
| CalyxCash funds | first sealed test **failed at 98.47%** | temporal drift after the training years; kept as a failure and disclosed |
| CalyxCash native | 42 temporal candidate lenses, zero admitted | a frozen description baseline was already perfect on identity |
| CalyxCash | **zero lenses formally admitted in bits** despite 100% dev retrieval | retrieval precision and admission in bits are different achievements |
| CalyxCash | "gap from best" stopping rule | failed 1 of 2,376 queries; relative scores have no anchor for "genuine" |
| CalyxCash geopolitics | frameworks withdrawn | country **-0.131 bits** vs price; calibrated and uninformative is not a product |
| MNLM | first predictor lost to copy on every sense; all generated outputs 0.0% accepted | the guard refusing a mean-regressed prediction is the gate working |
| MNLM | surrogate-centering estimator | manufactured > 0.05 bits in 30 of 40 known-zero cells |

The paper's reading of its own negatives: *"A system that can say no is the only
kind whose yes means anything."*

## 6. The four faces of intelligence (section 7)

The paper argues that compression (Solomonoff/AIXI), generalisation (Chollet),
world-modelling (LeCun/JEPA) and breadth×depth (Morris et al.) are four
projections of one object: grounded association. Compression face = the kernel;
generalisation face = a skill is a named region learned from O(k) grounded
examples; world-model face = prediction is constellation membership in a frozen
joint-embedding panel; breadth × depth = designable instruments × grounding.

---

## 7. Key numbers to remember

| quantity | value |
|---|---|
| dictionary grounding kernel / minimum set | ~10% / ~1% |
| differentiation floor per instrument | **0.05 bits** |
| redundancy ceiling | **0.6** |
| senses before a meaning is asserted | **5** (floor) |
| signals per input at N | N + C(N,2) + 1 (28 / 91 / 120 / 231 at N = 7 / 13 / 15 / 21) |
| measured kernels | 10.3% court, 11.0% clinical, 12% football, 13.83% financial |
| kernel acceptance gate | recall ≥ **0.95** on held-out queries |
| sufficiency gate | I(Φ;Y) ≥ H(Y) |
| statistically independent lenses from 57 admitted | ~21 |
| flattening cost (football retrieval) | 88.9% → **15.9%** |

---

## 8. What is usable in our engines (my extrapolation, not the paper)

The paper is about grounding meaning in associations; it says nothing about KV
caches. But four of its devices map cleanly onto the problems we are actually
measuring in Kindi, and each comes with a test we can run.

1. **Kernel-first memory (their §3.5) is a residency policy, not a metaphor.**
   Their result - a 10-14% generating set recovers held-out queries at ≥95%
   recall, and shrinks as the panel differentiates - is the same shape as our
   expert/KV residency question: keep the generating set resident, page the rest,
   and *prove the recall of the reduced set* on held-out work. Concretely for KV:
   keep the kernel rows resident, and measure the attention output against the
   full cache (we already have that gate: logits KL). The paper's discipline is
   the part we are missing - the reduced set is accepted **only** on held-out
   recall ≥ 0.95, not on a development score.

2. **No-flatten is a warning about our KV codecs.** Their measured 88.9% → 15.9%
   from pooling what should have stayed separate is the same failure mode as
   compressing K and V with one shared scale, or pooling per-head latents into
   one row. Our `KINDI_KV_F16` result (GPU KL 0.098 vs CPU oracle 6.4e-7) is an
   unexplained asymmetry of exactly this kind: keep channels typed and separate,
   and the comparison becomes diagnosable.

3. **The sufficiency gate is the right shape for our quality gates.** They
   refuse to train until I(Φ;Y) ≥ H(Y), then report the deficit per slot. Our KL
   gate answers "did it move" but not "could this codec ever carry the outcome".
   A cheap version for us: before accepting a KV codec at 64K, measure the bits
   the compressed rows carry about the next-token distribution (or, estimator-
   free, the identity capacity a la Fano) and refuse when the deficit is named.

4. **Two estimator controls we should copy verbatim.** (a) *Monotonicity*: a
   joint/pooled estimate must never fall below its own best marginal - if it
   does, the estimator is broken, not the model. (b) *Known-zero suite*: feed
   pairs that are identical by construction (f32 KV vs itself, a codec applied
   twice) and require exactly zero; the paper caught a proposed estimator
   manufacturing 0.69 bits on such inputs. Both are ten-line tests and they
   would have caught our f16 contradiction earlier.

5. **Per-query weighting (their eq. 5)** - weights on the simplex over
   instruments, chosen per question - is the same idea as our indexer's top-k
   selection, but with the weights *named and audited*. The measured lesson is
   the negative one: with 57 lenses at equal weight the strongest was diluted
   (18% vs 37%), and per-question rosters fixed it. Our indexer uses one global
   k for every query; a per-query k or weight with a held-out gate is the
   obvious experiment.

What does **not** transfer: the bits-of-meaning machinery depends on grounded
outcomes (a test that ran, a cell an authority holds, a settled market). We have
none for "is this token right", so any bits figure we compute is provisional in
their exact sense - and should be labelled so, as they do.
