# Residual model: what was run and what came out

This records the development-tier runs of the residual model that `evaluation_freeze.md` specifies.
It is a results note, not a second pre-registration.

## What was fixed in advance and what was not

**Fixed in advance,** in `evaluation_freeze.md`, before any of these numbers were read:

- the three tiers and the rule that development work happens only on repeated ST-grouped folds
- the reference arm the model must beat: L1 on the pinned calls
- the architecture: a fixed offset from the reference arm, a correction learner, and a per-drug gate
  in [0, 1] chosen inside the training part
- the four target drugs: AMC, GEN, CTX, CAZ
- the inputs the correction may use, which include the call back-off, the mechanism features for the
  beta-lactams, and the presence/absence lens
- the pass condition for the nAP half of the claim: the interval must sit above -0.010

**Not fixed in advance:** which subset of the permitted inputs each run uses. The four runs below
are exploratory in that respect. They are reported together, including the one that made things
worse, so the selection is visible rather than hidden.

## Reference arms on these folds

| Arm | Mean nAP, 7 drugs |
|---|---|
| Determinant rule | 0.6871 |
| L1 on the pinned calls | 0.8584 |

The reference arm reproduces its committed value: run on the W6 folds with the Pathogen Detection
calls and the acquired block only, it gives 0.7401 against the 0.741 +/- 0.002 recorded in
`evaluation_freeze.md`, with CTX at 0.8080 against 0.808.

## The four runs

Each is the mean over five repeats of nAP(residual) minus nAP(L1 calls), on the same folds and the
same strains.

| Correction inputs | AMC | GEN | CTX | CAZ | Mean | Positive | Repeats positive |
|---|---|---|---|---|---|---|---|
| call back-off only | +0.0138 | +0.0098 | +0.0062 | +0.0142 | **+0.0110** | 19/20 | 5/5 |
| plus presence/absence lens | +0.0110 | +0.0006 | +0.0100 | +0.0120 | +0.0084 | 16/20 | 5/5 |
| plus mechanism features | **+0.0185** | +0.0090 | +0.0057 | +0.0139 | **+0.0118** | 19/20 | 5/5 |
| plus mechanism and a tuned correction | +0.0160 | +0.0049 | +0.0071 | +0.0181 | +0.0115 | 18/20 | 5/5 |

Every run clears the pre-registered condition, which asks only that the interval sit above -0.010.

## What each run says

**The call back-off carries the result.** Grouping alleles into families and point calls into genes,
and adding counts the linear arm cannot form, is worth about a point of nAP on its own. Nineteen of
the twenty drug-by-repeat differences are positive and all five repeats are positive.

**The presence/absence lens makes it worse, not better.** Sixty-four components of the pan-genome
drop the mean from +0.0110 to +0.0084 and gentamicin from +0.0098 to +0.0006. The reading that fits
the rest of this project is that those components carry lineage, the correction learns it, and the
held-out sequence types do not share it. A single run on one drug and one repeat had suggested the
opposite, which is why the five repeats exist.

**The mechanism features help the drug whose mechanism they encode, and only that drug.** Coding the
blaTEM promoter as one variable with six levels, rather than two independent indicator columns,
raises amoxicillin-clavulanate from +0.0138 to +0.0185, positive in all five repeats
(+0.0143, +0.0169, +0.0175, +0.0189, +0.0249) and lifting its nAP from 0.7201 to 0.7386. Gentamicin
and cefotaxime move slightly the other way. Those features are beta-lactam features, so this is the
pattern the biology predicts and not a general-purpose gain.

The columns themselves were already available to the reference arm, so the gain is a change of
representation rather than new information: what the promoter variant means depends on whether the
gene is present at all, and two independent indicators cannot say that.

**Tuning the correction changes nothing.** Searching six settings on the inner folds alongside the
gate moves the mean from +0.0118 to +0.0115. Amoxicillin-clavulanate falls, ceftazidime rises, and
the mean is flat to within a tenth of the measurement bar. The untuned setting is kept, and the question of whether the result is an artefact
of an untuned learner is answered.

## The clinical half of the claim

`evaluation_freeze.md` asks for two things together: an nAP interval above -0.010, and fewer very
major errors at a matched major error rate, in four of five repeats. The second half is computed
here from the saved per-strain scores of the arm carried forward. For each drug, repeat and arm the
threshold is set so that the major error rate is as close to 3% as it can be without exceeding it,
and the very major error rates are then compared at those matched thresholds.

| Drug | VME, L1 on calls | VME, residual | Change | Repeats with fewer |
|---|---|---|---|---|
| AMC | 0.496 | 0.471 | **-0.0251** | 5/5 |
| GEN | 0.201 | 0.197 | -0.0045 | 5/5 |
| CTX | 0.123 | 0.109 | -0.0145 | 5/5 |
| CAZ | 0.153 | 0.145 | -0.0074 | 4/5 |

Mean change -0.0129. All four drugs meet the four-of-five condition, so both halves of the
pre-registered rule are satisfied on the development tier.

The thresholds here are set on the same predictions they are scored on, which flatters both arms
equally and is what a matched comparison means; it is not an estimate of the error rate a new
laboratory would see. W16 does that separately, on held-out BioProjects of the external cohort.

## The arm carried forward

Call back-off plus mechanism features, untuned. Mean +0.0118 over the four target drugs,
amoxicillin-clavulanate +0.0185.

## What this does not yet show

The clinical half of the pre-registered claim, fewer very major errors at a matched major-error
rate, is not computed here. Neither is the internal report tier or either untouched test. Nothing
here may be described as a result on the lineage holdout, CABBAGE or the Yu split.

## Internal report tier: the lineage holdout

`evaluation_freeze.md` places the old lineage holdout in the internal report tier, to be run once
with the frozen configuration. It also notes that this partition has been read many times already,
so the paper must describe it as previously read rather than as a held-out test.

Run once, frozen configuration (call back-off plus mechanism features, untuned), training on the
split's train and validation strains together, testing on its 1,045 test strains from 103 sequence
types disjoint from training.

| Drug | nAP, L1 on calls | nAP, residual | Delta | VME, L1 | VME, residual | VME change | Resistant |
|---|---|---|---|---|---|---|---|
| AMC | 0.5511 | 0.6108 | **+0.0597** | 0.6276 | 0.5724 | **-0.0552** | 145 |
| CAZ | 0.6954 | 0.7074 | +0.0120 | 0.2558 | 0.3023 | +0.0465 | 43 |
| CTX | 0.8111 | 0.8080 | -0.0031 | 0.2394 | 0.2394 | 0.0000 | 71 |
| GEN | 0.5325 | 0.5138 | -0.0187 | 0.4211 | 0.4211 | 0.0000 | 38 |
| Mean | | | +0.0125 | | | -0.0022 |  |

Amoxicillin-clavulanate improves on both metrics and by much more than on the development tier:
+0.0597 nAP against +0.0183, and 5.5 points off its very major error rate. Its 145 resistant strains
are enough for the number to mean something, and the gain exceeds the 0.051 per-drug half-width this
project measured for amoxicillin-clavulanate on this partition.

The other three drugs say nothing either way. Ceftazidime, cefotaxime and gentamicin have 43, 71 and
38 resistant strains here, against per-drug half-widths of 0.035, 0.073 and 0.040, and the two
unchanged very major error rates are an artefact of how few resistant strains there are to move. The
mean over four drugs, +0.0125, is close to the development figure but carried by one drug.

This is one partition and one run. The five-repeat development result remains the reliable estimate;
this adds that the direction holds on a partition the development folds did not produce, and that
where the data can support a per-drug statement, amoxicillin-clavulanate, it is larger there.
