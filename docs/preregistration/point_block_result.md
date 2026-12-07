# Do point calls add to the acquired-gene catalogue on unseen sequence types?

A results note, not a pre-registration. The question was settled earlier on the Pathogen Detection
calls and the W6 folds; this repeats it on the current folds and the full call set, because the
reference arm every later comparison uses is built on acquired plus point calls and that choice
should be visible rather than assumed.

## Design

Two runs of the same reference arm, `trilens.experiments.l1_calls_baseline`, differing only in the
determinant block: acquired columns alone, against acquired plus point. Same strains, same five
repeats of ST-grouped folds, same sparse logistic model with no tuning.

## Result

Mean nAP over five repeats.

| Drug | Acquired only | Acquired plus point | Delta | Repeats positive |
|---|---|---|---|---|
| AMP | 0.9209 | 0.9384 | +0.0175 | 5/5 |
| CIP | 0.6238 | 0.9542 | **+0.3304** | 5/5 |
| AMC | 0.6532 | 0.7201 | +0.0669 | 5/5 |
| SXT | 0.8893 | 0.8927 | +0.0034 | 5/5 |
| GEN | 0.7906 | 0.7916 | +0.0010 | 4/5 |
| CTX | 0.8938 | 0.8994 | +0.0056 | 5/5 |
| CAZ | 0.7859 | 0.8088 | +0.0229 | 5/5 |
| **Mean** | **0.7939** | **0.8579** | **+0.0640** | |

## Reading

Point calls belong in the reference arm. The effect is overwhelmingly ciprofloxacin, which gains a
third of a point of nAP, and that is what the biology predicts: fluoroquinolone resistance in
\textit{E. coli} is chromosomal substitution in gyrA and parC, and those mutations are absent by
construction from a catalogue of acquired genes. Amoxicillin-clavulanate gains 0.067 through the
blaTEM and ampC promoter columns. Gentamicin gains nothing, which is also right, since no point
column in this matrix acts on it.

The earlier run on the Pathogen Detection calls and the W6 folds reached the same conclusion with a
smaller effect, mean +0.0233 over seven drugs with ciprofloxacin supplying 76% of it. The larger
figure here comes from the fuller call set, which has 100 point columns against 82 and covers 6,961
strains against 5,072.

A model that reported only the acquired block would understate ciprofloxacin by a third of a point,
so any comparison against a calls baseline should state which block that baseline used.
