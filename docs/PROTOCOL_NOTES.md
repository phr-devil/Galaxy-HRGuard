# Protocol notes

Four decisions in this package are easy to get wrong, and each of them has
already been got wrong once. They are written down here with the failure mode
attached, because the failure mode is the part that a reader cannot reconstruct
from the code alone.

## 1. The inverted GroupKFold

**What the protocol requires.** A fold `fi` is scored by a model that never saw
the participants in that fold. Fit on the complement, score the fold.

**What v0.6 did.** It fitted on `folds == fi` and scored on the complement. Every
number was then produced by a model trained on the participant it was scoring —
the exact opposite of the intent — while the fold map itself was correct, so the
output looked plausible. The defect was found by an audit
(`legacy/original_dev/audit_inverted_groupkfold.py`) that checked which
participants appeared on each side, not what the metrics looked like.

**What the current code does.** `arms.cross_fit` fits on `folds != fi` and scores
`folds == fi`, and asserts three invariants on every run:

1. no participant appears on both sides of a fold;
2. no fold scores more than four participants;
3. every row receives exactly one out-of-fold score.

These raise rather than warn. A run that violates any of them produces no output
at all, which is the only behaviour that survives a distracted future maintainer.

**Why it is in this file.** The numbers from the defective version were internally
consistent and looked publishable. Nothing in the metrics would have flagged it.
If you re-implement this protocol, assert the split geometry first and the
metrics second.

## 2. The recall denominator

**What the protocol requires.** Recall counts *onset episodes*: runs of
unreliable windows, deduplicated, whose first window had a reliable history.

**The trap.** It is easy to pass the frame of positive windows instead. Five
overlapping 8 s windows on a 2 s grid are one 14 s event, not five. Scoring
windows inflates the denominator by roughly a factor of five and silently
changes what "recall" means while leaving every other number in the report
plausible.

**How the code handles it.** `online.greedy_alarms` inspects the events frame it
is given and raises if it finds repeated `(participant, session, episode_id)`
keys. Every report record carries `denominator_kind: "onset_episode"` and
`n_onset_episodes`, so a number cannot travel without the denominator it was
divided by. `tests/test_online.py` checks the guard fires.

Onset episodes whose first target window had an unreliable history are excluded
outright: those failures were already running before anything could be observed,
so they are not onsets and no predictor could have caught them.

## 3. Three online views that are not interchangeable

| View | Threshold source | Lead rule | Controller | Answers |
| --- | --- | --- | --- | --- |
| `greedy_alarms` | the whole score order | positive lead | n/a | what is achievable if the future were known |
| `causal_online_alarms(control=True)` | the participant's own past scores | **strictly positive** | yes | what a deployed device can do, calibrated to the budget |
| `causal_online_alarms(control=False)` | the participant's own past scores | zero lead counted | no | the same question without correcting drift |
| `cross_threshold_alarms` | training-fold scores only | zero lead counted | no | what happens when the cutoff is calibrated elsewhere |

Three specific traps:

- **Mixing lead rules.** The controlled view discards a detection that lands on
  the episode's own first window (lead = 0); the other two count it. Swapping the
  rules moves recall without changing a single alarm, which is exactly the kind of
  change that survives review.
- **Dropping the controller.** Without it, a bursty arm places far fewer alarms
  than its budget allows, and the comparison against a well-behaved arm becomes a
  statement about burstiness rather than about skill.
- **Counting alarms that were suppressed.** The budget and the cooldown discard
  alarms after the decision to fire. If the controller's bookkeeping only sees the
  alarms that survived, it believes it is under-firing and raises the level
  indefinitely. `online._sweep` therefore passes the real `used` counter into
  `decide`, which is what makes the realised alarm rate track the nominal budget.

## 4. Two rules that look like details and are not

**Fig. 4 episode selection.** The trace example is chosen by rule, not by hand:
among episodes of the class-median duration that have at least 8 s of session
before and 6 s after, the wrong-value class takes the episode whose *episode-mean*
error is closest to the cohort median, and the no-output class takes the earliest.
Two things follow, and both have been violated in earlier drafts:

- the error used for the choice is the mean over the episode's windows, not the
  error of its first window. The two differ, and substituting one for the other
  changes which participant appears in the panel;
- the rank that orders activities in Fig. 8a is the pooled unreliable share
  (wrong + no output over reference-valid windows), not the insufficient share
  alone. Sorting by the wrong one reorders the panel while keeping every bar
  value correct.

**Percentage columns.** `*_share` is on 0–1 and `*_pct` on 0–100, and every
`*_pct` is exactly `100 ×` its share. A panel that mixes the two scales looks
like a units error in the figure and is a units error in the table. Missing
values stay empty: a window with no reference value contributes to no share, and
writing a zero there would enter it into a denominator it does not belong to.
