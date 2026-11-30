# Experiment 1: how much conditioning

| fraction | bits | pLDDT | Ref-TM | >=0.5 | >=0.6 | identity | diversity |
|---|---|---|---|---|---|---|---|
| 0 % | 0 | 35.8 | 0.281 | 0.0 % | 0.0 % | 0.055 | - |
| 10 % | 51 | 34.4 | 0.260 | 0.0 % | 0.0 % | 0.085 | - |
| 25 % | 125 | 33.0 | 0.288 | 0.0 % | 0.0 % | 0.128 | - |
| 50 % | 251 | 32.9 | 0.281 | 0.0 % | 0.0 % | 0.202 | - |
| 100 % | 505 | 44.6 | 0.521 | 45.0 % | 45.0 % | 0.339 | - |

## Gate verdict

**Anchor Experiments 2 and 3 at 100 %.** That is the lowest fraction clearing 10 % of designs above TM 0.5 (it reaches 45.0 %). Running them at a lower fraction measures arms against each other on a floor.

The planned 25 %% anchor does NOT clear the gate. Either move the anchor or report Experiments 2 and 3 on local and mechanism endpoints and treat their structural columns as uninformative.

## What this panel can resolve

Between-reference SD 0.045, within-reference SD 0.158, so 7 % of the spread is between proteins.

A paired comparison removes the between-reference part. With ten references, the smallest paired difference detectable at 80 % power is about **0.140 Ref-TM** if the paired differences have SD 0.158. Read every non-significant contrast against that number.
