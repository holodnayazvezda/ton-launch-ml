# Matched decision clocks on TON Uranus

Exploratory analysis specified on 2027-01-01 before producing the extra feature arrays. Previous results on this split are known. This is a technical ablation. No promotion, threshold selection, live trade, or access to the January observations. All cohort selection is fixed by the existing +80 study, including terms that would be unavailable at +15. No claim that a +15 policy could select this subset ahead of time.

## Sample

Exactly the published 847 historical training and subsequent 606 test launches in ordinal/derived.json.gz. The reference split is 13–27 and 28–31 December. Only the pre_entry outcomes at +85/+245 for each of four sizes. Same eligibility, same dates and target. No use of post-cutoff trades during feature construction. All ages are whole chain seconds. Group by issuer for paired resampling. Leave out each UTC day and single positive for diagnostic checks only.

## Models

Use all six targets in the base direct logistic grid, intercept, per-feature training means and population deviations, clipping at 5, coefficient penalty 10 (half factor in objective), coherency projection as in partition. No tuning. Models are fitted independently.

1. Abbreviated early view. Rebuild eight variables from [0,15), split first quarter at 4 s, recency scaled by 15, reserve change from second 4 divided by the fixed +15 hurdle. Same threshold known on first prefix. No knowledge of +15 to +80 in the vector.
2. Published grid. Standard eight variables from [0,80). Retain original weights and independently refit for parity.
3. Address split on top of the published eight variables. Add log(1 + amount in TON) for four totals on [15,80). First observed buys by outsiders, repeat buys by prior outsider buyers, sells by outsiders with a purchase before second 15, creator buys. For a first arrival its later buys are repeats, even in one block. Addresses are not people. This is inspired by the separation of activity of one participant and activity across traders in Tóth et al. https://arxiv.org/abs/1108.1632 . This protocol does not import their order-book model.

## Evaluation

Primary = Brier for positive conservative payout at 1 TON comparing model 3 with 2. Secondary = same comparison on the remaining three amounts and comparison of model 1 with 2. Also show paired AP with ties, predictions and observed counts, aggregate Brier over the six marks at all sizes, issuer bootstrap (5000, seed 27), remove one positive or one calendar day, and cases where the early and later prefixes are identical. A negative change in loss is favorable. Reuse of labels means all results are exploratory. Use independent score checks. A small or unstable difference warrants no replacement.
