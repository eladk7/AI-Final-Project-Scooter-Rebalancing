# Statistical Analysis Methodology

## Evaluation design

Five policies are evaluated at four demand levels
using 50 independent seeds per level.

All policies share the same demand realizations
within each scenario and seed.

## Descriptive statistics

The analysis reports:

- Mean
- Sample standard deviation
- Median
- Minimum and maximum
- 95 percent bootstrap confidence intervals

## Bootstrap confidence intervals

Percentile bootstrap with 10000 resamples.
The bootstrap random seed is 2026.

Each scenario uses the 50 independent test seeds
as the resampling units.

## Paired comparison

For each scenario and seed:

Difference = candidate metric - Greedy metric

Positive differences are favorable for service,
served trips and cumulative reward.

Negative differences are favorable for unmet demand,
operational cost, distance, relocations and runtime.

A service rate difference is expressed in
percentage points.

## Overall comparison

The four demand levels are averaged within each seed
before computing paired differences.

The bootstrap therefore resamples 50 seed-level
observations rather than treating all 200 scenario
observations as independent.

Demand levels receive equal weight.

## Sensitivity experiment

Beam Search and Genetic Algorithm are compared
with the same three-hour planning horizon.

Paired differences are calculated using ten seeds
per demand level.

## Interpretation

Confidence intervals are exploratory and unadjusted
for multiple comparisons.

They should not be interpreted as proof of universal
algorithm superiority.

The experiments use synthetic demand and a simplified
simulation environment.

## Resource measurements

Runtime excludes memory tracing.

Memory measurements represent peak traced allocations,
not total process memory.

Operational costs are weighted abstract units,
not monetary estimates.

## Model selection

The Q-Learning model was selected on validation seeds
before the independent final test evaluation.

Final test results are used for reporting, not tuning.
