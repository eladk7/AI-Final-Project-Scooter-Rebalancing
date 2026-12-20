# Resource Measurement Methodology

## Main evaluation

- Five policies
- Four demand multipliers
- Fifty independent seeds per demand level
- 1000 evaluation episodes
- Twenty-four hourly decisions per episode

## Runtime

Execution time is measured without memory tracing.
Policy construction and training are excluded.

Policy order rotates across seeds to reduce order effects.

## Memory

Memory is measured separately using Python tracemalloc.

- Three seeds per demand level
- Five policies
- Four demand levels
- 60 memory measurement episodes

The reported metric is peak traced allocated memory in MiB.

Memory tracing includes policy construction and episode
execution, including loading the selected RL model.

This is not total operating-system process memory.
Some native allocations may not be captured.

## Operational cost

Operational cost equals:

0.5 * truck distance + 0.1 * relocated scooters

These are abstract weighted cost units, not actual currency.

## Sensitivity experiment

Beam Search and Genetic Algorithm are compared using
the same three-hour planning horizon.

- Four demand levels
- Ten seeds per level
- Two algorithms
- 80 sensitivity episodes

Other algorithm parameters remain unchanged.

This experiment controls planning horizon but does not
equalize computational budgets.

## Total

1000 main evaluation episodes
60 separate memory episodes
80 sensitivity episodes

The selected RL model remains frozen throughout.
