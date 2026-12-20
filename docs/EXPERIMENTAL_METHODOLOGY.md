# Final Experimental Methodology

## Training

Q-Learning candidates:

- 3000 episodes
- 10000 episodes
- 30000 episodes

All candidates use the same learning hyperparameters.
Training seeds start at 10000.

The original model is preserved.

## Validation

- Seeds: 2000-2029
- Demand multipliers: 0.5, 1.0, 1.5, 2.0
- 120 evaluation episodes per candidate
- Greedy included as a reference policy
- Model selection based on mean cumulative reward
- No learning or exploration during evaluation

## Final evaluation

- Seeds: 5000-5049
- Four demand levels
- Five policies including the no-rebalancing control
- 1000 evaluation episodes
- Independent of training and validation

## Resource measurements

- Execution time
- Peak traced memory
- Training time
- Model size
- Operational relocation costs

## Statistical analysis

- Mean
- Standard deviation
- Paired differences against Greedy
- Confidence intervals
- Performance by demand level

Final test results must not be used to select the model.

The selected model is the best of the evaluated
Q-Learning candidates, not necessarily the best
possible reinforcement learning policy.
