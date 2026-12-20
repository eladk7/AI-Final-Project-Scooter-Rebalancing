# Electric Scooter Fleet Rebalancing

Academic artificial intelligence project comparing search,
evolutionary optimization and reinforcement learning.

## Objective

Maximize served customer trips while minimizing unmet
demand and operational relocation costs.

## Simulation

- Five urban zones
- 100 electric scooters
- One relocation truck
- Truck capacity: 20 scooters
- 24 hourly decision steps
- Synthetic stochastic origin-destination demand
- Fixed distance matrix
- Gymnasium-compatible environment
- Reproducible random seeds

## Algorithms

| Algorithm | Approach |
|---|---|
| No Rebalancing | Control policy |
| Greedy | Immediate reward optimization |
| Beam Search | Limited-width lookahead |
| Genetic Algorithm | Evolutionary optimization |
| Q-Learning | Tabular reinforcement learning |

## Reward

Reward = served - 2 * unmet - 0.5 * distance - 0.1 * relocated

Invalid actions incur an additional penalty.

## Installation

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt

## Run simulation

    .\.venv\Scripts\python.exe main.py

## Train Q-Learning

    .\.venv\Scripts\python.exe -m experiments.train_rl --episodes 3000

## Compare all agents

    .\.venv\Scripts\python.exe -m experiments.run_all_agents

## Run tests

    .\.venv\Scripts\python.exe -m unittest discover -s tests -v

## Validate project

    .\.venv\Scripts\python.exe -m experiments.validate_project

## Experimental methodology

- Identical demand seeds across policies.
- Training seeds: 10000-12999.
- Preliminary evaluation seeds: 100-109.
- Frozen Q-Learning policy during evaluation.
- Planning agents use expected rather than realized future demand.

## Evaluation metrics

- Served trips
- Unmet demand
- Service rate
- Truck distance
- Relocated scooters
- Cumulative reward
- Execution time
- Invalid actions

## Limitations

- Synthetic rather than real-world demand.
- Simplified travel and relocation assumptions.
- Deterministic expected-demand planning approximation.
- Discretized Q-Learning states.
- Preliminary hyperparameters.
- No guarantee of global optimality or RL convergence.

## Project structure

- src/: simulation and algorithms
- experiments/: training and evaluation
- tests/: unit and integration tests
- results/: experimental outputs and trained model
- docs/: project documentation

## Status

Stage 11 development checkpoint.

Final experiments, resource measurements, statistical
analysis and the academic report remain separate stages.

## Final experiments

    .\.venv\Scripts\python.exe -m experiments.optimize_rl
    .\.venv\Scripts\python.exe -m experiments.run_final_experiments
    .\.venv\Scripts\python.exe -m experiments.analyze_final_results

Final experiment results are stored in results/final.

Statistical analysis files are stored in
results/final/analysis.

Figures are stored in results/figures.

The experimental methodology is documented in docs.

The final evaluation includes 1000 main episodes,
60 separate memory measurements and 80 sensitivity
episodes.

Statistical analysis uses paired bootstrap confidence
intervals against the Greedy baseline.

Stage 12 research checkpoint: implementation,
experiments and statistical analysis completed,
subject to successful automated validation.

## Final Submission

Author: Elad Keisar

### Complete Academic Report

[Final Report](docs/Elad_Keisar_AI_Complete_Report.docx)

### Hebrew Interactive Simulator

    python -m streamlit run app.py

### Automated Tests

    python -m experiments.run_tests

### AI Development Conversation

https://chatgpt.com/share/6b27d34c-3658-83ed-93bc-81f665de6270

### GitHub Repository

https://github.com/eladk7/AI-Final-Project-Scooter-Rebalancing

