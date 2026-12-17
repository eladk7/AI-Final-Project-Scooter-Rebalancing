"""Central simulation configuration."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SimulationConfig:
    """Initial parameters for the simulation."""

    num_zones: int = 5
    total_scooters: int = 100
    num_trucks: int = 1
    truck_capacity: int = 20
    time_steps: int = 24
    random_seed: int = 42

    served_reward: float = 1.0
    unmet_penalty: float = 2.0
    distance_cost: float = 0.5
    relocation_cost: float = 0.1


DEFAULT_CONFIG = SimulationConfig()
