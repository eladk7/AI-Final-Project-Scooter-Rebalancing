"""Shared evaluation metrics for all agents."""

from dataclasses import dataclass, asdict


@dataclass
class EpisodeMetrics:
    total_demand: int = 0
    served: int = 0
    unmet: int = 0
    truck_distance: float = 0.0
    relocated: int = 0
    total_reward: float = 0.0
    invalid_actions: int = 0
    execution_time: float = 0.0

    def update(self, reward, info):
        self.total_demand += info["total_demand"]
        self.served += info["served"]
        self.unmet += info["unmet"]
        self.truck_distance += info["truck_distance"]
        self.relocated += info["relocated"]
        self.total_reward += reward
        self.invalid_actions += int(info["invalid_action"])

    @property
    def service_rate(self):
        if self.total_demand == 0:
            return 100.0

        return 100.0 * self.served / self.total_demand

    def to_dict(self):
        result = asdict(self)
        result["service_rate"] = self.service_rate
        return result
