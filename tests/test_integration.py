"""Integration tests for the complete rebalancing system."""

import unittest
from pathlib import Path
from copy import deepcopy

import numpy as np
import pandas as pd

from src.environment import ScooterEnvironment
from src.agents.greedy import GreedyAgent
from src.agents.beam_search import BeamSearchAgent
from src.agents.genetic import GeneticAgent
from src.agents.q_learning import QLearningAgent
from experiments.run_comparison import NoRebalancingAgent, run_episode


class TestIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.model_path = Path("results/q_learning_model.json")
        cls.rl = QLearningAgent.load(cls.model_path)

    def agents(self):
        return [
            NoRebalancingAgent(),
            GreedyAgent(),
            BeamSearchAgent(beam_width=3, depth=2),
            GeneticAgent(
                population_size=10,
                generations=3,
                horizon=3,
            ),
            self.rl,
        ]

    def test_all_agents_complete_episode(self):
        for agent in self.agents():
            with self.subTest(agent=agent.name):
                result = run_episode(agent, seed=500)
                self.assertEqual(result["invalid_actions"], 0)
                self.assertEqual(
                    result["served"] + result["unmet"],
                    result["total_demand"],
                )
                self.assertGreaterEqual(result["service_rate"], 0)
                self.assertLessEqual(result["service_rate"], 100)
                self.assertTrue(np.isfinite(result["total_reward"]))

    def test_identical_demand(self):
        reference = None

        for agent in self.agents():
            env = ScooterEnvironment()
            env.reset(seed=501)

            if reference is None:
                reference = env.demand.copy()

            np.testing.assert_array_equal(reference, env.demand)

            for _ in range(env.config.time_steps):
                action = agent.select_action(env)
                env.step(action)

            np.testing.assert_array_equal(reference, env.demand)

    def test_scooter_conservation(self):
        for agent in self.agents():
            with self.subTest(agent=agent.name):
                env = ScooterEnvironment()
                env.reset(seed=502)

                for _ in range(env.config.time_steps):
                    action = agent.select_action(env)
                    self.assertIn(action, env.legal_actions())

                    _, _, done, _, info = env.step(action)

                    self.assertEqual(
                        int(env.inventory.sum()),
                        env.config.total_scooters,
                    )
                    self.assertTrue(np.all(env.inventory >= 0))
                    self.assertFalse(info["invalid_action"])

                self.assertTrue(done)

    def test_reward_formula(self):
        env = ScooterEnvironment()
        env.reset(seed=503)
        agent = GreedyAgent()

        for _ in range(env.config.time_steps):
            action = agent.select_action(env)
            _, reward, _, _, info = env.step(action)
            config = env.config

            expected = (
                config.served_reward * info["served"]
                - config.unmet_penalty * info["unmet"]
                - config.distance_cost * info["truck_distance"]
                - config.relocation_cost * info["relocated"]
            )

            self.assertAlmostEqual(reward, expected)

    def test_reproducibility(self):
        for agent in self.agents():
            first = run_episode(agent, seed=504)
            second = run_episode(agent, seed=504)

            first.pop("execution_time", None)
            second.pop("execution_time", None)

            self.assertEqual(first, second)

    def test_zero_demand(self):
        for agent in self.agents():
            result = run_episode(
                agent, seed=505, demand_multiplier=0.0
            )

            self.assertEqual(result["total_demand"], 0)
            self.assertEqual(result["served"], 0)
            self.assertEqual(result["unmet"], 0)
            self.assertEqual(result["invalid_actions"], 0)

    def test_high_demand(self):
        for agent in self.agents():
            result = run_episode(
                agent, seed=506, demand_multiplier=3.0
            )

            self.assertGreater(result["total_demand"], 0)
            self.assertEqual(
                result["served"] + result["unmet"],
                result["total_demand"],
            )
            self.assertEqual(result["invalid_actions"], 0)

    def test_truck_capacity(self):
        for agent in self.agents():
            env = ScooterEnvironment()
            env.reset(seed=507)

            for _ in range(env.config.time_steps):
                action = agent.select_action(env)
                _, _, _, _, info = env.step(action)

                self.assertLessEqual(
                    info["relocated"],
                    env.config.truck_capacity,
                )

    def test_rl_model_not_empty(self):
        self.assertTrue(self.model_path.exists())
        self.assertGreater(len(self.rl.q_table), 0)

        for actions in self.rl.q_table.values():
            for value in actions.values():
                self.assertTrue(np.isfinite(value))

    def test_rl_model_frozen(self):
        before = deepcopy(self.rl.q_table)
        run_episode(self.rl, seed=508)
        self.assertEqual(before, self.rl.q_table)

    def test_training_results(self):
        history = pd.read_csv(
            "results/q_learning_training.csv"
        )

        self.assertEqual(len(history), 3000)
        self.assertEqual(int(history["episode"].iloc[-1]), 3000)
        self.assertTrue(np.isfinite(history["total_reward"]).all())
        self.assertTrue(history["epsilon"].is_monotonic_decreasing)
        self.assertTrue((history["invalid_actions"] == 0).all())

    def test_comparison_results(self):
        results = pd.read_csv(
            "results/all_agents_initial_results.csv"
        )

        self.assertEqual(len(results), 50)
        self.assertEqual(results["agent"].nunique(), 5)
        self.assertEqual(results["seed"].nunique(), 10)

        self.assertFalse(
            results.duplicated(["agent", "seed"]).any()
        )

        self.assertTrue((results["invalid_actions"] == 0).all())

        self.assertTrue(
            (
                results["served"] + results["unmet"]
                == results["total_demand"]
            ).all()
        )

        self.assertTrue(
            (
                results.groupby("seed")["total_demand"]
                .nunique() == 1
            ).all()
        )

        self.assertTrue(results["service_rate"].between(0, 100).all())
        self.assertTrue(np.isfinite(results["total_reward"]).all())
        self.assertTrue((results["execution_time"] >= 0).all())

    def test_seed_separation(self):
        training_seeds = set(range(10000, 13000))

        results = pd.read_csv(
            "results/all_agents_initial_results.csv"
        )

        evaluation_seeds = set(results["seed"].astype(int))

        self.assertTrue(
            training_seeds.isdisjoint(evaluation_seeds)
        )


if __name__ == "__main__":
    unittest.main()
