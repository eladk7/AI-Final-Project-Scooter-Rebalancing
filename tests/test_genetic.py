import unittest
import numpy as np

from src.environment import ScooterEnvironment
from src.agents.genetic import GeneticAgent


class TestGeneticAgent(unittest.TestCase):

    def setUp(self):
        self.env = ScooterEnvironment()
        self.env.reset(seed=42)

        self.agent = GeneticAgent(
            population_size=12,
            generations=5,
            horizon=3,
        )

    def test_legal_action(self):
        action = self.agent.select_action(self.env)

        self.assertIn(
            action, self.env.legal_actions()
        )

    def test_reproducibility(self):
        first = self.agent.select_action(self.env)
        second = self.agent.select_action(self.env)

        self.assertEqual(first, second)

    def test_environment_not_modified(self):
        inventory = self.env.inventory.copy()
        demand = self.env.demand.copy()
        hour = self.env.hour
        truck = self.env.truck_zone

        self.agent.select_action(self.env)

        np.testing.assert_array_equal(
            inventory, self.env.inventory
        )

        np.testing.assert_array_equal(
            demand, self.env.demand
        )

        self.assertEqual(hour, self.env.hour)
        self.assertEqual(truck, self.env.truck_zone)

    def test_no_future_demand_access(self):
        first = self.agent.select_action(self.env)

        self.env.demand[:] = 999

        second = self.agent.select_action(self.env)

        self.assertEqual(first, second)

    def test_invalid_gene_repair(self):
        repaired, score = (
            self.agent.repair_and_evaluate(
                self.env,
                (99999, 99999, 99999),
            )
        )

        self.assertEqual(repaired, (0, 0, 0))
        self.assertTrue(np.isfinite(score))

    def test_fitness_is_finite(self):
        chromosome = self.agent.greedy_chromosome(
            self.env, 3
        )

        repaired, score = (
            self.agent.repair_and_evaluate(
                self.env, chromosome
            )
        )

        self.assertEqual(len(repaired), 3)
        self.assertTrue(np.isfinite(score))

    def test_crossover(self):
        rng = np.random.default_rng(42)

        child = self.agent.crossover(
            (1, 2, 3),
            (4, 5, 6),
            rng,
        )

        self.assertEqual(len(child), 3)
        self.assertEqual(child[0], 1)
        self.assertEqual(child[-1], 6)

    def test_mutation_bounds(self):
        rng = np.random.default_rng(42)

        child = self.agent.mutate(
            (0, 1, 2),
            len(self.env.actions),
            rng,
        )

        for gene in child:
            self.assertGreaterEqual(gene, 0)
            self.assertLess(
                gene, len(self.env.actions)
            )

    def test_final_hour(self):
        self.env.hour = 23

        action = self.agent.select_action(self.env)

        self.assertIn(
            action, self.env.legal_actions()
        )

    def test_full_episode(self):
        for _ in range(24):
            action = self.agent.select_action(self.env)

            _, _, done, _, info = self.env.step(action)

            self.assertFalse(info["invalid_action"])

            self.assertEqual(
                int(self.env.inventory.sum()), 100
            )

            self.assertTrue(
                np.all(self.env.inventory >= 0)
            )

        self.assertTrue(done)


if __name__ == "__main__":
    unittest.main()
