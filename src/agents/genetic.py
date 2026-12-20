"""Genetic algorithm for scooter fleet rebalancing."""

import numpy as np

from src.planning import legal_actions, predict_transition


class GeneticAgent:
    name = "Genetic Algorithm"

    def __init__(
        self,
        population_size=30,
        generations=20,
        horizon=4,
        mutation_rate=0.15,
        elite_count=2,
        tournament_size=3,
        seed=42,
    ):
        if population_size < 2:
            raise ValueError("Population must contain at least two individuals.")

        if generations < 1 or horizon < 1:
            raise ValueError("Generations and horizon must be positive.")

        if not 0 <= mutation_rate <= 1:
            raise ValueError("Invalid mutation rate.")

        if not 1 <= elite_count < population_size:
            raise ValueError("Invalid elite count.")

        if not 1 <= tournament_size <= population_size:
            raise ValueError("Invalid tournament size.")

        self.population_size = population_size
        self.generations = generations
        self.horizon = horizon
        self.mutation_rate = mutation_rate
        self.elite_count = elite_count
        self.tournament_size = tournament_size
        self.seed = seed

    def repair_and_evaluate(self, env, chromosome):
        inventory = env.inventory.astype(float).copy()
        truck_zone = env.truck_zone
        total_reward = 0.0
        repaired = []

        for offset, gene in enumerate(chromosome):
            hour = env.hour + offset

            if hour >= env.config.time_steps:
                break

            action = int(gene)
            legal = legal_actions(env, inventory)

            if action not in legal:
                action = 0

            inventory, truck_zone, reward = predict_transition(
                env,
                inventory,
                truck_zone,
                hour,
                action,
            )

            repaired.append(action)
            total_reward += reward

        return tuple(repaired), float(total_reward)

    def greedy_chromosome(self, env, horizon):
        inventory = env.inventory.astype(float).copy()
        truck_zone = env.truck_zone
        chromosome = []

        for offset in range(horizon):
            best_action = 0
            best_reward = float("-inf")
            best_inventory = None
            best_truck = truck_zone

            for action in legal_actions(env, inventory):
                next_inventory, next_truck, reward = (
                    predict_transition(
                        env,
                        inventory,
                        truck_zone,
                        env.hour + offset,
                        action,
                    )
                )

                if reward > best_reward + 1e-9:
                    best_reward = reward
                    best_action = action
                    best_inventory = next_inventory
                    best_truck = next_truck

            chromosome.append(best_action)
            inventory = best_inventory
            truck_zone = best_truck

        return tuple(chromosome)

    def random_chromosome(self, env, horizon, rng):
        inventory = env.inventory.astype(float).copy()
        truck_zone = env.truck_zone
        chromosome = []

        for offset in range(horizon):
            legal = legal_actions(env, inventory)
            action = int(rng.choice(legal))

            chromosome.append(action)

            inventory, truck_zone, _ = predict_transition(
                env,
                inventory,
                truck_zone,
                env.hour + offset,
                action,
            )

        return tuple(chromosome)

    def tournament(self, ranked, rng):
        indices = rng.choice(
            len(ranked),
            size=self.tournament_size,
            replace=False,
        )

        winner = min(int(index) for index in indices)

        return ranked[winner][1]

    def crossover(self, parent_a, parent_b, rng):
        if len(parent_a) <= 1:
            return tuple(parent_a)

        point = int(rng.integers(1, len(parent_a)))

        return tuple(
            parent_a[:point] + parent_b[point:]
        )

    def mutate(self, chromosome, action_count, rng):
        genes = list(chromosome)

        for index in range(len(genes)):
            if rng.random() < self.mutation_rate:
                genes[index] = int(
                    rng.integers(0, action_count)
                )

        return tuple(genes)

    def select_action(self, env):
        horizon = min(
            self.horizon,
            env.config.time_steps - env.hour,
        )

        if horizon <= 0:
            return 0

        rng = np.random.default_rng(
            self.seed + env.hour
        )

        population = [
            tuple([0] * horizon),
            self.greedy_chromosome(env, horizon),
        ]

        while len(population) < self.population_size:
            population.append(
                self.random_chromosome(
                    env, horizon, rng
                )
            )

        cache = {}

        def evaluate(chromosome):
            if chromosome not in cache:
                cache[chromosome] = (
                    self.repair_and_evaluate(
                        env, chromosome
                    )
                )

            repaired, score = cache[chromosome]

            return score, repaired

        best_score = float("-inf")
        best_chromosome = tuple([0] * horizon)

        for generation in range(self.generations + 1):
            ranked = [
                evaluate(chromosome)
                for chromosome in population
            ]

            ranked.sort(
                key=lambda item: (-item[0], item[1])
            )

            if ranked[0][0] > best_score:
                best_score = ranked[0][0]
                best_chromosome = ranked[0][1]

            if generation == self.generations:
                break

            next_population = [
                chromosome
                for _, chromosome
                in ranked[:self.elite_count]
            ]

            while len(next_population) < self.population_size:
                parent_a = self.tournament(ranked, rng)
                parent_b = self.tournament(ranked, rng)

                child = self.crossover(
                    parent_a, parent_b, rng
                )

                child = self.mutate(
                    child,
                    len(env.actions),
                    rng,
                )

                repaired, _ = self.repair_and_evaluate(
                    env, child
                )

                next_population.append(repaired)

            population = next_population

        return int(best_chromosome[0])
