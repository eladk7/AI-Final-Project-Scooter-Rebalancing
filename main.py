"""Run a demonstration without active rebalancing."""

from src.environment import ScooterEnvironment
from src.demand import ZONE_NAMES


def main():
    env = ScooterEnvironment()
    env.reset(seed=42)

    total_served = 0
    total_unmet = 0
    total_reward = 0.0

    print("SCOOTER REBALANCING SIMULATION")
    print("=" * 60)

    print("Initial inventory:")

    for name, count in zip(ZONE_NAMES, env.inventory):
        print(f"{name}: {count}")

    print("-" * 60)

    for hour in range(env.config.time_steps):
        _, reward, terminated, _, info = env.step(0)

        total_served += info["served"]
        total_unmet += info["unmet"]
        total_reward += reward

        print(
            f"Hour {hour:02d} | "
            f"Served: {info['served']:3d} | "
            f"Unmet: {info['unmet']:3d} | "
            f"Reward: {reward:7.2f}"
        )

        if terminated:
            break

    total_demand = total_served + total_unmet

    service_rate = (
        100 * total_served / total_demand
        if total_demand else 100.0
    )

    print("=" * 60)
    print("SIMULATION SUMMARY")
    print(f"Total demand: {total_demand}")
    print(f"Served trips: {total_served}")
    print(f"Unmet demand: {total_unmet}")
    print(f"Service rate: {service_rate:.2f}%")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Final inventory: {env.inventory.tolist()}")
    print(f"Total scooters: {env.inventory.sum()}")


if __name__ == "__main__":
    main()
