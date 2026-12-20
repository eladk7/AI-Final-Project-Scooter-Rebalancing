"""Limited-width lookahead search for fleet rebalancing."""

from src.planning import legal_actions, predict_transition


class BeamSearchAgent:
    name = "Beam Search"

    def __init__(self, beam_width=5, depth=3):
        if beam_width < 1 or depth < 1:
            raise ValueError("Width and depth must be positive.")

        self.beam_width = beam_width
        self.depth = depth

    def select_action(self, env):
        horizon = min(
            self.depth,
            env.config.time_steps - env.hour,
        )

        if horizon <= 0:
            return 0

        beam = [
            (
                0.0,
                env.inventory.astype(float).copy(),
                env.truck_zone,
                (),
            )
        ]

        for offset in range(horizon):
            candidates = []

            for score, inventory, truck_zone, path in beam:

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

                    candidates.append(
                        (
                            score + reward,
                            next_inventory,
                            next_truck,
                            path + (action,),
                        )
                    )

            candidates.sort(
                key=lambda item: (-item[0], item[3])
            )

            beam = candidates[:self.beam_width]

        return beam[0][3][0]
