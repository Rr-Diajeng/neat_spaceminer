"""
Evaluate the trained agent (winner.pkl) on RANDOM layouts.

The fixed competition map (play_harness.py) is deterministic, so running it
repeatedly gives the same score every time. This script instead runs the agent on
several *random* mineral/asteroid layouts to show individual + average scores that
genuinely vary -- a robustness / generalisation check for the report (Section 4.2).

The layouts are generated from FIXED random seeds (BASE_SEED + episode index), so
the maps -- and therefore the scores -- are reproducible: anyone who runs this gets
the exact same numbers reported.

Scoring uses the competition formula:  score = alive_time / 4 + minerals * 100.

Usage:
    python eval_random.py            # 5 random layouts (default), prints each + average
    python eval_random.py 10         # 10 random layouts
"""

import math
import pickle
import random
import sys

import neat

from agent_common import get_inputs, apply_action
import miner_neat2 as mn   # reuses the headless Spaceship/Mineral/Asteroid + constants

BASE_SEED = 100   # change this to draw a different (but still reproducible) set of maps


def load_net():
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                         neat.DefaultSpeciesSet, neat.DefaultStagnation,
                         "neat_config.txt")
    with open("winner.pkl", "rb") as f:
        genome = pickle.load(f)
    return neat.nn.FeedForwardNetwork.create(genome, config)


def run_random_episode(net, seed):
    """Play one episode on a random layout built from `seed`. Returns (alive, minerals, score)."""
    rng = random.Random(seed)
    ship = mn.Spaceship()
    minerals = [mn.Mineral(rng) for _ in range(mn.NUM_MINERALS)]
    asteroids = [mn.Asteroid(rng) for _ in range(mn.NUM_ASTEROIDS)]

    alive = 0
    while True:
        alive += 1
        apply_action(ship, net.activate(get_inputs(ship, minerals, asteroids)))
        ship.mine(minerals)                                   # auto-mine
        while len(minerals) < mn.NUM_MINERALS:                # replenish
            minerals.append(mn.Mineral(rng))

        collided = False
        for a in asteroids:
            a.move()
            if math.hypot(ship.x - a.x, ship.y - a.y) < ship.radius + a.radius:
                collided = True

        if collided or ship.fuel <= 0 or alive >= mn.MAX_STEPS:
            break

    score = alive / 4.0 + ship.minerals * 100
    return alive, ship.minerals, score


def main():
    episodes = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    net = load_net()

    scores = []
    for ep in range(episodes):
        alive, minerals, score = run_random_episode(net, seed=BASE_SEED + ep)
        scores.append(score)
        print(f"Episode {ep + 1}: alive_time={alive}  minerals={minerals}  score={score:.1f}")

    print()
    print(f"Individual scores: {[round(s, 1) for s in scores]}")
    print(f"Average score    : {sum(scores) / len(scores):.1f}")


if __name__ == "__main__":
    main()
