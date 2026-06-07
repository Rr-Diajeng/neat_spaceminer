"""
Convergence graph for the Space Miner NEAT run.

Reads the saved NEAT checkpoints (neat-checkpoint-10 ... -200) and plots how the
GRADED GAME SCORE improved over generations. No retraining needed.

For each checkpoint we take that generation's champion (best genome) and replay it
on the fixed competition map to get its real competition score:

    score = minerals * 100 + alive_time / 4

This is exactly the number play_harness.py reports -- it lands on 11550 for the
final winner. (We deliberately do NOT plot the internal training fitness, which is
inflated by shaping + random-map bonuses; the graph shows only the score we are
actually graded on.)

Output: convergence.png

Run:  python plot_convergence.py
"""

import glob
import math
import re

import neat
import matplotlib
matplotlib.use("Agg")          # headless: write a PNG, don't open a window
import matplotlib.pyplot as plt

import agent_common as ac
import miner_neat2 as M

CONFIG = neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                     neat.DefaultSpeciesSet, neat.DefaultStagnation,
                     "neat_config.txt")


def graded_score(genome):
    """Replay a genome on the fixed map and return ONLY the real competition score
    (minerals*100 + alive_time/4) -- no shaping, no random-map bonus."""
    net = neat.nn.FeedForwardNetwork.create(genome, CONFIG)
    M.FixedMineral._index = 0
    M.FixedAsteroid._index = 0
    ship = M.Spaceship()
    minerals = [M.FixedMineral() for _ in range(M.NUM_MINERALS)]
    asteroids = [M.FixedAsteroid() for _ in range(M.NUM_ASTEROIDS)]
    t = 0
    while True:
        t += 1
        ac.apply_action(ship, net.activate(ac.get_inputs(ship, minerals, asteroids)))
        ship.mine(minerals)
        while len(minerals) < M.NUM_MINERALS:
            minerals.append(M.FixedMineral())
        for a in asteroids:
            a.move()
        collided = any(math.hypot(ship.x - a.x, ship.y - a.y) < ship.radius + a.radius
                       for a in asteroids)
        if collided or ship.fuel <= 0 or t >= M.MAX_STEPS:
            break
    return ship.minerals * 100 + t / 4.0


def collect():
    """Return (generations, graded_score_of_champion) recomputed from the checkpoints."""
    files = glob.glob("neat-checkpoint-*")
    files.sort(key=lambda f: int(re.search(r"(\d+)$", f).group(1)))

    gens, graded = [], []
    for f in files:
        gen = int(re.search(r"(\d+)$", f).group(1))
        pop = neat.Checkpointer.restore_checkpoint(f)
        scored = [g for g in pop.population.values() if g.fitness is not None]
        if not scored:
            continue
        champion = max(scored, key=lambda g: g.fitness)   # best genome that generation
        score = graded_score(champion)

        gens.append(gen)
        graded.append(score)
        print(f"gen {gen:>3}:  graded score = {score:>9.1f}")
    return gens, graded


def main():
    gens, graded = collect()
    if not gens:
        raise SystemExit("No checkpoints found -- run training first (python miner_neat2.py).")

    plt.figure(figsize=(9, 5.5))
    plt.plot(gens, graded, marker="o", linewidth=2, color="green",
             label="Best agent — graded score (minerals×100 + alive_time/4)")

    final = graded[-1]
    plt.annotate(f"final score {final:.0f}",
                 xy=(gens[-1], final), xytext=(gens[-1] - 30, final - 700),
                 fontsize=10, color="green",
                 arrowprops=dict(arrowstyle="->", color="green"))

    plt.title("Space Miner — score over generations")
    plt.xlabel("Generation")
    plt.ylabel("Game score  (minerals×100 + alive_time/4)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    out = "convergence.png"
    plt.savefig(out, dpi=150)
    print(f"\nSaved {out}  ({len(gens)} checkpoints, gens {gens[0]}–{gens[-1]}, final score {final:.0f})")


if __name__ == "__main__":
    main()
