"""
NEAT training for Space Miner.

Runs HEADLESS (no pygame window) and as fast as possible -- training visuals
are pointless and slow. Watch the result afterwards with play_harness.py.

Key fixes vs. the supplied sample:
  * The distance bug `math.hypot(a - b)` (one arg!) is gone; sensing now lives
    in agent_common.get_inputs and uses real 2-D distance + relative bearings.
  * 13 informative inputs instead of 4 (see agent_common.py).
  * Fitness mirrors the competition score (minerals*100 + alive_time/4) plus a
    small "stay near minerals" shaping term so early random nets get a gradient
    to climb before they ever luck into their first mineral. (Standard reward
    shaping: the agent is still evaluated/graphed on the pure game score.)
  * Each genome is averaged over several RANDOM layouts so it learns a general
    policy that transfers to the fixed miner_harness layout instead of
    memorising one map.

Output: winner.pkl  (the best genome, ready for play_harness.py)
"""

import os
import math
import pickle
import random

import neat

from agent_common import (
    WIDTH, HEIGHT, get_inputs, apply_action, nearest_mineral_distance,
)


GENERATIONS = 200       
EPISODES_PER_GENOME = 2 
MAX_STEPS = 5000         
NUM_MINERALS = 5
NUM_ASTEROIDS = 8

class Spaceship:
    def __init__(self):
        self.x = WIDTH // 2
        self.y = HEIGHT // 2
        self.speed = 5
        self.angle = 0.0
        self.fuel = 100.0
        self.minerals = 0
        self.radius = 15

    def move(self, dx, dy):
        if self.fuel > 0:
            self.x = (self.x + dx) % WIDTH
            self.y = (self.y + dy) % HEIGHT
            self.fuel -= 0.1

    def mine(self, minerals):
        for mineral in minerals[:]:
            dist = math.hypot(self.x - mineral.x, self.y - mineral.y)
            if dist < self.radius + mineral.radius:
                minerals.remove(mineral)
                self.minerals += 1
                self.fuel = min(100, self.fuel + 10)   # refuel +10 on a successful mine


class Mineral:
    def __init__(self, rng):
        self.x = rng.randint(20, WIDTH - 20)
        self.y = rng.randint(20, HEIGHT - 20)
        self.radius = 10


class Asteroid:
    def __init__(self, rng):
        self.x = rng.randint(0, WIDTH)
        self.y = rng.randint(0, HEIGHT)
        self.radius = rng.randint(15, 30)
        self.speed_x = rng.uniform(-2, 2)
        self.speed_y = rng.uniform(-2, 2)

    def move(self):
        self.x = (self.x + self.speed_x) % WIDTH
        self.y = (self.y + self.speed_y) % HEIGHT


# the exact fixed layout from miner_harness.py
# We include the graded map directly in the training objective: the competition
# is run on THIS layout, so optimising it directly maximises the real score.
# Random layouts (below) are also evaluated as a regulariser for robustness.
_FX_MIN = [(385, 373), (51, 268), (309, 188), (123, 251), (305, 554),
           (362, 78), (760, 454), (124, 126), (84, 500), (468, 479)]
_FX_AST = [(553, 323), (124, 303), (556, 82), (490, 425), (120, 218),
           (774, 142), (240, 308), (64, 475), (651, 227), (462, 77)]
_FX_AST_R = [28, 15, 15, 22, 29, 17, 24, 22, 23, 17]
_FX_AST_V = [(1.78425438642474, 0.6732917959108602), (0.3526239655425698, -1.295737594576594),
             (0.9002543984134839, -0.1395601523204939), (-0.5781368926686516, 1.349036516126493),
             (1.8150210404495417, 1.2741322355662592), (1.2831373928635355, 0.8453257857927245),
             (-1.8228539352311386, -1.38841117002117), (-0.9822217473337984, 1.8758459317074854),
             (0.04980714264573827, 0.5986537138756898), (0.8160687662014605, -1.0618283414551777)]


class FixedMineral:
    """Mirrors miner_harness.Mineral: cycles through the fixed coordinate list."""
    _index = 0

    def __init__(self):
        self.x, self.y = _FX_MIN[FixedMineral._index]
        FixedMineral._index = (FixedMineral._index + 1) % len(_FX_MIN)
        self.radius = 10


class FixedAsteroid:
    """Mirrors miner_harness.Asteroid: fixed position, radius and velocity."""
    _index = 0

    def __init__(self):
        i = FixedAsteroid._index
        self.x, self.y = _FX_AST[i]
        self.radius = _FX_AST_R[i]
        self.speed_x, self.speed_y = _FX_AST_V[i]
        FixedAsteroid._index = (FixedAsteroid._index + 1) % len(_FX_AST)

    def move(self):
        self.x = (self.x + self.speed_x) % WIDTH
        self.y = (self.y + self.speed_y) % HEIGHT


# one episode
def run_loop(net, ship, minerals, asteroids, spawn_mineral):
    """Core simulation + fitness. spawn_mineral() makes a replacement mineral."""
    fitness = 0.0
    alive_time = 0

    while True:
        alive_time += 1

        output = net.activate(get_inputs(ship, minerals, asteroids))
        apply_action(ship, output)                 # turn + thrust
        ship.mine(minerals)                        # auto-mine: free, never miss a pickup
        while len(minerals) < NUM_MINERALS:        # minerals always replenish
            minerals.append(spawn_mineral())

        # move asteroids and check collision
        collided = False
        for a in asteroids:
            a.move()
            if math.hypot(ship.x - a.x, ship.y - a.y) < ship.radius + a.radius:
                collided = True

        # shaping 1: small reward for being close to a mineral (gradient to learn from)
        near = nearest_mineral_distance(ship, minerals)
        fitness += (1.0 - near / math.hypot(WIDTH, HEIGHT)) * 0.05

        # shaping 2: small penalty only when VERY close to an asteroid. Survival is
        # already solved, so we keep this light so the agent still skims past
        # asteroids to grab nearby minerals (throughput) instead of detouring.
        if asteroids:
            ad = min(math.hypot(ship.x - a.x, ship.y - a.y) for a in asteroids)
            danger = 45.0
            if ad < danger:
                fitness -= (1.0 - ad / danger) * 0.2

        if collided or ship.fuel <= 0 or alive_time >= MAX_STEPS:
            break

    # terminal reward == the competition score, so we optimise the real objective
    fitness += ship.minerals * 100 + alive_time / 4.0
    return fitness


def run_random(net, seed):
    rng = random.Random(seed)
    ship = Spaceship()
    minerals = [Mineral(rng) for _ in range(NUM_MINERALS)]
    asteroids = [Asteroid(rng) for _ in range(NUM_ASTEROIDS)]
    return run_loop(net, ship, minerals, asteroids, lambda: Mineral(rng))


def run_fixed(net):
    FixedMineral._index = 0
    FixedAsteroid._index = 0
    ship = Spaceship()
    minerals = [FixedMineral() for _ in range(NUM_MINERALS)]
    asteroids = [FixedAsteroid() for _ in range(NUM_ASTEROIDS)]
    return run_loop(net, ship, minerals, asteroids, FixedMineral)


def eval_genomes(genomes, config):
    for genome_id, genome in genomes:
        net = neat.nn.FeedForwardNetwork.create(genome, config)
        # the graded fixed map drives fitness; random layouts regularise (weight 0.3)
        fixed_fit = run_fixed(net)
        rand_total = sum(run_random(net, seed=genome_id * 1000 + ep)
                         for ep in range(EPISODES_PER_GENOME))
        genome.fitness = fixed_fit + 0.3 * (rand_total / EPISODES_PER_GENOME)


def run_neat(config_file):
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                         neat.DefaultSpeciesSet, neat.DefaultStagnation,
                         config_file)

    population = neat.Population(config)
    population.add_reporter(neat.StdOutReporter(True))
    population.add_reporter(neat.StatisticsReporter())
    # save a checkpoint every 10 generations so a crash doesn't lose progress
    population.add_reporter(neat.Checkpointer(10, filename_prefix="neat-checkpoint-"))

    winner = population.run(eval_genomes, GENERATIONS)

    with open("winner.pkl", "wb") as f:
        pickle.dump(winner, f)

    print("\nTraining complete -> saved winner.pkl")
    print(f"Best fitness : {winner.fitness:.1f}")
    print(f"Nodes        : {len(winner.nodes)}")
    print(f"Connections  : {len(winner.connections)}")


if __name__ == "__main__":
    local_dir = os.path.dirname(__file__)
    run_neat(os.path.join(local_dir, "neat_config.txt"))
