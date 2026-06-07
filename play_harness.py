"""
Run the trained NEAT agent in the FIXED competition environment.

Imports the graded classes from miner_harness (fixed asteroid/mineral layout),
loads winner.pkl, and plays with the SAME sensing/action code used in training
(agent_common). Shows score + alive_time on screen and applies the competition
rules: alive_time capped at 5000, minerals replenish, +10 fuel per mine.

Final score == alive_time / 4 + minerals * 100   (computed at episode end).

Usage:
    python play_harness.py            # play once, watch it
    python play_harness.py 5          # play 5 times, print individual + average
"""

import os
import sys
import math
import pickle

import pygame
import neat

# Graded classes + the shared pygame screen, exactly as the harness defines them.
from miner_harness import Spaceship, Mineral, Asteroid, screen, clock, WIDTH, HEIGHT
from agent_common import get_inputs, apply_action
 
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

MAX_STEPS = 5000
NUM_MINERALS = 5
NUM_ASTEROIDS = 8


def load_net():
    local_dir = os.path.dirname(__file__)
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                         neat.DefaultSpeciesSet, neat.DefaultStagnation,
                         os.path.join(local_dir, "neat_config.txt"))
    with open(os.path.join(local_dir, "winner.pkl"), "rb") as f:
        genome = pickle.load(f)
    return neat.nn.FeedForwardNetwork.create(genome, config)


def play_once(net, render=True):
    # reset the harness's fixed-coordinate cyclers so every run is identical
    Mineral._index = 0
    Asteroid._index = 0

    ship = Spaceship()
    minerals = [Mineral() for _ in range(NUM_MINERALS)]
    asteroids = [Asteroid() for _ in range(NUM_ASTEROIDS)]

    font = pygame.font.SysFont(None, 36)
    alive_time = 0
    running = True

    while running:
        alive_time += 1

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        output = net.activate(get_inputs(ship, minerals, asteroids))
        apply_action(ship, output)                 # turn + thrust
        ship.mine(minerals)                        # auto-mine: free, never miss a pickup
        while len(minerals) < NUM_MINERALS:        # replenish
            minerals.append(Mineral())

        collided = False
        for a in asteroids:
            a.move()
            if math.hypot(ship.x - a.x, ship.y - a.y) < ship.radius + a.radius:
                collided = True

        score = alive_time / 4.0 + ship.minerals * 100

        if render:
            screen.fill(BLACK)
            for m in minerals:
                m.draw()
            for a in asteroids:
                a.draw()
            ship.draw()
            hud = [
                f"Score: {score:.1f}",
                f"Alive: {alive_time}",
                f"Minerals: {ship.minerals}",
                f"Fuel: {ship.fuel:.1f}",
            ]
            for i, line in enumerate(hud):
                screen.blit(font.render(line, True, WHITE), (10, 10 + i * 35))
            pygame.display.flip()
            clock.tick(60)

        if collided or ship.fuel <= 0 or alive_time >= MAX_STEPS:
            if alive_time >= MAX_STEPS:
                reason = "Reached max time (5000)"
            elif ship.fuel <= 0:
                reason = "Out of fuel"
            else:
                reason = "Hit an asteroid"
            running = False

    if render:
        game_over_screen(alive_time, ship.minerals, score, reason)

    return alive_time, ship.minerals, score


def game_over_screen(alive_time, minerals, score, reason):
    """Freeze on a 'Game Over' summary until a key is pressed / window closed."""
    big = pygame.font.SysFont(None, 72)
    mid = pygame.font.SysFont(None, 44)
    small = pygame.font.SysFont(None, 30)

    lines = [
        (big,  "GAME OVER", (255, 80, 80)),
        (mid,  reason, WHITE),
        (mid,  f"Alive time : {alive_time}", WHITE),
        (mid,  f"Minerals   : {minerals}", (255, 255, 0)),
        (mid,  f"SCORE : {score:.1f}", (0, 255, 120)),
        (small, "Press any key or close the window to exit", (180, 180, 180)),
    ]

    waiting = True
    while waiting:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or event.type == pygame.KEYDOWN:
                waiting = False

        screen.fill(BLACK)
        # vertically centre the block of text
        total_h = sum(f.get_height() + 18 for f, _, _ in lines)
        y = (HEIGHT - total_h) // 2
        for f, text, color in lines:
            surf = f.render(text, True, color)
            screen.blit(surf, ((WIDTH - surf.get_width()) // 2, y))
            y += f.get_height() + 18

        pygame.display.flip()
        clock.tick(30)


def main():
    episodes = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    net = load_net()

    scores = []
    for ep in range(episodes):
        alive_time, minerals, score = play_once(net, render=True)
        scores.append(score)
        print(f"Episode {ep + 1}: alive_time={alive_time}  minerals={minerals}  "
              f"score={score:.1f}")
 
    if scores:
        print(f"\nIndividual scores: {[round(s, 1) for s in scores]}")
        print(f"Average score    : {sum(scores) / len(scores):.1f}")

    pygame.quit()


if __name__ == "__main__":
    main()
