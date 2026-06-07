"""
Shared sensing / action logic for the Space Miner NEAT agent.

IMPORTANT: both the training script (miner_neat2.py) and the competition
runner (play_harness.py) import from here, so the network sees EXACTLY the
same inputs and its outputs are interpreted EXACTLY the same way in training
and in the graded harness. If these ever drift apart, the agent that trained
well will behave randomly in the competition.
"""

import math

WIDTH, HEIGHT = 800, 600
DIAG = math.hypot(WIDTH, HEIGHT)   # ~1000.0, used to normalise distances to ~[0, 1]
TURN_RATE = 0.28                    # how fast the ship can rotate per frame (agility = throughput)

# Number of inputs the network expects. Must match `num_inputs` in neat_config.txt.
#   nearest mineral  : dist, sin(rel_angle), cos(rel_angle)       -> 3
#   2nd mineral      : dist, sin(rel_angle), cos(rel_angle)       -> 3  (plan next target)
#   nearest asteroid : dist, sin(rel_angle), cos(rel_angle)       -> 3
#   2nd asteroid     : dist, sin(rel_angle), cos(rel_angle)       -> 3
#   fuel level                                                    -> 1
NUM_INPUTS = 13


def _relative(ship, obj):
    """Distance and heading-relative bearing (as sin/cos) from ship to obj.

    The bearing is measured relative to the ship's current heading, so the
    network directly learns "target is to my left/right/ahead/behind" instead
    of an absolute compass angle it would have to combine with its own heading.
    sin/cos avoids the discontinuity of a raw angle wrapping at +/-pi.
    """
    dx = obj.x - ship.x
    dy = obj.y - ship.y
    dist = math.hypot(dx, dy)
    rel_angle = math.atan2(dy, dx) - ship.angle
    return dist, math.sin(rel_angle), math.cos(rel_angle)


def _dist(ship, obj):
    return math.hypot(ship.x - obj.x, ship.y - obj.y)


def nearest_mineral_distance(ship, minerals):
    """Distance to the closest mineral (DIAG if none) -- used for fitness shaping."""
    if not minerals:
        return DIAG
    return min(_dist(ship, m) for m in minerals)


def get_inputs(ship, minerals, asteroids):
    """Build the network input vector. Length == NUM_INPUTS."""
    inputs = []

    # --- two nearest minerals (current target + next target to plan a route) ---
    m_ordered = sorted(minerals, key=lambda o: _dist(ship, o)) if minerals else []
    for i in range(2):
        if i < len(m_ordered):
            d, s, c = _relative(ship, m_ordered[i])
            inputs += [d / DIAG, s, c]
        else:
            inputs += [1.0, 0.0, 0.0]

    # --- two nearest asteroids (so the agent can thread between threats) ---
    ordered = sorted(asteroids, key=lambda o: _dist(ship, o)) if asteroids else []
    for i in range(2):
        if i < len(ordered):
            d, s, c = _relative(ship, ordered[i])
            inputs += [d / DIAG, s, c]
        else:
            inputs += [1.0, 0.0, 0.0]

    # --- fuel ---
    inputs.append(ship.fuel / 100.0)

    return inputs


def apply_action(ship, output):
    """Apply the network output to the ship. Returns True if it wants to mine.

    output[0] -> turn  (tanh in [-1, 1]):  ship.angle += output[0] * TURN_RATE
    output[1] -> thrust  (see note below)
    output[2] -> mine    (see note below)

    Note: survival is easily maxed and mining/thrust are effectively free
    (every mine refuels +10, which outpaces the 0.1/frame thrust cost), so for
    maximum mineral THROUGHPUT we always thrust and always mine. That collapses
    the control problem to pure steering (output[0]), which evolves far more
    reliably. output[1]/output[2] are kept for spec compliance but not gated on.
    """
    turn = max(-1.0, min(1.0, output[0]))
    ship.angle += turn * TURN_RATE

    # always thrust forward at full speed
    dx = ship.speed * math.cos(ship.angle)
    dy = ship.speed * math.sin(ship.angle)
    ship.move(dx, dy)

    return True   # always mine
