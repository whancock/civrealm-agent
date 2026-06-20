"""
Run the GTPyhop adapter on a small world expressed in OUR fact vocabulary.

    python experiments/gtpyhop/demo.py

It builds a handful of ground facts (the same tuples
agent.oracle.populate_dynamic emits), translates them into a GTPyhop State,
and asks the planner for two tasks — irrigating a tile and founding a city —
printing the input state and the returned action sequence each time.
"""
from __future__ import annotations

import os
import sys

# Make this folder importable (representation, domain) without installing it.
sys.path.insert(0, os.path.dirname(__file__))

import gtpyhop

import domain  # noqa: F401  (registers actions/methods on import)
from representation import state_from_facts, describe


# --- a small world, in our resolver ground-fact vocabulary ------------------
# A settler (104) and a worker (118) near a coast.  (54,29) is grassland with
# a river — irrigable.  (55,29) is grassland on the coast — foundable.
FACTS = [
    ("terrainOf", (53, 29), "Ocean"),
    ("terrainOf", (54, 29), "Grassland"),
    ("terrainOf", (55, 29), "Grassland"),
    ("terrainOf", (56, 29), "Plains"),
    ("terrainOf", (54, 30), "Grassland"),
    ("terrainOf", (55, 30), "Hills"),
    ("hasExtra",  (54, 30), "River"),     # makes (54,29)/(55,29) water-accessible
    ("unitAt", 104, (56, 29)),            # settler, a couple tiles inland
    ("unitAt", 118, (55, 30)),            # worker, adjacent to irrigable land
]


def run(task):
    state = state_from_facts("demo", FACTS)
    print("=" * 64)
    print("INPUT (our facts -> GTPyhop State)")
    print(describe(state))
    print(f"\nTASK:  {task}")
    gtpyhop.verbose = 0
    plan = gtpyhop.find_plan(state, [task])
    print(f"\nOUTPUT (plan):  {plan}")
    print()
    return plan


if __name__ == "__main__":
    gtpyhop.current_domain = domain.domain
    run(("achieve_irrigation", 118))
    run(("found_city", 104))
