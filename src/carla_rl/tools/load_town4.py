"""
tools/load_town4.py

Forces CARLA to load Town04 (non-Opt version) so the renderer window
actually shows the correct map visually.

Run this BEFORE rl/eval_braking.py whenever you want to watch training.

Usage:
    python -m carla_rl.tools.load_town4
    python -m carla_rl.rl.eval_braking
"""

import sys
import os

from carla_rl.paths import CARLA_ROOT  # noqa: E402
for p in [os.path.join(CARLA_ROOT, "PythonAPI"),
          os.path.join(CARLA_ROOT, "PythonAPI", "carla")]:
    if p not in sys.path:
        sys.path.append(p)

import carla

client = carla.Client("localhost", 2000)
client.set_timeout(60.0)

print("Loading Town04 (this takes ~30 seconds)...")
client.load_world("Town04")
world = client.get_world()
print(f"Done. Current map: {world.get_map().name}")
print("You can now run: python -m carla_rl.rl.eval_braking")
