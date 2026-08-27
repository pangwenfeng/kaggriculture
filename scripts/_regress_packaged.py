# -*- coding: utf-8 -*-
"""Robustness regression: packaged top-level main.py vs reference agents.

Each game runs in a FRESH subprocess because mixing the packaged single
file with the agent package in one process produces bogus interference.

Usage: python scripts/_regress_packaged.py
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYTHON = sys.executable

GAME_SRC = '''
import contextlib, io, sys
sys.path.insert(0, {root!r})
from kaggle_environments import make
import main as packaged
opp = {opp!r}
if opp == "melon_rush":
    from agent.strategies import make_loop_agent
    opp_agent = make_loop_agent("MELON")
else:
    opp_agent = opp
with contextlib.redirect_stdout(io.StringIO()), \\
        contextlib.redirect_stderr(io.StringIO()):
    env = make("kaggriculture", debug=False)
    env.run([packaged.agent, opp_agent])
final = env.steps[-1]
print("RESULT", final[0].reward, final[1].reward, final[0].status)
'''

# NOTE: the subprocess imports agent.strategies (for melon_rush) AND the
# packaged main -- to keep the packaged file isolated, melon games use a
# subprocess that imports strategies first, then main.
MATCHUPS = [("starter", 5), ("melon_rush", 3)]

for name, games in MATCHUPS:
    ours, theirs = [], []
    for i in range(games):
        src = GAME_SRC.format(root=ROOT, opp=name)
        out = subprocess.run([PYTHON, "-c", src], capture_output=True,
                             text=True)
        line = [l for l in out.stdout.splitlines()
                if l.startswith("RESULT")][-1]
        _, r0, r1, st = line.split()
        r0, r1 = float(r0), float(r1)
        ours.append(r0)
        theirs.append(r1)
        print(f"packaged vs {name} game {i + 1}: {r0:.0f} / {r1:.0f} {st}")
    wins = sum(1 for a, b in zip(ours, theirs) if a > b)
    print(f"  avg={sum(ours) / len(ours):.0f} min={min(ours):.0f} "
          f"wins={wins}/{games}")
