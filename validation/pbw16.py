"""The 16-protocol library of Section 4.2 (PB-W16, shared maps) written with the protocolucb API.

Protocol p_ij = C o B_j o A_i (i = 1, 2; j = 1..8) on the 64-point warped grid of the paper. In the paper's code the
two first-stage types are called A and B and the eight second-stage types C1..C8, and the terminal type R; the
protocols are ordered first-stage-major, (A, C1), ..., (A, C8), (B, C1), ..., (B, C8). Hyperparameters are the
precommitted ones of the paper (amplitude 0.7; lengthscales 1.0, 0.5, 0.5).
"""
import json
from pathlib import Path

import numpy as np

from protocolucb import Node, OperationType, Protocol, ProtocolLibrary

ROOT = Path(__file__).resolve().parents[1]
GRID_JSON = ROOT / "results" / "u10_gpn_ucb_initial_design" / "u10_gpn_ucb_initial_design.json"
L1, L2 = ("A", "B"), tuple(f"C{j}" for j in range(1, 9))


def warped_grid() -> np.ndarray:
    return np.asarray(json.loads(GRID_JSON.read_text())["teacher"]["warped_x"], dtype=np.float64)


def pbw16_library(warped_x: np.ndarray | None = None) -> ProtocolLibrary:
    x = warped_grid() if warped_x is None else warped_x
    types = [OperationType(t, 0.7, 1.0) for t in L1] + [OperationType(t, 0.7, 0.5) for t in L2] + [OperationType("R", 0.7, 0.5)]
    protocols = [
        Protocol(f"{a}-{c}", [Node("first", a, conditions=("x",)), Node("second", c, parents=("first",)),
                              Node("terminal", "R", parents=("second",))], "terminal", {"x": x})
        for a in L1 for c in L2
    ]
    return ProtocolLibrary(protocols, types)
