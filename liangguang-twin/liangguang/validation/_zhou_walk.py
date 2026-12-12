"""Zhou et al. PRL 134, 210201, Fig. S1 and Eqs. S1–S17.

Each crystal advances the local origin by one logical unit. The physical
rail number counts V displacements, so logical ±1 steps need only one BD.
"""

from math import atan2, degrees, sqrt

import numpy as np

from liangguang.core.types import BenchState
from liangguang.physics.jones import qwp_matrix
from liangguang.physics.multidof_presets import optic, source

# Sites in the paper's (vertical, horizontal) convention, before each shift.
COINS = [
    {(1, 1): 1, (-1, 1): 2, (1, -1): 2, (-1, -1): 1},
    {(2, 1): 3, (0, 1): 1, (-2, 1): 2, (2, -1): 2, (0, -1): 1, (-2, -1): 3},
    {(1, 1): 4, (-1, 1): 7, (1, -1): 6, (-1, -1): 5},
    {(1, 2): 2, (1, 0): 8, (-1, 0): 3, (-1, -2): 2},
    {(0, 2): 2, (2, 0): 2, (0, 0): 7, (-2, 0): 2, (0, -2): 2},
    {(1, 2): 2, (1, 0): 2, (-1, 0): 2, (-1, -2): 2},
    {(1, 1): 7, (-1, -1): 9},
    {(1, 2): 0, (1, 0): 0, (-1, 0): 0, (-1, -2): 0},
    {(0, 0): 7},
]
EXITS = {
    2: {(3, 1): 1, (-3, -1): 2},
    3: {(1, -2): 7, (-1, 2): 8},
    6: {(-1, 1): 3, (1, -1): 4},
    8: {(2, 2): 9, (-2, -2): 10},
    9: {(1, 0): 5, (-1, 0): 6},
}
THETA = degrees(atan2(1, sqrt(2))) / 2
ANGLES = (None, 0, 45, THETA, 75, 105, 22.5, 67.5, 90 - THETA, 22.5)


def zhou_walk(psi):
    """Prepare ψ⊗3 on z × y × polarization, then execute all nine steps."""
    a, b = psi
    angle = degrees(atan2(abs(b), abs(a))) / 2
    phase = np.angle(b, deg=True)
    cs = [
        source(0, 0, initial_coherence=1.0),
        optic("HWP", 1, 0, angle_deg=angle, transmission=1),
        optic("BD", 2, 0, walkoff_axis="V", transmission=1),
    ]
    # HWP prepares real amplitudes, then the path phase supplies arg(b).
    for z in range(2):
        cs.extend(
            [
                optic("HWP", 3, 0, z=z, angle_deg=angle + 45 * z, transmission=1),
                optic("BD", 4, 0, z=z, walkoff_axis="H", transmission=1),
            ]
        )
    q = degrees(atan2(2 * (a.conjugate() * b).real, abs(a) ** 2 - abs(b) ** 2)) / 2
    linear = qwp_matrix(q).conj().T @ psi
    h = degrees(atan2(abs(linear[1]), abs(linear[0]))) / 2
    if (linear[1] * linear[0].conjugate()).real < 0:
        h = -h
    for z, y in np.ndindex(2, 2):
        cs.extend(
            [
                optic("HWP", 5, y, z=z, angle_deg=h + 45 * y, transmission=1),
                optic("QWP", 6, y, z=z, angle_deg=q, transmission=1),
                optic("EOM", 7, y, z=z, mode="time_phase", phase_deg=(y + z) * phase, transmission=1),
            ]
        )
    nv = nh = 1
    for step, (axis, sites) in enumerate(zip("VVHVVHHVV", COINS), 1):
        col = 8 + 4 * (step - 1)
        for (v, u), coin in sites.items():
            z, y = (nv - v) // 2, (nh - u) // 2
            if coin:
                cs.append(optic("HWP", col, y, z=z, angle_deg=ANGLES[coin], transmission=1))
            if coin == 9:
                cs.append(optic("EOM", col + 1, y, z=z, mode="time_phase", phase_deg=-90, transmission=1))
            cs.append(optic("BD", col + 2, y, z=z, walkoff_axis=axis, transmission=1))
        nv += axis == "V"
        nh += axis == "H"
        for (v, u), i in EXITS.get(step, {}).items():
            cs.append(optic("APD", col + 3, (nh - u) // 2, z=(nv - v) // 2, id=f"M{i}"))
    return BenchState(width=46, height=6, components=cs)


def evaluate_walk(engine):
    axes = np.array([[1, 0], [0, 1], [1, 1], [1, -1], [1, 1j], [1, -1j]], complex)
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    golden = (1 + sqrt(5)) / 2
    errors = []
    fidelities = []
    for s, t in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        for k in range(3):
            x, y, z = np.roll([0, s, t * golden], k) / sqrt(1 + golden**2)
            psi = np.array([sqrt((1 + z) / 2), (x + 1j * y) / sqrt(2 * (1 + z))])
            r = engine.simulate(zhou_walk(psi), deterministic_counts=True)
            ports = {d.detector_id: d.exact_prob for d in r.apds}
            detected = np.array([ports[f"M{i}"] for i in range(1, 7)])
            overlaps = abs(axes.conj() @ psi) ** 2
            errors.append(max(abs(detected - 2 * overlaps**3 / 3)))
            fidelities.append(detected @ overlaps)
    return float(max(errors)), float(np.mean(fidelities))
