"""Input coefficient matrices and reduced-state entanglement of the discrete photon source."""

from collections import defaultdict
from itertools import product
from math import exp, radians

import numpy as np

from liangguang.physics._discrete_devices import Mode, integer, phase
from liangguang.physics.jones import concurrence_two_qubit, state_vector


def _source_modes(p, paired):
    """Normalized modal coefficient matrix, factored separately from spin."""
    ell, radial = integer(p["initial_l"]), integer(p["initial_p"], 0)
    t, f = integer(p["initial_time_bin"]), integer(p["initial_freq_bin"])
    d = integer(p["oam_entangled_d"], 1)
    state = p["oam_state"]
    if state in ("bell_psi_plus", "bell_psi_minus", "entangled", "anticorrelated") and d == 1:
        d = 2
    if state not in (
        "single",
        "bell_psi_plus",
        "bell_psi_minus",
        "entangled",
        "anticorrelated",
        "maximally_entangled",
    ):
        raise ValueError(f"Unknown OAM source state {state}")
    if "bell_" in state and d != 2:
        raise ValueError("An OAM Bell pair requires dimension two")
    pump = integer(p["oam_pump_l"])
    oam = [(ell, pump - ell, 1)]
    if d > 1:
        labels = [i - d // 2 + (d % 2 == 0 and i >= d // 2) for i in range(d)]
        oam = [
            (ell + k, pump - ell - k, -1 if i and state == "bell_psi_minus" else 1)
            for i, k in enumerate(labels)
        ]
    time = [(t, t, 1)]
    if p["time_bin_state"] != "single":
        if p["time_bin_state"] not in ("early_late_plus", "early_late_minus", "franson_pair"):
            raise ValueError("Unknown time-bin source state")
        sign = -1 if p["time_bin_state"] == "early_late_minus" else 1
        time.append((t + 1, t + 1, sign * phase(p["time_bin_phase_deg"])))
    freq = [(f, f, 1)]
    kind = p["freq_bin_state"]
    if kind == "bell_psi_plus":
        freq = [(f, f + 1, 1), (f + 1, f, phase(p["freq_bin_phase_deg"]))]
    elif kind == "bell_phi_plus":
        freq.append((f + 1, f + 1, phase(p["freq_bin_phase_deg"])))
    elif kind == "comb":
        freq = [
            (f + k, f + k, phase(k * p["freq_bin_phase_deg"])) for k in range(integer(p["freq_comb_d"], 1))
        ]
    elif kind != "single":
        raise ValueError("Unknown frequency-bin source state")
    terms = [
        (Mode(ell, radial, a, n), Mode(j, radial, b, m) if paired else None, x * y * z)
        for (ell, j, x), (a, b, y), (n, m, z) in product(oam, time, freq)
    ]
    left, right = [sorted({v[k] for v in terms}) for k in (0, 1)]
    aidx, bidx = ({v: i for i, v in enumerate(ls)} for ls in (left, right))
    coeff = np.zeros((len(left), len(right)), complex)
    for a, b, amp in terms:
        coeff[aidx[a], bidx[b]] += amp
    return (left, right), coeff / np.linalg.norm(coeff)


def _specified_state(p, paired):
    """Build an arbitrary coherent source or a classical ensemble of such sources.

    input_terms entries carry signal (and idler for pairs) dictionaries with
    pol, l, p, t, f and a complex amplitude [real, imaginary]. input_ensemble
    entries carry a positive weight and a list of coherent terms.
    """
    if "input_terms" in p and "input_ensemble" in p:
        raise ValueError("Specify either input_terms or input_ensemble")
    raw = p.get("input_ensemble", [{"weight": 1.0, "terms": p.get("input_terms", [])}])
    sets = [set(), set()]
    components = []
    for mixture in raw:
        weight = float(mixture["weight"])
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError("An ensemble probability must be positive and finite")
        terms = []
        for term in mixture["terms"]:
            individual = []
            for k, arm in enumerate(("signal", "idler") if paired else ("signal",)):
                ket = term[arm]
                label = ket.get("pol", "H")
                if label not in ("H", "V", "D", "A", "L", "R"):
                    raise ValueError(f"Unknown source polarization {label}")
                mode = Mode(
                    integer(ket.get("l", 0)),
                    integer(ket.get("p", 0), 0),
                    integer(ket.get("t", 0)),
                    integer(ket.get("f", 0)),
                )
                sets[k].add(mode)
                individual.append((mode, state_vector(label)))
            amplitude = term.get("amplitude", [1, 0])
            terms.append((complex(*amplitude), individual))
        components.append((weight, terms))
    basis = [sorted(group) for group in sets]
    indices = [{m: i for i, m in enumerate(group)} for group in basis]
    ensemble = []
    for weight, terms in components:
        a = np.zeros((2 * len(basis[0]), 2 * len(basis[1]) if paired else 1), complex)
        for amplitude, individual in terms:
            mode, ket = individual[0]
            i = 2 * indices[0][mode]
            if paired:
                partner, other = individual[1]
                j = 2 * indices[1][partner]
                a[i : i + 2, j : j + 2] += amplitude * np.outer(ket, other)
            else:
                a[i : i + 2, 0] += amplitude * ket
        norm = np.linalg.norm(a)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("Each source vector needs nonzero finite norm")
        ensemble.append((weight, a / norm))
    total = sum(w for w, _ in ensemble)
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Expected a nonempty source ensemble")
    return basis, [(w / total, a) for w, a in ensemble]


def _source_entanglement(basis, ensemble):
    """Negativity of each reduced two-arm state after tracing spectator DOFs."""
    rows = [[(spin, *m) for m in modes for spin in (0, 1)] for modes in basis]
    metrics = {}
    for axis, name in enumerate(("pol", "oam", "radial", "time", "freq")):
        labels = [sorted({r[axis] for r in arm}) for arm in rows]
        na, nb = map(len, labels)
        if min(na, nb) == 1:
            metrics[name] = 0.0
            continue
        # Group state amplitudes by the traced-out coordinates before contracting.
        reduced = np.zeros((na * nb, na * nb), complex)
        for weight, state in ensemble:
            vectors = defaultdict(lambda: np.zeros(na * nb, complex))
            for i, j in zip(*np.nonzero(state)):
                a, b = rows[0][i], rows[1][j]
                k = labels[0].index(a[axis]) * nb + labels[1].index(b[axis])
                vectors[a[:axis] + a[axis + 1 :], b[:axis] + b[axis + 1 :]][k] += state[i, j]
            for v in vectors.values():
                reduced += weight * np.outer(v, v.conj())
        pt = reduced.reshape(na, nb, na, nb).transpose(0, 3, 2, 1).reshape(na * nb, na * nb)
        metrics[name] = max(0.0, float(-np.minimum(np.linalg.eigvalsh(pt), 0).sum()))
    return metrics


def prepare_input(engine, src, p, paired):
    metrics = {}
    if "input_terms" in p or "input_ensemble" in p:
        basis, ensemble = _specified_state(p, paired)
    else:
        basis, coeff = _source_modes(p, paired)
        delta = p["crystal_temp_c"] - p["target_temp_c"] - src.hidden_params.get("temp_offset_c", 0)
        visibility = exp(-0.5 * (delta / 2.2) ** 2)
        phi = radians(38 * delta + src.hidden_params.get("phase_fault_deg", 0))
        if paired and "werner_visibility" not in src.hidden_params:
            src = src.model_copy(
                update={
                    "hidden_params": src.hidden_params
                    | {"werner_visibility": p.get("werner_visibility", 1.0)}
                }
            )
        pol = (engine._build_two_photon_input_rho if paired else engine._build_single_input_rho)(
            src, visibility, phi
        )
        eigenvalues, vectors = np.linalg.eigh(pol)
        ensemble = [
            (w, np.kron(coeff, v.reshape(2, 2 if paired else 1)))
            for w, v in zip(eigenvalues, vectors.T)
            if w > 1e-15
        ]
        if paired:
            metrics["source_modal_schmidt_rank"] = int(np.linalg.matrix_rank(coeff))
            metrics["source_pol_concurrence"] = concurrence_two_qubit(pol)
    if paired:
        if "input_terms" in p or "input_ensemble" in p:
            negativities = _source_entanglement(basis, ensemble)
        else:
            # The catalog source is a tensor product of spin and independent
            # maximally entangled modal pairs. Avoid a d²-by-d² partial transpose.
            eigen = np.linalg.eigvalsh(pol.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4))
            negativities = {"pol": max(0.0, float(-np.minimum(eigen, 0).sum()))}
            for i, key in enumerate(("oam", "radial", "time", "freq")):
                negativities[key] = (len({m[i] for m in basis[0]}) - 1) / 2
        metrics["source_negativity"] = negativities
        metrics["hyperentangled_dofs"] = [k for k, v in negativities.items() if v > 1e-12]
    return basis, ensemble, metrics
