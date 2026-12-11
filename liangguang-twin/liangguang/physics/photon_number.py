"""Pulse-resolved Fock statistics. Finite tables retain the omitted tail mass."""

from math import exp, expm1, sqrt, tanh

import numpy as np
from scipy.stats import binom, poisson

from .bench_network import integer, number


def pnrd_povm(n_max, eta):
    """Diagonal entries indexed by measured k (rows), incident n (columns)."""
    n = np.arange(integer(n_max, 0, 4096) + 1)
    return binom.pmf(n[:, None], n, number(eta, 0, 1))


def detector_statistics(kind, strength, eta=1.0, n_max=12):
    """Single-arm marginal including propagation loss and quantum efficiency."""
    eta = number(eta, 0, 1)
    k = np.arange(integer(n_max, 0, 4096) + 1)
    if kind == "wcs":
        mean = number(strength, 0) * eta
        probs = poisson.pmf(k, mean)
        click, tail = -expm1(-mean), poisson.sf(k[-1], mean)
    elif kind == "tmsv":
        p = number(strength, 0, 1)
        if p == 1:
            raise ValueError("TMSV pair parameter must be below one")
        mean = p * eta / (1 - p)
        click = mean / (1 + mean)
        probs, tail = click**k / (1 + mean), click ** len(k)
    elif kind == "fock":
        n = integer(strength, 0, 4096)
        probs = binom.pmf(k, n, eta)
        mean, click, tail = n * eta, binom.sf(0, n, eta), binom.sf(k[-1], n, eta)
    else:
        raise ValueError(f"Unknown number source {kind}")
    return dict(
        mean_photons=float(mean),
        threshold_click=float(click),
        tail_probability=float(tail),
        photon_number_probs={int(i): float(v) for i, v in zip(k, probs)},
    )


def analyze_decoy_state_wcs(mu, nu, eta, vacuum_yield=0.0, misalignment=0.0):
    """Asymptotic vacuum + weak decoy bound, random background-only clicks."""
    mu, nu = number(mu, 0), number(nu, 0)
    if not 0 < nu < mu:
        raise ValueError("Expected 0 < nu < mu")
    eta, y0, e = (
        number(eta, 0, 1),
        number(vacuum_yield, 0, 1),
        number(misalignment, 0, 1),
    )
    s, d = [-expm1(-eta * m) for m in (mu, nu)]
    q, v = [y0 + (1 - y0) * x for x in (s, d)]
    ratio = (nu / mu) ** 2
    bound = (
        mu / (mu * nu - nu**2) * (v * exp(nu) - ratio * q * exp(mu) - (1 - ratio) * y0)
    )
    return dict(
        Q_mu=q,
        Q_nu=v,
        Q_0=y0,
        Y1_lower=max(0.0, bound),
        E_mu=(e * s + 0.5 * y0 * (1 - s)) / q if q else None,
    )


def spdc_visibility(p, eta_a=1.0, eta_b=1.0):
    """Two independent, orthogonally polarized TMSVs and threshold analyzers."""
    p, a, b = number(p, 0, 1), number(eta_a, 0, 1), number(eta_b, 0, 1)
    if p >= 1:
        raise ValueError("Expected p < 1")
    # Cancel common factors in joint and accidental click rates at weak pump.
    den = 1 - p * (1 - a) * (1 - b)
    ratio = p * den / (1 - p * p * (1 - a) * (1 - b))
    visibility = (1 - ratio) / (1 + ratio)
    if not a * b * p:
        return dict(visibility=None, chsh=None, threshold_chsh=None)
    # The visibility-scaled CHSH factor assumes a sinusoidal fringe. Threshold
    # coincidences of four Gaussian modes need not be sinusoidal at high pump.
    mean = p / (1 - p)
    den = (1 + a * mean) * (1 + b * mean)
    accidental = a * b * mean**2 / den

    def joint(overlap):
        corr = a * b * mean * (1 + mean) * overlap
        return accidental + corr / (den * (den - corr))

    aligned = (1 + 1 / sqrt(2)) / 2
    high, low = joint(aligned), joint(1 - aligned)
    return dict(
        visibility=visibility,
        chsh=2 * sqrt(2) * visibility,
        threshold_chsh=4 * (high - low) / (high + low),
        parallel_coincidence=joint(1),
        crossed_coincidence=accidental,
    )


def tmsv_coincidence(p, a, b):
    """Per-pulse joint threshold probability on separate arms after thinning."""
    # Sum (1-p) p^n [1-(1-a)^n] [1-(1-b)^n] without subtractive cancellation.
    x, y = 1 - a, 1 - b
    return (
        p * a * b * (1 - p * p * x * y) / ((1 - p * x) * (1 - p * y) * (1 - p * x * y))
    )


def collected_tmsv(p, effect, n_max):
    """Total counts in an arbitrary set of output modes of a passive TMSV bench.

    The 2x2 Gram matrix of collected signal/idler amplitudes specifies all
    losses and overlap. Compressing its output space by a passive rotation
    leaves total photon number invariant. G(z) is the vacuum probability
    after a further attenuation of 1-z.
    """
    gains, axes = np.linalg.eigh(effect)
    if min(gains) < -1e-10 or max(gains) > 1 + 1e-10:
        raise ValueError("Collected TMSV transfer must be a contraction")
    transfer = np.diag(np.sqrt(np.clip(gains, 0, 1))) @ axes.conj().T
    # Grouped x1,x2,p1,p2 ordering.
    transfer = np.block(
        [[transfer.real, -transfer.imag], [transfer.imag, transfer.real]]
    )
    mean = p / (1 - p)
    cross = sqrt(mean * (1 + mean))
    block = np.array([[mean, cross], [cross, mean]])
    noise = np.zeros((4, 4))
    noise[:2, :2] = block
    noise[2:, 2:] = block * np.array([[1, -1], [-1, 1]])
    eig = np.linalg.eigvalsh(transfer @ noise @ transfer.T)
    log_p0 = -np.log1p(eig).sum() / 2
    # Coefficients of G(z)=P0 / sqrt(prod_i(1-z*t_i)).
    t = eig / (1 + eig)
    probs = np.zeros(integer(n_max, 0, 4096) + 1)
    probs[0] = np.exp(log_p0)
    powers = t.copy()
    traces = np.empty(len(probs))
    for k in range(1, len(probs)):
        traces[k - 1] = powers.sum()
        probs[k] = np.dot(traces[:k], probs[:k][::-1]) / (2 * k)
        powers *= t
    return dict(
        mean_photons=float(mean * np.clip(gains, 0, 1).sum()),
        threshold_click=max(0.0, float(-np.expm1(log_p0))),
        tail_probability=max(0.0, float(1 - probs.sum())),
        photon_number_probs={k: max(0.0, float(v)) for k, v in enumerate(probs)},
    )


def source_statistics(params):
    kind = params["source_kind"]
    n_max = params.get("n_max", 12)
    heralded = visibility = None
    if kind == "tmsv":
        strength = params.get("p", tanh(number(params.get("r", 0.3), 0)) ** 2)
        # Threshold conditioning weights each n by 1-(1-eta_i)^n.
        p = number(strength, 0, 1)
        i = number(params.get("eta_i", 1), 0, 1)
        b = 1 - i
        u, v = 1 - p, 1 - p * b
        # The conditional distribution is one plus two independent geometrics
        # with means p/u and p*b/v.
        if p * i and u:
            m, n = p / u, p * b / v
            heralded = (2 * (m + n + m * m + n * n + m * n)) / (1 + m + n) ** 2
        visibility = spdc_visibility(p, params.get("eta_a", 1), params.get("eta_b", 1))
        g2 = 2.0
    elif kind == "fock":
        strength = integer(params.get("fock_photons", 1), 0, 4096)
        g2 = 1 - 1 / strength if strength else None
    else:
        strength, g2 = params.get("mu", 0.1), 1.0
    stats = detector_statistics(kind, strength, 1, n_max)
    return dict(
        source_kind=kind,
        strength=strength,
        distribution=stats,
        g2_zero=g2,
        g2_heralded=heralded,
        multipair_chsh_factor=visibility and visibility["visibility"],
        polarization_spdc=visibility,
        pnrd_vs_threshold={},
    )
