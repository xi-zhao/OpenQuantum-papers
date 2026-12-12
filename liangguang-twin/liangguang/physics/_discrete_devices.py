"""Local optical isometries. A branch carries a Jones matrix and an output mode."""

from functools import lru_cache
from math import ceil, cos, radians, sin, sqrt
from typing import NamedTuple

import numpy as np
from scipy.special import jv

from liangguang.core.types import ComponentType as T
from liangguang.physics.engine import _WavePacket, reflect_dir
from liangguang.physics.hardware_specs import dove_fresnel_jones, mirror_fresnel_jones
from liangguang.physics.jones import hwp_matrix, state_vector
from liangguang.physics.optical_path import coherence_length_um


class Mode(NamedTuple):
    ell: int = 0
    p: int = 0
    t: int = 0
    f: int = 0


EYE = np.eye(2, dtype=complex)
POL = tuple(np.diag(v) for v in ((1, 0), (0, 1)))
L, R = state_vector("L"), state_vector("R")
CIRCULAR_FLIP = (np.outer(R, L.conj()), np.outer(L, R.conj()))


def phase(degrees):
    return np.exp(1j * radians(degrees))


def probability(value):
    if not 0 <= value <= 1:
        raise ValueError("Optical probabilities must lie in [0, 1]")
    return value


def integer(value, lower=None):
    if isinstance(value, bool) or int(value) != value or (lower is not None and value < lower):
        raise ValueError(f"Invalid discrete optical coordinate or order: {value}")
    return int(value)


def hologram(raw, target):
    if isinstance(raw, list):
        raw = {str(r["l"]): r.get("weight", [r.get("re", 0), r.get("im", 0)]) for r in raw}
    weights = {int(k): complex(*v) for k, v in raw.items()} if raw else {target: 1.0}
    norm = np.linalg.norm(list(weights.values()))
    if not np.isfinite(norm) or not norm:
        raise ValueError("Hologram amplitudes must have finite nonzero norm")
    return {k: v / norm for k, v in weights.items()}


@lru_cache(maxsize=128)
def rf_sidebands(depth, rf_phase):
    # The retained physical tail is far below double precision; out-of-band modes
    # retain their bin labels so different incident bins share the same reservoir.
    if not np.isfinite(depth):
        raise ValueError("RF modulation depth must be finite")
    extent = ceil(abs(depth) + 16 * (abs(depth) + 1) ** (1 / 3) + 12)
    return [(n, (1j * phase(rf_phase)) ** n * jv(n, depth)) for n in range(-extent, extent + 1)]


class Path(NamedTuple):
    """Carrier length and envelope delay relative to the nominal output bin."""

    geom_opl_um: float = 0.0
    material_opl_um: float = 0.0
    group_material_um: float = 0.0
    coherence_length_um: float = coherence_length_um(810, 30)
    coherence: float = 1.0
    mode_quality: float = 1.0
    has_dm: bool = False
    has_if: bool = False
    has_lens: bool = False
    waist_error: float = 0.35
    splitter_count: int = 0
    q_mm: complex | None = None


def scatter(engine, bench, comp, par, direction, z, mode, path):
    """Yield (channel, dx, dy, z, direction, output mode, Jones block, envelope)."""
    typ = comp.type
    dx, dy = direction.delta()

    def branch(out=mode, j=EYE, port="out", d=direction, height=z):
        return (port, *d.delta(), height, d, out, j, path)

    if typ == T.SMF and (mode.ell or mode.p):
        yield branch(port="rejected_dump")
        return
    if typ in (T.QPLATE, T.SLM, T.DOVE, T.OAM_SORTER, T.DELAY_LINE, T.EOM, T.PULSE_SHAPER, T.WDM):
        eta = probability(par["transmission"])
        if typ == T.SLM:
            eta *= probability(par["diffraction_efficiency"])
        if typ == T.DELAY_LINE:
            # These specify the same insertion loss in linear and dB units.
            if "loss_db" in comp.params and (
                "transmission" not in comp.params
                or (par["loss_db"] != 0.1 and par["transmission"] == 0.977)
            ):
                eta = probability(10 ** (-par["loss_db"] / 10))
        if typ == T.PULSE_SHAPER:
            db = par["spectral_attenuation_db"].get(str(mode.f), 0)
            eta *= probability(10 ** (-db / 10))
        if eta < 1 and typ != T.DOVE:
            yield branch(j=sqrt(1 - eta) * EYE, port="absorption_loss")
        amp = sqrt(eta)
        if typ == T.QPLATE:
            delta = radians(par["delta_deg"]) / 2
            shift = integer(2 * par["q"])
            yield branch(j=amp * cos(delta) * EYE)
            for sign, flip in zip((1, -1), CIRCULAR_FLIP):
                yield branch(
                    mode._replace(ell=mode.ell + sign * shift),
                    amp * 1j * sin(delta) * phase(sign * 2 * par["alpha0_deg"]) * flip,
                )
        elif typ == T.SLM:
            if par["mode"] in ("spp", "radial_p"):
                p = mode.p + (integer(par["delta_p"]) if par["mode"] == "radial_p" else 0)
                # Saturate at p=0. An environmental record distinguishes clipped
                # inputs from one another and from a coherent translation to p=0.
                yield branch(
                    mode._replace(ell=mode.ell + integer(par["delta_l"]), p=max(0, p)),
                    amp * EYE,
                    "out" if p >= 0 else "radial_underflow",
                )
            elif par["mode"] in ("superposition", "hologram"):
                w = hologram(par["superposition_weights"], integer(par["target_l"]))
                overlap = np.conj(w.get(mode.ell, 0))
                yield branch(mode._replace(ell=0), amp * overlap * EYE)
                for ell in w.keys() | {mode.ell}:
                    rem = (ell == mode.ell) - w.get(ell, 0) * overlap
                    yield branch(mode._replace(ell=ell), amp * rem * EYE, "rejected_dump")
            else:
                raise ValueError("Unknown SLM mode")
        elif typ == T.DOVE:
            spin = EYE if par["preserve_pol"] else hwp_matrix(par["angle_deg"])
            glass_mat = str(comp.params.get("glass_material", "ideal"))
            tir_override = comp.params.get("fresnel_tir_deg")
            ar_coated = bool(comp.params.get("ar_coated", True))
            if glass_mat != "ideal" or tir_override is not None:
                spin = (
                    dove_fresnel_jones(
                        par["angle_deg"],
                        glass_mat,
                        fresnel_tir_deg=float(tir_override) if tir_override is not None else None,
                        ar_coated=ar_coated,
                    )
                    @ spin
                )
            m_trans = amp * spin
            gram_d = m_trans.conj().T @ m_trans
            loss_d, vecs_d = np.linalg.eigh(EYE - gram_d)
            if float(np.max(loss_d)) > 1e-14:
                j_loss = (vecs_d * np.sqrt(np.maximum(0.0, loss_d))) @ vecs_d.conj().T
                yield branch(j=j_loss, port="absorption_loss")
            yield branch(
                mode._replace(ell=-mode.ell), phase(2 * mode.ell * par["angle_deg"]) * m_trans
            )
        elif typ in (T.OAM_SORTER, T.WDM):
            passed = mode.ell == par["pass_l"] if typ == T.OAM_SORTER else mode.f == par["pass_bin"]
            if typ == T.OAM_SORTER and str(mode.ell) in par["mode_map"]:
                port = par["mode_map"][str(mode.ell)]
                if port not in ("t", "r"):
                    raise ValueError("An OAM sorter map must address port t or r")
                passed = port == "t"
            xt = probability(par["crosstalk"])
            main, leak = sqrt(1 - xt), 1j * sqrt(xt)
            yield branch(j=amp * (main if passed else leak) * EYE)
            yield branch(
                j=amp * (leak if passed else main) * EYE, d=reflect_dir(direction, par["orientation"])
            )
        elif typ == T.DELAY_LINE:
            select = par["pol_selective"]
            delayed = EYE if select == "all" else POL[("H", "V").index(select)]
            yield branch(
                mode._replace(t=mode.t + integer(par["delay_bins"])),
                amp * phase(par["phase_deg"] + comp.hidden_params.get("delay_bias_deg", 0.0)) * delayed,
            )
            if select != "all":
                yield branch(j=amp * (EYE - delayed))
        elif typ == T.PULSE_SHAPER:
            yield branch(j=amp * phase(par["spectral_phases_deg"].get(str(mode.f), 0)) * EYE)
        elif par["mode"] == "time_phase":
            yield branch(j=amp * phase(par["bin_phases_deg"].get(str(mode.t), par["phase_deg"])) * EYE)
        elif par["mode"] == "time_pol":
            yield branch(j=amp * hwp_matrix(par["bin_angles_deg"].get(str(mode.t), par["angle_deg"])))
        elif par["mode"] == "rf_freq":
            h = integer(par["harmonic"], 1)
            depth = par["rf_mod_depth_rad"]
            k = integer(par["freq_cutoff"], 0)
            if abs(depth) > 2:
                k = max(k, h * ceil(2 * abs(depth) + 8))
            for n, coefficient in rf_sidebands(depth, par["rf_phase_deg"]):
                freq = mode.f + n * h
                yield branch(
                    mode._replace(f=freq),
                    amp * coefficient * EYE,
                    "out" if abs(freq) <= k else "truncated",
                )
        else:
            raise ValueError("Unknown EOM mode")
        return

    if typ in (T.HWP, T.QWP) and bench.graph_metadata.get("chromatic_waveplates"):
        spacing = bench.graph_metadata.get("freq_bin_spacing_nm", 0)
        wavelength = 810 + mode.f * spacing
        if wavelength <= 0:
            raise ValueError("Chromatic waveplate requires positive wavelengths")
        nominal = 180 if typ == T.HWP else 90
        comp = comp.model_copy(
            update={
                "params": comp.params
                | {
                    "retardance_err_deg": (nominal + par["retardance_err_deg"]) * 810 / wavelength
                    - nominal
                }
            }
        )
    packet_kwargs = {k: v for k, v in path._asdict().items() if k != "q_mm"}
    packet = _WavePacket(comp.x, comp.y, direction, "", EYE, **packet_kwargs)
    outputs = engine._step_packet(packet, comp, bench)
    gram = sum(out.transfer.conj().T @ out.transfer for out in outputs)
    loss, vectors = np.linalg.eigh(EYE - gram)
    if min(loss) < -1e-10:
        raise ValueError(f"{comp.id} has gain in a passive instrument")
    if max(loss) > 1e-14:
        yield branch(
            j=(vectors * np.sqrt(np.maximum(0, loss))) @ vectors.conj().T, port="absorption_loss"
        )
    for i, out in enumerate(outputs):
        j = out.transfer
        height = z
        outmode = mode
        if typ == T.BD:
            if i and par["walkoff_axis"] == "V":
                height += par["displacement_dir"]
                out.x, out.y = comp.x + dx, comp.y + dy
        if typ == T.MIRROR:
            height += integer(par["z_shift"])
            coating = str(comp.params.get("coating", "ideal"))
            fp_override = comp.params.get("fresnel_phase_deg")
            if coating != "ideal" or fp_override is not None:
                j = (
                    mirror_fresnel_jones(
                        coating,
                        fresnel_phase_deg=float(fp_override) if fp_override is not None else None,
                    )
                    @ j
                )
        if out.direction != direction and bench.graph_metadata.get("oam_reflection_parity", True):
            if par.get("flip_oam_on_reflect", True) and not par.get("preserve_oam_parity", False):
                outmode = mode._replace(ell=-mode.ell)
        port = "rejected_dump" if i and par.get("beam_dump_reflected") else "out"
        yield (
            port,
            out.x - comp.x,
            out.y - comp.y,
            height,
            out.direction,
            outmode,
            j,
            Path(*(getattr(out, k) for k in Path._fields if k != "q_mm"), q_mm=path.q_mm),
        )
