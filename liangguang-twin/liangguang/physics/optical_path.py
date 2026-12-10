"""Nominal 810 nm optical paths. Lengths in millimeters unless specified."""

import math

import numpy as np

from liangguang.core.types import ComponentSpec, ComponentType

# The Jones elements encode retardance; use the ordinary substrate index for
# the common waveplate delay. Air is treated as nondispersive over the IF band.
_N_AIR_810 = 1.00027
WAVELENGTH_UM = 0.810


def _sellmeier(offset, terms):
    """Return phase and group indices n and n - lambda * dn/dlambda at 810 nm."""
    w2 = WAVELENGTH_UM**2
    n = math.sqrt(1 + offset + sum(b * w2 / (w2 - c) for b, c in terms))
    ng = n + sum(b * c * w2 / (w2 - c) ** 2 for b, c in terms) / n
    return n, ng


def _vanadate(a, b, c, d):
    # Shi et al., J. Synthetic Cryst. 30, 85 (2001), principal axes, 20 C.
    w2 = WAVELENGTH_UM**2
    n = math.sqrt(a + b / (w2 - c) - d * w2)
    return n, n + w2 * (b / (w2 - c) ** 2 + d) / n


# SCHOTT N-BK7, Malitson (1965) silica, Ghosh (1999) quartz and calcite.
_BK7 = _sellmeier(0, ((1.03961212, 0.00600069867), (0.231792344, 0.0200179144), (1.01046945, 103.560653)))
_SILICA = _sellmeier(0, ((0.6961663, 0.0684043**2), (0.4079426, 0.1162414**2), (0.8974794, 9.896161**2)))
_QUARTZ = _sellmeier(0.28604141, ((1.07044083, 0.0100585997), (1.10202242, 100)))
_CALCITE = (
    _sellmeier(0.73358749, ((0.96464345, 0.0194325203), (1.82831454, 120))),
    _sellmeier(0.35859695, ((0.82427830, 0.0106689543), (0.14429128, 120))),
)
_YVO4 = (_vanadate(3.778790, 0.070479, 0.045731, 0.009701), _vanadate(4.607200, 0.108087, 0.052495, 0.014305))
_SUBSTRATES = {
    ComponentType.BS: (_BK7, 25.4),
    ComponentType.PBS: (_BK7, 25.4),
    ComponentType.HWP: (_QUARTZ, 1.5),
    ComponentType.QWP: (_QUARTZ, 1.5),
    ComponentType.IF: (_SILICA, 3.0),
    ComponentType.DM: (_SILICA, 3.0),
    ComponentType.LENS: (_BK7, 4.5),
}


def material_paths_mm(comp: ComponentSpec, bd_displaced: bool = False) -> tuple[float, float]:
    """Excess carrier OPL and group delay times c, relative to the displaced air."""
    if comp.type == ComponentType.BD:
        yvo4 = str(comp.params.get("material", "Calcite")).lower() == "yvo4"
        indices = (_YVO4 if yvo4 else _CALCITE)[bd_displaced]
        thickness = float(comp.params.get("walkoff_mm", 4.0)) * (9.90 if yvo4 else 9.42)
    elif comp.type in _SUBSTRATES:
        indices, thickness = _SUBSTRATES[comp.type]
    else:
        return 0.0, 0.0
    n, ng = indices
    return (n - _N_AIR_810) * thickness, (ng - _N_AIR_810) * thickness


def set_delay_stage(mirror, phase_mm, group_mm):
    """Coarse translation matches the envelope, piezo picks the nearest bright fringe."""
    mirror.params["stage_offset_mm"] = group_mm / math.sqrt(2)
    trim_mm = math.remainder(phase_mm - group_mm, WAVELENGTH_UM / 1000)
    mirror.params["piezo_nm"] = trim_mm * 1e6 / math.sqrt(2)


def mirror_delay_mm(comp: ComponentSpec) -> float:
    return math.sqrt(2) * (float(comp.params.get("stage_offset_mm", 0)) + float(comp.params.get("piezo_nm", 0)) * 1e-6)


def coherence_length_um(center_nm: float, fwhm_nm: float) -> float:
    return (2 * math.log(2) / math.pi) * center_nm**2 / max(fwhm_nm, 0.05) * 1e-3


def temporal_overlap_matrix(delays_um, lengths_um):
    """Gram matrix of normalized Gaussian wave packets of possibly different bandwidths."""
    t = np.asarray(delays_um, dtype=float)
    length = np.asarray(lengths_um, dtype=float)
    variance = (length[:, None]**2 + length**2) / 2
    return np.sqrt(length[:, None] * length / variance) * np.exp(
        -4 * math.log(2) * (t[:, None] - t)**2 / variance
    )


def balance_reference(bench, reference_id, inserted_ids):
    """Set the coarse stage at the zero-delay fringe of a calibrated MZI."""
    paths = [material_paths_mm(bench.get_component(cid)) for cid in inserted_ids]
    set_delay_stage(bench.get_component(reference_id), sum(p for p, _ in paths), sum(g for _, g in paths))
    return bench


def parallel_walkoff_layout(bench):
    """Realize a bidirectional logical walk with identical +y crystal walkoffs.

    A V shift by -1 is an H shift by +1 followed by a logical origin
    translation of -1. Thus every route to a physical row has traversed
    exactly the same number of extraordinary rays, independent of its coins.
    Each converted column must be a common BD layer across the active rails.
    """
    flipped = sorted(
        {c.x for c in bench.components if c.type == ComponentType.BD and c.params.get("displacement_dir", 1) == -1}
    )
    for comp in bench.components:
        comp.y += sum(x < comp.x for x in flipped)
        if comp.x in flipped and comp.type == ComponentType.BD:
            if comp.params.get("phase_offset_deg", 0):
                raise ValueError("A phase plate is required for a phased reversed shift")
            comp.params["displaced_pol"] = "H" if comp.params.get("displaced_pol", "V") == "V" else "V"
            comp.params["displacement_dir"] = 1
    bench.height = max(bench.height, 1 + max(c.y for c in bench.components))
    return bench
