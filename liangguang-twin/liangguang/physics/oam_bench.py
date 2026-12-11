"""Polarization-resolved q-plate walk and vector diffraction on a traced beam.

The ideal walk marginal traces polarization in the discrete OAM lattice. The
detector field additionally resolves radial diffraction and aperture loss.
"""

import math

import LightPipes as lp
import numpy as np

from liangguang.core.types import BenchState, ComponentType as T
from .bench_network import BenchNetwork, integer, number, power_transmission
from .jones import fiber_birefringence_matrix, hwp_matrix, qwp_matrix, state_vector


def _port_jones(node, net):
    """Jones matrix on the selected spatial exit in the travelling H/V frame."""
    p = node.params
    if node.type in (T.HWP, T.QWP):
        matrix = hwp_matrix if node.type == T.HWP else qwp_matrix
        return matrix(number(p.get("angle_deg", 0)))
    if node.type == T.SMF:
        return fiber_birefringence_matrix(
            number(p.get("pc_comp_deg", 0)), number(p.get("pc_phase_deg", 0))
        )
    port = next(iter(net.outputs[node.id]), None)
    if node.type == T.BD:
        displaced = p.get("displaced_pol", "V")
        return np.diag([float((pol == displaced) == (port == "e")) for pol in ("H", "V")])
    if node.type in (T.PBS, T.BS):
        straight = port == ("r" if "in_b" in net.inputs[node.id] else "t")
        if node.type == T.BS:
            t = np.repeat(1 - number(p.get("reflectivity", 0.5), 0, 1), 2)
        else:
            leak = 1 / (1 + number(p.get("extinction_ratio", 1000), 1))
            t = np.array([number(p.get("t_h", 1 - leak), 0, 1), number(p.get("t_v", leak), 0, 1)])
        return np.diag(np.sqrt(t) if straight else 1j * np.sqrt(1 - t))
    return np.eye(2)


def simulate_oam_bench(bench: BenchState, grid_size: int = 36, initial_l: int = 0):
    grid_size = integer(grid_size, 8, 256)
    initial_l = integer(initial_l, -128, 128)
    net = BenchNetwork(bench)
    if len(net.sources) != 1 or len(net.detectors) != 1:
        raise ValueError("The OAM walk needs one source and one polarization-insensitive APD")
    src = net.sources[0]
    path = net.path(src, "signal")
    if (
        set(net.order) != {src, *(n.id for n in path)}
        or net.nodes[src].params.get("spdc_mode") == "entangled"
    ):
        raise ValueError("The OAM walk needs one unbranched beam")
    w0 = number(net.nodes[src].params.get("waist_mm", 0.8), 0.01, 20)
    field = lp.Begin(8 * w0 * lp.mm, 810 * lp.nm, grid_size)
    seed = lp.GaussLaguerre(field, w0 * lp.mm, p=0, l=initial_l, ecs=0).field
    y, x = field.mgrid_cartesian
    azimuth = -np.arctan2(y, x)
    label = net.nodes[src].params.get("initial_pol", "H")
    if label not in ("H", "V", "D", "A", "L", "R"):
        raise ValueError("Unknown input polarization")
    ket = state_vector(label)
    wave = ket[:, None, None] * (seed / np.linalg.norm(seed))
    modes = {initial_l: ket}
    circular = np.column_stack((state_vector("L"), state_vector("R")))
    previous = src
    qplates = 0
    for node in path:
        p = node.params
        z = number(
            net.nodes[previous].params.get("prop_z_mm", net.distance(previous, node.id)),
            0,
            1e6,
        )
        for j in range(2):
            field.field = wave[j]
            if z:
                field = lp.Forvard(field, z * lp.mm)
            if "clear_aperture_mm" in p:
                diameter = number(p["clear_aperture_mm"], 1e-6, 1e4)
                field = lp.CircAperture(field, diameter * lp.mm / 2)
            if node.type == T.LENS:
                focal = number(p.get("focal_length_mm", 100))
                if focal == 0:
                    raise ValueError("Lens focal length must be nonzero")
                field = lp.Lens(field, focal * lp.mm)
            wave[j] = field.field
        if "oam_q_plate_q" in p:
            if node.type not in (T.HWP, T.QWP):
                raise ValueError("A q-plate requires a waveplate mount")
            shift = integer(2 * number(p["oam_q_plate_q"]), -64, 64)
            angle = math.radians(number(p.get("oam_delta_deg", 180))) / 2
            alpha = math.radians(number(p.get("oam_alpha0_deg", 0)))
            c, s = math.cos(angle), 1j * math.sin(angle)
            new = {k: c * v for k, v in modes.items()}
            transformed = c * wave
            for i, sign in enumerate((1, -1)):
                transfer = (
                    s * np.exp(sign * 2j * alpha) * np.outer(circular[:, 1 - i], circular[:, i].conj())
                )
                for k, v in modes.items():
                    key = k + sign * shift
                    new[key] = new.get(key, 0) + transfer @ v
                transformed += np.einsum("ij,jxy->ixy", transfer, wave) * np.exp(
                    1j * sign * shift * azimuth
                )
            modes, wave = new, transformed
            qplates += 1
        else:
            if node.type == T.SMF:
                waist = number(p.get("fiber_waist_mm", w0), 0.001, 20)
                fundamental = lp.GaussLaguerre(field, waist * lp.mm, p=0, l=0, ecs=0).field
                fundamental /= np.linalg.norm(fundamental)
                wave = np.einsum("xy,jxy->j", fundamental.conj(), wave)[:, None, None] * fundamental
                modes = {0: modes.get(0, np.zeros(2, complex))}
            coin = _port_jones(node, net)
            modes = {k: coin @ v for k, v in modes.items()}
            wave = np.einsum("ij,jxy->ixy", coin, wave)
        # Optical intensity at the APD plane, before electronic detection.
        if node.type != T.APD:
            wave *= math.sqrt(power_transmission(node))
        if "spp_charge" in p:
            shift = integer(p["spp_charge"], -64, 64)
            modes = {k + shift: v for k, v in modes.items()}
            wave *= np.exp(1j * shift * azimuth)
        previous = node.id
    intensity = (abs(wave) ** 2).sum(axis=0)
    modal_mass = sum(float(np.vdot(v, v).real) for v in modes.values())
    return dict(
        backend="LightPipes Forvard",
        detector_id=path[-1].id,
        distribution=[
            dict(l=k, prob=float(np.vdot(v, v).real) / modal_mass if modal_mass else 0.0)
            for k, v in sorted(modes.items())
        ],
        intensity=intensity.tolist(),
        phase_h_rad=np.angle(wave[0]).tolist(),
        phase_v_rad=np.angle(wave[1]).tolist(),
        metrics=dict(qplates=qplates, detected_power=float(intensity.sum())),
    )
