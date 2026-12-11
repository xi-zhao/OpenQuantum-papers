"""Executable free-build examples for the bench-physics command and validation."""

import math

from liangguang.core.types import BenchState, ComponentSpec, ComponentType as T


def _part(id, typ, x, y, **params):
    return ComponentSpec(id=id, type=typ, x=x, y=y, params=params)


def hom_bench():
    return pair_interferometer(reflectivity=0.5, span=5, filter_width=3)


def pair_interferometer(reflectivity, span, filter_width):
    """Fold two equal arms onto distinct input ports of a partial reflector."""
    corner = 1 + span
    turn = {"orientation": chr(92)}
    filters = (
        []
        if filter_width is None
        else [
            _part("filter_s", T.IF, 4, 1, fwhm_nm=filter_width),
            _part("filter_i", T.IF, 1, 4, fwhm_nm=filter_width),
        ]
    )
    return BenchState(
        height=max(9, corner + 3),
        components=[
            _part("pair", T.PPKTP, 1, 1, spdc_mode="entangled", fock_photons=[1, 1]),
            *filters,
            _part("stage", T.MIRROR, corner, 1, stage_offset_mm=0, **turn),
            _part("fold", T.MIRROR, 1, corner, **turn),
            _part("cube", T.BS, corner, corner, reflectivity=reflectivity, **turn),
            _part("A", T.APD, corner + 3, corner),
            _part("B", T.APD, corner, corner + 2),
        ],
    )


def oam_walk_bench():
    return qplate_chain((0, 0, 45))


def qplate_chain(angles):
    """Mount one coin and one full-conversion q-plate per walk step."""
    components = [_part("source", T.PPKTP, 1, 3)]
    for step, angle in enumerate(angles):
        components += [
            _part(f"coin{step}", T.QWP, 3 + 4 * step, 3, angle_deg=angle),
            _part(
                f"q{step}", T.HWP, 5 + 4 * step, 3, oam_q_plate_q=0.5, oam_delta_deg=180
            ),
        ]
    components.append(_part("readout", T.APD, 3 + 4 * len(angles), 3))
    return BenchState(width=24, components=components)


def reservoir_bench():
    bath = dict(
        cycle_index=1,
        reservoir_id="common",
        reservoir_rate=12.0,
        beam_dump_reflected=True,
    )
    collective = dict(cycle_index=2, drive_axis="X", drive_angle_rad=math.pi / 2)
    return BenchState(
        components=[
            _part("pair", T.PPKTP, 1, 1, spdc_mode="entangled"),
            _part("control", T.HWP, 3, 1, cycle_index=0, drive_angle_rad=math.pi),
            _part("coupler_s", T.PBS, 6, 1, **bath),
            _part("coupler_i", T.PBS, 1, 3, **bath),
            _part("rotation_s", T.QWP, 8, 1, **collective),
            _part("rotation_i", T.QWP, 1, 6, **collective),
            _part("A", T.APD, 10, 1),
            _part("B", T.APD, 1, 8),
        ]
    )
