"""Executable free-build examples for the bench-physics command and validation."""

import math

from liangguang.core.types import BenchState, ComponentSpec, ComponentType as T


def _part(id, typ, x, y, **params):
    return ComponentSpec(id=id, type=typ, x=x, y=y, params=params)


def hom_bench():
    turn = {"orientation": chr(92)}
    return BenchState(
        components=[
            _part("pair", T.PPKTP, 1, 1, spdc_mode="entangled", fock_photons=[1, 1]),
            _part("filter_s", T.IF, 4, 1, fwhm_nm=3),
            _part("filter_i", T.IF, 1, 4, fwhm_nm=3),
            _part("stage", T.MIRROR, 6, 1, stage_offset_mm=0, **turn),
            _part("fold", T.MIRROR, 1, 6, **turn),
            _part("cube", T.BS, 6, 6, reflectivity=0.5, **turn),
            _part("A", T.APD, 9, 6),
            _part("B", T.APD, 6, 8),
        ]
    )


def oam_walk_bench():
    components = [_part("source", T.PPKTP, 1, 3)]
    for step, angle in enumerate((0, 0, 45)):
        components += [
            _part(f"coin{step}", T.QWP, 3 + 4 * step, 3, angle_deg=angle),
            _part(f"q{step}", T.HWP, 5 + 4 * step, 3, oam_q_plate_q=0.5, oam_delta_deg=180),
        ]
    components.append(_part("readout", T.APD, 15, 3))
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
