"""Independent catalog fixtures. Bench settings obey the assumed stock lots."""

from liangguang.core.types import BenchState, ComponentSpec, ComponentType as T
from liangguang.physics.paper_templates import build_paper_bench
from liangguang.physics.presets import preset_quantum_walk_3step


def part(name, kind, x, y, **params):
    return ComponentSpec(id=name, type=kind, x=x, y=y, params=params)


def analyzer(q=0, h=22.5):
    return BenchState(
        components=[
            part("src", T.PPKTP, 0, 4),
            part("q", T.QWP, 1, 4, angle_deg=q),
            part("h", T.HWP, 2, 4, angle_deg=h),
            part("split", T.PBS, 3, 4),
            part("a", T.APD, 4, 4),
            part("b", T.APD, 3, 3),
        ]
    )


def binary():
    # Stock PBS leakage preserves weak transverse information in each conditional arm.
    return BenchState(
        components=[
            part("src", T.PPKTP, 0, 6),
            part("first", T.PBS, 1, 6),
            part("q", T.QWP, 2, 6, angle_deg=45),
            part("s1", T.PBS, 3, 6, orientation="\\"),
            part("a", T.APD, 4, 6),
            part("b", T.APD, 3, 7),
            part("h", T.HWP, 1, 5, angle_deg=22.5),
            part("s2", T.PBS, 1, 4),
            part("c", T.APD, 1, 3),
            part("d", T.APD, 2, 4),
        ]
    )


def balanced_mzi():
    return BenchState(
        components=[
            part("src", T.PPKTP, 0, 5),
            part("split", T.BS, 2, 5),
            part("m1", T.MIRROR, 2, 2),
            part("m2", T.MIRROR, 5, 5),
            part("join", T.BS, 5, 2),
            part("a", T.APD, 6, 2),
            part("b", T.APD, 5, 1),
        ]
    )


def reference_catalog():
    tetra = build_paper_bench("P02-Bian2015-SICPOVM")
    tetra.get_component("if").params["fwhm_nm"] = 3.0
    tetra.get_component("lens").params["focal_length_mm"] = 100.0
    return dict(
        tetrahedron=tetra,
        binary_analyzer=binary(),
        bd_walk=preset_quantum_walk_3step(),
        balanced_mzi=balanced_mzi(),
    )


def polar_baselines():
    catalog = reference_catalog()
    switch = analyzer()
    switch.graph_metadata["exposure_schedule"] = [
        {"q": 0.0, "h": 0.0},
        {"q": 45.0, "h": 22.5},
        {"q": 45.0, "h": 0.0},
    ]
    # q=45,h=22.5 analyzes X, q=45,h=0 analyzes Y.
    return {k: catalog[k] for k in ("tetrahedron", "binary_analyzer", "bd_walk")} | {
        "three_basis_switch": switch
    }


def phase_baselines():
    # Polarization interferometer: H,V are the encoded arms; equal-weight readout at quadrature.
    b = analyzer(45, 0)
    # Both interferometer outputs are collected. A stock cube resolves one into two
    # channels, giving the same three installed APDs as the selective + dump monitor arm.
    b.get_component("a").x = 6
    b.components.extend([part("readout_split", T.BS, 5, 4), part("third", T.APD, 5, 3)])
    b.graph_metadata["read_all_ports"] = True
    return {"lossless_readout": b}


def neutral_readout(control):
    """Neutral attenuator built from a balanced two-cube interferometer before the analyzer."""
    b = balanced_mzi()
    b.get_component("split").id = "neutral_split"
    b.components = [c for c in b.components if c.type != T.APD]
    b.width = 32
    for c in control.components:
        if c.type != T.PPKTP:
            c = c.model_copy(deep=True)
            c.x += 6
            c.y -= 2
            b.components.append(c)
    b.graph_metadata = dict(control.graph_metadata)
    return b
