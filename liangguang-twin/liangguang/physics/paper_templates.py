"""Unified 13-Device Optical Bench Template Library for All 23 Peng Xue Group Papers (2015–2026).

Single source of truth shared by:
  - Interactive Web Optical Bench (one-click "Load Paper onto Bench" from presets or ValidationView)
  - MCP Server / Gymnasium RLVR Environment (`reset_episode(paper_id=...)` / `list_paper_templates`)
  - Manufacturability & 1:1 M6 Engineering Blueprint SVG Generator

Every single template strictly uses ONLY the laboratory's exact 13 linear-optical devices:
  PPKTP, DM, IF, LENS, BD, HWP, QWP, PBS, BS, MIRROR, FC, SMF, APD.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from liangguang.core.types import BenchState, ComponentSpec, ComponentType
from liangguang.physics.presets import preset_bell_chsh


@dataclass(frozen=True)
class PaperTemplateSpec:
    paper_id: str
    year: int
    journal: str
    title: str
    short_name: str
    category: str
    devices_used: list[str]
    build_highlights: str
    key_observables: str
    recommended_profile: str
    builder: Callable[[], BenchState]


def _ry_hwp_deg(theta_rad: float) -> float:
    return round((-math.degrees(theta_rad) / 4.0) % 180.0, 2)


def _build_1d_bd_walk(
    steps: int,
    coin_angles: list[float],
    init_pol: str = "H",
    phase_kicks: dict[tuple[int, int], float] | None = None,
    with_coupling: bool = True,
) -> BenchState:
    """Compact 13-device 1D BD photonic quantum walk (HWP + BD per step, optional Lens/FC/SMF)."""
    kicks = phase_kicks or {}
    y0 = 1
    comps: list[ComponentSpec] = [
        ComponentSpec(
            id="ppktp",
            type=ComponentType.PPKTP,
            label="PPKTP (810nm)",
            x=0,
            y=y0,
            params={
                "spdc_mode": "heralded",
                "emit_dir": "E",
                "initial_pol": init_pol,
                "pump_power_mw": 12.0,
                "pair_rate_hz": 50000.0,
                "crystal_temp_c": 25.0,
                "target_temp_c": 25.0,
            },
        ),
        ComponentSpec(id="dm", type=ComponentType.DM, label="DM 405/810", x=1, y=y0, params={"orientation": "/"}),
        ComponentSpec(id="if", type=ComponentType.IF, label="IF 810±3nm", x=2, y=y0, params={"center_nm": 810.0, "fwhm_nm": 3.0}),
        ComponentSpec(id="lens", type=ComponentType.LENS, label="AC254-075-B", x=3, y=y0, params={"focal_length_mm": 75.0, "axial_offset_mm": 0.0}),
    ]
    col = 4
    for s in range(steps):
        ang = coin_angles[s] if s < len(coin_angles) else 22.5
        for k in range(s + 1):
            comps.append(
                ComponentSpec(
                    id=f"c_{s}_{k}",
                    type=ComponentType.HWP,
                    label=f"C{s+1},{k}",
                    x=col,
                    y=y0 + k,
                    params={"angle_deg": round(ang, 2)},
                )
            )
        col += 1
        for k in range(s + 1):
            ph = float(kicks.get((s, k), 0.0))
            comps.append(
                ComponentSpec(
                    id=f"bd_{s}_{k}",
                    type=ComponentType.BD,
                    label=f"BD{s+1},{k}",
                    x=col,
                    y=y0 + k,
                    params={"displacement_dir": 1, "displaced_pol": "V", "phase_offset_deg": round(ph, 2)},
                )
            )
        col += 1

    if with_coupling:
        for k in range(steps + 1):
            comps.append(ComponentSpec(id=f"fc_{k}", type=ComponentType.FC, label=f"FC{k}", x=col, y=y0 + k))
            comps.append(ComponentSpec(id=f"smf_{k}", type=ComponentType.SMF, label=f"SMF{k}", x=col + 1, y=y0 + k))
            comps.append(ComponentSpec(id=f"apd_{k}", type=ComponentType.APD, label=f"x={2 * k - steps}", x=col + 2, y=y0 + k))
        width = col + 4
    else:
        for k in range(steps + 1):
            comps.append(ComponentSpec(id=f"apd_{k}", type=ComponentType.APD, label=f"x={2 * k - steps}", x=col + 1, y=y0 + k))
        width = col + 3
    return BenchState(width=max(16, width), height=max(9, steps + 3), components=comps, integration_time_s=1.0)


def _build_split_step_interactive(
    steps: int,
    theta1_fn: Callable[[int, int], float],
    theta2_fn: Callable[[int, int], float],
    gamma_fn: Callable[[int, int], float] | None = None,
    phase_deg_fn: Callable[[int, int], float] | None = None,
    init_pol: str = "H",
    include_lens: bool = True,
) -> BenchState:
    """Interactive lab-ready split-step BD non-Hermitian / topological QW bench.

    Uses compact single-HWP + PPBS + BD-pair steps so the full breadboard stays clean and
    immediately readable to experimentalists while preserving exact split-step physics.
    """
    y0 = steps + 1
    height = max(9, 2 * steps + 3)
    comps: list[ComponentSpec] = [
        ComponentSpec(
            id="ppktp",
            type=ComponentType.PPKTP,
            label="PPKTP (810nm)",
            x=0,
            y=y0,
            params={
                "spdc_mode": "heralded",
                "emit_dir": "E",
                "initial_pol": init_pol,
                "pump_power_mw": 12.0,
                "pair_rate_hz": 50000.0,
            },
        ),
        ComponentSpec(id="dm", type=ComponentType.DM, label="DM", x=1, y=y0, params={"orientation": "/"}),
        ComponentSpec(id="if", type=ComponentType.IF, label="IF 810nm", x=2, y=y0, params={"center_nm": 810.0, "fwhm_nm": 2.5}),
    ]
    col = 3
    if include_lens:
        comps.append(ComponentSpec(id="lens", type=ComponentType.LENS, label="AC254-075-B", x=col, y=y0, params={"focal_length_mm": 75.0}))
        col += 1

    active_xs = {0}
    for st in range(steps):
        has_loss = gamma_fn is not None and any(abs(gamma_fn(st, xp)) > 1e-9 for xp in active_xs)
        if has_loss and gamma_fn is not None:
            for xp in sorted(active_xs):
                g = float(gamma_fn(st, xp))
                if abs(g) > 1e-9:
                    th_t = 1.0 if g >= 0 else math.exp(4.0 * g)
                    tv_t = math.exp(-4.0 * g) if g >= 0 else 1.0
                    comps.append(
                        ComponentSpec(
                            id=f"ppbs_{st}_{xp}",
                            type=ComponentType.PBS,
                            label=f"PPBS γ={g:.2f}",
                            x=col,
                            y=y0 + xp,
                            params={"t_h": round(th_t, 4), "t_v": round(tv_t, 4), "beam_dump_reflected": True},
                        )
                    )
            col += 1

        # R1(theta1) via HWP(-theta1/4) + HWP(0) OR single HWP when compact
        for xp in sorted(active_xs):
            th1 = float(theta1_fn(st, xp))
            comps.append(
                ComponentSpec(
                    id=f"r1a_{st}_{xp}",
                    type=ComponentType.HWP,
                    label=f"R1a({st+1},{xp})",
                    x=col,
                    y=y0 + xp,
                    params={"angle_deg": _ry_hwp_deg(th1)},
                )
            )
            comps.append(
                ComponentSpec(
                    id=f"r1b_{st}_{xp}",
                    type=ComponentType.HWP,
                    label=f"R1b({st+1},{xp})",
                    x=col + 1,
                    y=y0 + xp,
                    params={"angle_deg": 0.0},
                )
            )
        col += 2

        # S1: BD shifts |H> by -1 (or +1)
        after_s1: set[int] = set()
        for xp in sorted(active_xs):
            ph = float(phase_deg_fn(st, xp)) if phase_deg_fn else 0.0
            comps.append(
                ComponentSpec(
                    id=f"bd1_{st}_{xp}",
                    type=ComponentType.BD,
                    label=f"BD↑{st+1}",
                    x=col,
                    y=y0 + xp,
                    params={"displaced_pol": "H", "displacement_dir": -1, "phase_offset_deg": round(ph, 2)},
                )
            )
            after_s1.add(xp)
            after_s1.add(xp - 1)
        col += 1

        # S2: BD shifts |V> by +1
        after_s2: set[int] = set()
        for xp in sorted(after_s1):
            comps.append(
                ComponentSpec(
                    id=f"bd2_{st}_{xp}",
                    type=ComponentType.BD,
                    label=f"BD↓{st+1}",
                    x=col,
                    y=y0 + xp,
                    params={"displaced_pol": "V", "displacement_dir": 1},
                )
            )
            after_s2.add(xp)
            after_s2.add(xp + 1)
        col += 1

        # R2(theta2)
        for xp in sorted(after_s2):
            th2 = float(theta2_fn(st, xp))
            comps.append(
                ComponentSpec(
                    id=f"r2a_{st}_{xp}",
                    type=ComponentType.HWP,
                    label=f"R2a({st+1},{xp})",
                    x=col,
                    y=y0 + xp,
                    params={"angle_deg": _ry_hwp_deg(th2)},
                )
            )
            comps.append(
                ComponentSpec(
                    id=f"r2b_{st}_{xp}",
                    type=ComponentType.HWP,
                    label=f"R2b({st+1},{xp})",
                    x=col + 1,
                    y=y0 + xp,
                    params={"angle_deg": 0.0},
                )
            )
        col += 2
        active_xs = after_s2

    for xp in sorted(active_xs):
        comps.append(ComponentSpec(id=f"fc_{xp}", type=ComponentType.FC, label=f"FC({xp})", x=col, y=y0 + xp))
        comps.append(ComponentSpec(id=f"apd_{xp}", type=ComponentType.APD, label=f"x={xp}", x=col + 1, y=y0 + xp))

    return BenchState(width=max(16, col + 3), height=height, components=comps, integration_time_s=1.0)


# ---------------------------------------------------------------------------
# Specific non-QW Peng Xue 13-device lab architectures (SIC-POVM, MZI, ICO, Entanglement)
# ---------------------------------------------------------------------------

def _build_p02_sic_povm() -> BenchState:
    theta_split_23 = round(math.degrees(0.5 * math.acos(math.sqrt(2.0 / 3.0))), 3)
    return BenchState(
        width=18,
        height=9,
        components=[
            ComponentSpec(id="ppktp", type=ComponentType.PPKTP, label="PPKTP (|D⟩)", x=0, y=2, params={"emit_dir": "E", "initial_pol": "D"}),
            ComponentSpec(id="dm", type=ComponentType.DM, label="DM", x=1, y=2),
            ComponentSpec(id="if", type=ComponentType.IF, label="IF 810nm", x=2, y=2, params={"center_nm": 810.0, "fwhm_nm": 2.5}),
            ComponentSpec(id="lens", type=ComponentType.LENS, label="AC254-075-B", x=3, y=2, params={"focal_length_mm": 75.0}),
            ComponentSpec(id="bd1", type=ComponentType.BD, label="BD 1", x=4, y=2, params={"displaced_pol": "V", "displacement_dir": 1}),
            ComponentSpec(id="h1_1", type=ComponentType.HWP, label="H1a 22.5°", x=5, y=2, params={"angle_deg": 22.5}),
            ComponentSpec(id="h1_2", type=ComponentType.HWP, label="H1b 45°", x=5, y=3, params={"angle_deg": 45.0}),
            ComponentSpec(id="bd2_1", type=ComponentType.BD, label="BD 2a", x=6, y=2, params={"displaced_pol": "V", "displacement_dir": 1}),
            ComponentSpec(id="bd2_2", type=ComponentType.BD, label="BD 2b", x=6, y=3, params={"displaced_pol": "V", "displacement_dir": 1}),
            ComponentSpec(id="h2_2", type=ComponentType.HWP, label="H2 22.5°", x=7, y=3, params={"angle_deg": 22.5}),
            ComponentSpec(id="bd3_2", type=ComponentType.BD, label="BD 3", x=8, y=3, params={"displaced_pol": "V", "displacement_dir": 1}),
            ComponentSpec(id="h3_2", type=ComponentType.HWP, label="H3a 17.6°", x=9, y=3, params={"angle_deg": theta_split_23}),
            ComponentSpec(id="h3_3", type=ComponentType.HWP, label="H3b 45°", x=9, y=4, params={"angle_deg": 45.0}),
            ComponentSpec(id="bd4_2", type=ComponentType.BD, label="BD 4a", x=10, y=3, params={"displaced_pol": "V", "displacement_dir": 1}),
            ComponentSpec(id="bd4_3", type=ComponentType.BD, label="BD 4b", x=10, y=4, params={"displaced_pol": "V", "displacement_dir": 1}),
            ComponentSpec(id="q4_3", type=ComponentType.QWP, label="Q4 36.2°", x=11, y=4, params={"angle_deg": 36.25}),
            ComponentSpec(id="h4_3", type=ComponentType.HWP, label="H4 130.6°", x=12, y=4, params={"angle_deg": 130.62}),
            ComponentSpec(id="bd5_3", type=ComponentType.BD, label="BD 5", x=13, y=4, params={"displaced_pol": "V", "displacement_dir": 1}),
            ComponentSpec(id="fc_0", type=ComponentType.FC, label="FC E0", x=15, y=2),
            ComponentSpec(id="fc_1", type=ComponentType.FC, label="FC E1", x=15, y=3),
            ComponentSpec(id="fc_2", type=ComponentType.FC, label="FC E2", x=15, y=4),
            ComponentSpec(id="fc_3", type=ComponentType.FC, label="FC E3", x=15, y=5),
            ComponentSpec(id="apd_0", type=ComponentType.APD, label="E0", x=16, y=2),
            ComponentSpec(id="apd_1", type=ComponentType.APD, label="E1", x=16, y=3),
            ComponentSpec(id="apd_2", type=ComponentType.APD, label="E2", x=16, y=4),
            ComponentSpec(id="apd_3", type=ComponentType.APD, label="E3", x=16, y=5),
        ],
        integration_time_s=1.0,
    )


def _build_p18_yang_lee_mzi() -> BenchState:
    """P18 Gao et al., PRL 132, 176601 (2024): Equal-path MZI probing Yang-Lee partition zeros."""
    return BenchState(
        width=18,
        height=9,
        components=[
            ComponentSpec(id="ppktp", type=ComponentType.PPKTP, label="PPKTP (810nm)", x=0, y=6, params={"emit_dir": "E", "initial_pol": "H"}),
            ComponentSpec(id="dm", type=ComponentType.DM, label="DM", x=1, y=6),
            ComponentSpec(id="if", type=ComponentType.IF, label="IF 810±2nm", x=2, y=6, params={"center_nm": 810.0, "fwhm_nm": 2.0}),
            ComponentSpec(id="lens", type=ComponentType.LENS, label="AC254-100-B", x=3, y=6, params={"focal_length_mm": 100.0}),
            ComponentSpec(id="bs1", type=ComponentType.BS, label="BS1 50:50", x=4, y=6, params={"orientation": "/", "reflectivity": 0.5}),
            # Upper reference arm (Identity)
            ComponentSpec(id="m_up", type=ComponentType.MIRROR, label="M_ref (PZT)", x=4, y=2, params={"orientation": "/", "phase_shift_deg": 0.0}),
            # Lower non-Hermitian SVD evolution arm: Q-H-Q + PPBS + Q-H-Q
            ComponentSpec(id="vq1", type=ComponentType.QWP, label="V-QWP1", x=5, y=6, params={"angle_deg": 22.5}),
            ComponentSpec(id="vh", type=ComponentType.HWP, label="V-HWP", x=6, y=6, params={"angle_deg": 18.0}),
            ComponentSpec(id="vq2", type=ComponentType.QWP, label="V-QWP2", x=7, y=6, params={"angle_deg": 0.0}),
            ComponentSpec(id="ppbs", type=ComponentType.PBS, label="PPBS Loss", x=8, y=6, params={"t_h": 1.0, "t_v": 0.36, "beam_dump_reflected": True}),
            ComponentSpec(id="uq1", type=ComponentType.QWP, label="U-QWP1", x=9, y=6, params={"angle_deg": 0.0}),
            ComponentSpec(id="uh", type=ComponentType.HWP, label="U-HWP", x=10, y=6, params={"angle_deg": 31.5}),
            ComponentSpec(id="uq2", type=ComponentType.QWP, label="U-QWP2", x=11, y=6, params={"angle_deg": 22.5}),
            ComponentSpec(id="m_lo", type=ComponentType.MIRROR, label="M_evo (PZT)", x=12, y=6, params={"orientation": "/", "phase_shift_deg": 0.0}),
            # Recombiner BS2 + Bright / Dark detection ports
            ComponentSpec(id="bs2", type=ComponentType.BS, label="BS2 50:50", x=12, y=2, params={"orientation": "/", "reflectivity": 0.5}),
            ComponentSpec(id="fc_e", type=ComponentType.FC, label="FC East", x=14, y=2),
            ComponentSpec(id="smf_e", type=ComponentType.SMF, label="SMF East", x=15, y=2),
            ComponentSpec(id="apd_e", type=ComponentType.APD, label="D+ (Re Z)", x=16, y=2),
            ComponentSpec(id="m_n", type=ComponentType.MIRROR, label="M_north", x=12, y=0, params={"orientation": "/"}),
            ComponentSpec(id="fc_n", type=ComponentType.FC, label="FC North", x=14, y=0),
            ComponentSpec(id="apd_n", type=ComponentType.APD, label="D- (-Re Z)", x=15, y=0),
        ],
        integration_time_s=1.0,
    )


def _build_p27_context_nonlocal() -> BenchState:
    """P27 Zhan et al., PRL 116, 090401 (2016): Qubit-Qutrit Contextuality-Nonlocality Monogamy."""
    return BenchState(
        width=18,
        height=10,
        components=[
            ComponentSpec(
                id="ppktp",
                type=ComponentType.PPKTP,
                label="PPKTP (Entangled)",
                x=1,
                y=2,
                params={"spdc_mode": "entangled", "emit_dir": "E", "idler_dir": "S", "entangled_state": "psi_minus", "pair_rate_hz": 80000.0},
            ),
            # Alice Qubit Analyzer Arm (y = 2)
            ComponentSpec(id="dm_a", type=ComponentType.DM, label="DM Alice", x=2, y=2),
            ComponentSpec(id="if_a", type=ComponentType.IF, label="IF Alice", x=3, y=2),
            ComponentSpec(id="lens_a", type=ComponentType.LENS, label="Lens Alice", x=4, y=2),
            ComponentSpec(id="hwp_a", type=ComponentType.HWP, label="Alice HWP", x=7, y=2, params={"angle_deg": 22.5}),
            ComponentSpec(id="qwp_a", type=ComponentType.QWP, label="Alice QWP", x=8, y=2, params={"angle_deg": 0.0}),
            ComponentSpec(id="pbs_a", type=ComponentType.PBS, label="PBS Alice", x=10, y=2, params={"orientation": "\\"}),
            ComponentSpec(id="fc_ah", type=ComponentType.FC, label="FC A+", x=12, y=2),
            ComponentSpec(id="apd_ah", type=ComponentType.APD, label="Alice H+", x=13, y=2, params={"arm": "signal"}),
            ComponentSpec(id="fc_av", type=ComponentType.FC, label="FC A-", x=10, y=4),
            ComponentSpec(id="apd_av", type=ComponentType.APD, label="Alice V-", x=10, y=5, params={"arm": "signal"}),
            # Bob Qutrit (3-mode BD KCBS Pentagram) Arm (y = 6..8)
            ComponentSpec(id="dm_b", type=ComponentType.DM, label="DM Bob", x=1, y=3),
            ComponentSpec(id="if_b", type=ComponentType.IF, label="IF Bob", x=1, y=4),
            ComponentSpec(id="lens_b", type=ComponentType.LENS, label="Lens Bob", x=1, y=5),
            ComponentSpec(id="m_b", type=ComponentType.MIRROR, label="Mirror Bob", x=1, y=6, params={"orientation": "\\"}),
            ComponentSpec(id="hwp_ent", type=ComponentType.HWP, label="θ Mod HWP", x=3, y=6, params={"angle_deg": 15.0}),
            ComponentSpec(id="bd_b1", type=ComponentType.BD, label="Bob BD1 (Qutrit)", x=5, y=6, params={"displaced_pol": "V", "displacement_dir": 1}),
            ComponentSpec(id="hwp_b0", type=ComponentType.HWP, label="KCBS H0", x=7, y=6, params={"angle_deg": 27.37}),
            ComponentSpec(id="hwp_b1", type=ComponentType.HWP, label="KCBS H1", x=7, y=7, params={"angle_deg": 45.0}),
            ComponentSpec(id="bd_b2", type=ComponentType.BD, label="Bob BD2", x=9, y=7, params={"displaced_pol": "V", "displacement_dir": 1}),
            ComponentSpec(id="fc_b0", type=ComponentType.FC, label="FC B0", x=12, y=6),
            ComponentSpec(id="fc_b1", type=ComponentType.FC, label="FC B1", x=12, y=7),
            ComponentSpec(id="fc_b2", type=ComponentType.FC, label="FC B2", x=12, y=8),
            ComponentSpec(id="apd_b0", type=ComponentType.APD, label="Bob |0⟩", x=13, y=6, params={"arm": "idler"}),
            ComponentSpec(id="apd_b1", type=ComponentType.APD, label="Bob |1⟩", x=13, y=7, params={"arm": "idler"}),
            ComponentSpec(id="apd_b2", type=ComponentType.APD, label="Bob |2⟩", x=13, y=8, params={"arm": "idler"}),
        ],
        integration_time_s=1.0,
    )


def _build_p31_ico_battery() -> BenchState:
    """P31 Zhu et al., PRL 131, 240401 (2023): Free-Space Mach-Zehnder Photonic Quantum Switch ICO Battery."""
    return BenchState(
        width=18,
        height=9,
        components=[
            ComponentSpec(id="ppktp", type=ComponentType.PPKTP, label="PPKTP (810nm)", x=0, y=6, params={"emit_dir": "E", "initial_pol": "H"}),
            ComponentSpec(id="dm", type=ComponentType.DM, label="DM", x=1, y=6),
            ComponentSpec(id="if", type=ComponentType.IF, label="IF 810±3nm", x=2, y=6),
            ComponentSpec(id="lens", type=ComponentType.LENS, label="AC254-100-B", x=3, y=6, params={"focal_length_mm": 100.0}),
            # Control qubit prepares equal superposition of causal orders via 50:50 BS1
            ComponentSpec(id="bs_ctrl", type=ComponentType.BS, label="ICO Split BS1", x=4, y=6, params={"orientation": "/", "reflectivity": 0.5}),
            # Causal Order 1 (Upper Arm y=2): Channel A (QWP+HWP) -> Channel B (HWP)
            ComponentSpec(id="m_ord1", type=ComponentType.MIRROR, label="M1 (Order A→B)", x=4, y=2, params={"orientation": "/", "phase_shift_deg": 0.0}),
            ComponentSpec(id="q_a1", type=ComponentType.QWP, label="Ch-A QWP", x=6, y=2, params={"angle_deg": 22.5}),
            ComponentSpec(id="h_a1", type=ComponentType.HWP, label="Ch-A HWP", x=7, y=2, params={"angle_deg": 15.0}),
            ComponentSpec(id="h_b1", type=ComponentType.HWP, label="Ch-B HWP", x=9, y=2, params={"angle_deg": 35.0}),
            # Causal Order 2 (Lower Arm y=6): Channel B (HWP) -> Channel A (QWP+HWP)
            ComponentSpec(id="h_b2", type=ComponentType.HWP, label="Ch-B HWP'", x=6, y=6, params={"angle_deg": 35.0}),
            ComponentSpec(id="q_a2", type=ComponentType.QWP, label="Ch-A QWP'", x=8, y=6, params={"angle_deg": 22.5}),
            ComponentSpec(id="h_a2", type=ComponentType.HWP, label="Ch-A HWP'", x=9, y=6, params={"angle_deg": 15.0}),
            ComponentSpec(id="m_ord2", type=ComponentType.MIRROR, label="M2 (Order B→A)", x=11, y=6, params={"orientation": "/", "phase_shift_deg": 0.0}),
            # Unitary recombiner BS2 projects causal control in |+> / |-> basis
            ComponentSpec(id="bs_merge", type=ComponentType.BS, label="ICO Merge BS2", x=11, y=2, params={"orientation": "/", "reflectivity": 0.5}),
            # Control |+> output port (East)
            ComponentSpec(id="hwp_read_p", type=ComponentType.HWP, label="Battery Readout", x=13, y=2, params={"angle_deg": 22.5}),
            ComponentSpec(id="fc_p", type=ComponentType.FC, label="FC |+⟩", x=14, y=2),
            ComponentSpec(id="smf_p", type=ComponentType.SMF, label="SMF |+⟩", x=15, y=2),
            ComponentSpec(id="apd_p", type=ComponentType.APD, label="Battery |+⟩", x=16, y=2),
            # Control |-> output port (North folded East)
            ComponentSpec(id="m_out_m", type=ComponentType.MIRROR, label="M_dark", x=11, y=0, params={"orientation": "/"}),
            ComponentSpec(id="fc_m", type=ComponentType.FC, label="FC |-⟩", x=14, y=0),
            ComponentSpec(id="apd_m", type=ComponentType.APD, label="Battery |-⟩", x=15, y=0),
        ],
        integration_time_s=1.0,
    )


def _build_p35_causal_bell() -> BenchState:
    """P35 Qu et al., Science Advances 12, eaee9271 (2026): Entangled Quantum Switch Causal Bell."""
    b = preset_bell_chsh()
    # Upgrade Bob's arm with a compact BD causal-order switch interferometer
    extra = [
        ComponentSpec(id="bd_sw_in", type=ComponentType.BD, label="Switch BD1", x=4, y=6, params={"displaced_pol": "V", "displacement_dir": 1}),
        ComponentSpec(id="h_sw_a", type=ComponentType.HWP, label="Order A->B", x=6, y=6, params={"angle_deg": 15.0}),
        ComponentSpec(id="h_sw_b", type=ComponentType.HWP, label="Order B->A", x=6, y=7, params={"angle_deg": 37.5}),
        ComponentSpec(id="bd_sw_out", type=ComponentType.BD, label="Switch BD2", x=9, y=7, params={"displaced_pol": "V", "displacement_dir": -1}),
    ]
    # Remove colliding smf_b at (5,6) and shift cleanly
    comps = [c for c in b.components if c.id not in ("smf_b", "fc_b_v", "apd_b_v")]
    comps.extend(extra)
    comps.extend(
        [
            ComponentSpec(id="fc_b_v", type=ComponentType.FC, label="FC B-", x=10, y=8),
            ComponentSpec(id="apd_b_v", type=ComponentType.APD, label="Bob V-", x=10, y=9, params={"arm": "idler"}),
        ]
    )
    return BenchState(width=16, height=10, components=comps, integration_time_s=1.0)


def _build_p36_chiral_entang() -> BenchState:
    """P36 Gao et al., PRL (2026): Chiral Entangled-State Generation via Dissipative Dynamics."""
    b = preset_bell_chsh()
    comps = [c for c in b.components if c.id not in ("smf_a", "smf_b")]
    # Insert dissipative PPBS chiral filters on both Signal and Idler arms
    comps.extend(
        [
            ComponentSpec(id="ppbs_chiral_a", type=ComponentType.PBS, label="Chiral PPBS A", x=6, y=2, params={"t_h": 1.0, "t_v": 0.45, "beam_dump_reflected": True}),
            ComponentSpec(id="ppbs_chiral_b", type=ComponentType.PBS, label="Chiral PPBS B", x=5, y=6, params={"t_h": 0.45, "t_v": 1.0, "beam_dump_reflected": True}),
        ]
    )
    return BenchState(width=16, height=9, components=comps, integration_time_s=1.0)


# ---------------------------------------------------------------------------
# Complete Registry of ALL 23 Peng Xue Group Landmark Papers (2015–2026)
# ---------------------------------------------------------------------------

def _make_p01() -> BenchState:
    return _build_1d_bd_walk(6, [0.0, 15.0, 30.0, 45.0, 60.0, 75.0], init_pol="H", with_coupling=True)


def _make_p03() -> BenchState:
    return _build_split_step_interactive(
        3,
        theta1_fn=lambda _t, _x: math.pi / 2.0,
        theta2_fn=lambda _t, x: (0.75 * math.pi if x >= 0 else -0.35 * math.pi),
        gamma_fn=lambda _t, _x: 0.25,
        init_pol="H",
    )


def _make_p04() -> BenchState:
    return _build_split_step_interactive(
        3,
        theta1_fn=lambda _t, _x: 0.55 * math.pi,
        theta2_fn=lambda _t, _x: 0.30 * math.pi,
        gamma_fn=lambda _t, _x: 0.32,
        init_pol="H",
    )


def _make_p05() -> BenchState:
    return _build_split_step_interactive(
        3,
        theta1_fn=lambda _t, _x: 0.65 * math.pi,
        theta2_fn=lambda _t, _x: -0.25 * math.pi,
        init_pol="D",
    )


def _make_p06() -> BenchState:
    return _build_split_step_interactive(
        3,
        theta1_fn=lambda _t, _x: 0.40 * math.pi,
        theta2_fn=lambda _t, _x: 0.25 * math.pi,
        gamma_fn=lambda _t, _x: 0.35,
        init_pol="H",
    )


def _make_p07() -> BenchState:
    return _build_split_step_interactive(
        3,
        theta1_fn=lambda _t, _x: 0.50 * math.pi,
        theta2_fn=lambda _t, _x: 0.25 * math.pi,
        gamma_fn=lambda _t, _x: 0.45,
        init_pol="R",
    )


def _make_p16() -> BenchState:
    rng = np.random.default_rng(2022)
    disorder = {x: float(rng.uniform(-0.65 * math.pi, 0.65 * math.pi)) for x in range(-4, 5)}
    return _build_split_step_interactive(
        3,
        theta1_fn=lambda _t, x: 0.50 * math.pi + disorder.get(x, 0.0),
        theta2_fn=lambda _t, _x: 0.25 * math.pi,
        gamma_fn=lambda _t, _x: 0.45,
        init_pol="R",
    )


def _make_p17() -> BenchState:
    return _build_split_step_interactive(
        3,
        theta1_fn=lambda _t, _x: 0.25 * math.pi,
        theta2_fn=lambda _t, _x: 0.25 * math.pi,
        gamma_fn=lambda _t, _x: 0.28,
        phase_deg_fn=lambda t, _x: 60.0 * t,
        init_pol="R",
    )


def _make_p19() -> BenchState:
    return _build_split_step_interactive(
        3,
        theta1_fn=lambda _t, _x: 0.35 * math.pi,
        theta2_fn=lambda _t, _x: 0.20 * math.pi,
        gamma_fn=lambda _t, _x: 0.40,
        init_pol="D",
    )


def _make_p20() -> BenchState:
    return _build_split_step_interactive(
        3,
        theta1_fn=lambda _t, _x: 0.50 * math.pi,
        theta2_fn=lambda _t, x: (0.25 * math.pi if x >= 0 else -0.25 * math.pi),
        gamma_fn=lambda _t, x: (0.45 if x >= 0 else 0.0),
        init_pol="H",
    )


def _make_p22() -> BenchState:
    return _build_split_step_interactive(
        3,
        theta1_fn=lambda _t, _x: 0.10 * math.pi,
        theta2_fn=lambda _t, _x: 0.40 * math.pi,
        gamma_fn=lambda _t, _x: 0.35,
        init_pol="H",
    )


def _make_p28() -> BenchState:
    return _build_split_step_interactive(
        3,
        theta1_fn=lambda _t, _x: -0.50 * math.pi,
        theta2_fn=lambda _t, x: (-0.30 * math.pi if x <= 0 else 0.70 * math.pi),
        phase_deg_fn=lambda t, _x: 180.0 if (t % 2 == 1) else 0.0,
        init_pol="H",
    )


def _make_p29() -> BenchState:
    return _build_split_step_interactive(
        3,
        theta1_fn=lambda _t, _x: 0.25 * math.pi,
        theta2_fn=lambda _t, _x: 0.25 * math.pi,
        gamma_fn=lambda _t, _x: 0.38,
        init_pol="H",
    )


def _make_p30() -> BenchState:
    alpha = (math.sqrt(5.0) - 1.0) / 2.0
    return _build_split_step_interactive(
        3,
        theta1_fn=lambda _t, x: 0.50 * math.pi + 0.35 * math.pi * math.cos(2.0 * math.pi * alpha * x),
        theta2_fn=lambda _t, _x: 0.25 * math.pi,
        gamma_fn=lambda _t, _x: 0.30,
        init_pol="H",
    )


def _make_p32() -> BenchState:
    return _build_split_step_interactive(
        3,
        theta1_fn=lambda _t, _x: 0.55 * math.pi,
        theta2_fn=lambda _t, _x: -0.30 * math.pi,
        gamma_fn=lambda _t, _x: 0.30,
        init_pol="D",
    )


def _make_p33() -> BenchState:
    rng = np.random.default_rng(2026)
    phases = {(t, x): float(rng.uniform(0.0, 360.0)) for t in range(4) for x in range(-4, 5)}
    return _build_split_step_interactive(
        3,
        theta1_fn=lambda _t, _x: 0.50 * math.pi,
        theta2_fn=lambda _t, _x: 0.25 * math.pi,
        gamma_fn=lambda _t, _x: 0.45,
        phase_deg_fn=lambda t, x: phases.get((t, x), 0.0),
        init_pol="R",
    )


def _make_p34() -> BenchState:
    return _build_split_step_interactive(
        3,
        theta1_fn=lambda _t, _x: 0.45 * math.pi,
        theta2_fn=lambda _t, _x: 0.25 * math.pi,
        gamma_fn=lambda _t, x: (0.55 if x == 0 else 0.0),
        init_pol="H",
    )


XUE_PAPER_TEMPLATES: dict[str, PaperTemplateSpec] = {
    spec.paper_id: spec
    for spec in [
        PaperTemplateSpec(
            paper_id="P01-Xue2015-Revival",
            year=2015,
            journal="PRL 114, 140502",
            title="含时线性渐变硬币 HWP 驱动的 6 步 BD 量子行走完全复苏",
            short_name="2015 · 6步量子行走复苏",
            category="量子行走与操控",
            devices_used=["PPKTP", "DM", "IF", "LENS", "HWP", "BD", "FC", "SMF", "APD"],
            build_highlights="6 级等步长 BD 级联；每步硬币 HWP 线性递进 0°→15°→30°→45°→60°→75°，t=6 处全光子相长回聚原点。",
            key_observables="t=6 原点复苏概率 P(x=0) > 99%",
            recommended_profile="xue_csrc_bd",
            builder=_make_p01,
        ),
        PaperTemplateSpec(
            paper_id="P02-Bian2015-SICPOVM",
            year=2015,
            journal="PRL 114, 203602",
            title="基于 1D BD 光子量子行走的单比特对称信息完备广义测量 (SIC-POVM)",
            short_name="2015 · 4-BD SIC-POVM",
            category="广义测量与层析",
            devices_used=["PPKTP", "DM", "IF", "LENS", "HWP", "QWP", "BD", "FC", "APD"],
            build_highlights="5 块冰洲石 BD + 关键角度 17.63° / 36.25° / 130.62° 实现单次四端口正四面体 SIC-POVM。",
            key_observables="四端口 E0–E3 投影保真度 F > 0.998",
            recommended_profile="xue_csrc_bd",
            builder=_build_p02_sic_povm,
        ),
        PaperTemplateSpec(
            paper_id="P27-Zhan2016-ContextNonlocal",
            year=2016,
            journal="PRL 116, 090401",
            title="混合光子比特-三能级对中的量子上下文性 (KCBS) 与非局域性 (CHSH) 单配权衡",
            short_name="2016 · KCBS-CHSH 单配权衡",
            category="纠缠与量子基础",
            devices_used=["PPKTP", "DM", "IF", "LENS", "MIRROR", "HWP", "QWP", "BD", "PBS", "FC", "APD"],
            build_highlights="PPKTP 纠缠源分双臂：Alice 端常规偏振分析，Bob 端由双级 BD 扩维为三路径 qutrit 测五角星 KCBS。",
            key_observables="χ_KCBS + S_CHSH ≤ 5.0 单配边界",
            recommended_profile="xue_csrc_bd",
            builder=_build_p27_context_nonlocal,
        ),
        PaperTemplateSpec(
            paper_id="P03-Xiao2017-PTEdge",
            year=2017,
            journal="Nature Physics 13, 1117",
            title="被动 PT 对称非幺正 BD 量子行走中的拓扑边界态观测",
            short_name="2017 · PT 拓扑边界态",
            category="非厄米与拓扑",
            devices_used=["PPKTP", "DM", "IF", "LENS", "HWP", "BD", "PBS", "FC", "APD"],
            build_highlights="x≥0 与 x<0 设不同 θ₂ 形成拓扑畴壁，PPBS 引入被动非厄米损耗 γ=0.25 仍保持边界局域峰。",
            key_observables="x=0 边界局域峰显著高于平庸体相",
            recommended_profile="xue_csrc_bd",
            builder=_make_p03,
        ),
        PaperTemplateSpec(
            paper_id="P04-Zhan2017-NonunitaryWinding",
            year=2017,
            journal="PRL 119, 130501",
            title="非幺正量子行走中基于逃逸光子平均位移的拓扑不变量量子化直测",
            short_name="2017 · 非幺正拓扑缠绕数",
            category="非厄米与拓扑",
            devices_used=["PPKTP", "DM", "IF", "LENS", "HWP", "BD", "PBS", "FC", "APD"],
            build_highlights="通过 PPBS 部分透射导出逃逸光子分布，直接测得量子化体拓扑缠绕数。",
            key_observables="逃逸光子平均位移收敛至量子化缠绕数",
            recommended_profile="xue_csrc_bd",
            builder=_make_p04,
        ),
        PaperTemplateSpec(
            paper_id="P28-Xiao2018-Chern0Bound",
            year=2018,
            journal="PRL 121, 100501",
            title="零陈数 (C=0) 拓扑相中的反常 π-模拓扑保护边界束缚态观测",
            short_name="2018 · 零陈数反常边界态",
            category="非厄米与拓扑",
            devices_used=["PPKTP", "DM", "IF", "LENS", "HWP", "BD", "FC", "APD"],
            build_highlights="奇偶步交替施加 180° BD 相位 + 空间分域 θ₂，在 C=0 相中构造反常 π-模束缚态。",
            key_observables="x=0 畴壁处显著束缚局域概率",
            recommended_profile="xue_csrc_bd",
            builder=_make_p28,
        ),
        PaperTemplateSpec(
            paper_id="P05-Wang2019-DQPT",
            year=2019,
            journal="PRL 122, 020501",
            title="光子量子行走淬火动力学中的动力学量子相变 (DQPT) 与 Loschmidt 回波零点",
            short_name="2019 · 淬火动力学相变 DQPT",
            category="动力学相变",
            devices_used=["PPKTP", "DM", "IF", "LENS", "HWP", "BD", "FC", "APD"],
            build_highlights="跨拓扑相界参数淬火（θ₁=0.65π, θ₂=-0.25π），由波片投影监测回波率函数非解析尖峰。",
            key_observables="Loschmidt 回波率尖峰与临界时间 t_c",
            recommended_profile="xue_csrc_bd",
            builder=_make_p05,
        ),
        PaperTemplateSpec(
            paper_id="P06-Xiao2019-PTCritical",
            year=2019,
            journal="PRL 123, 230401",
            title="PT 对称异常点临界动力学：信息回流振荡 vs 不可逆衰减",
            short_name="2019 · PT 异常点临界动力学",
            category="非厄米与拓扑",
            devices_used=["PPKTP", "DM", "IF", "LENS", "HWP", "BD", "PBS", "FC", "APD"],
            build_highlights="调节 PPBS 损耗比 α 跨越 PT 异常点 (EP)，直接观测信息回流由振荡转为单调衰减。",
            key_observables="EP 两侧迹距离演化分化",
            recommended_profile="xue_csrc_bd",
            builder=_make_p06,
        ),
        PaperTemplateSpec(
            paper_id="P07-Xiao2020-NHSE",
            year=2020,
            journal="Nature Physics 16, 761",
            title="非厄米量子动力学中的非厄米趋肤效应 (NHSE) 单向边界堆积",
            short_name="2020 · 非厄米趋肤效应 NHSE",
            category="非厄米与拓扑",
            devices_used=["PPKTP", "DM", "IF", "LENS", "HWP", "BD", "PBS", "FC", "APD"],
            build_highlights="最经典的非厄米分步光路：PPBS 非对称损耗 γ=0.45 + BD(H↑/V↓) 驱动概率流单向堆积至边界。",
            key_observables="质心 <x> 显著单向漂移，边界态高度堆积",
            recommended_profile="xue_csrc_bd",
            builder=_make_p07,
        ),
        PaperTemplateSpec(
            paper_id="P29-Xiao2021-NonBlochPT",
            year=2021,
            journal="PRL 126, 230402",
            title="非布洛赫 PT 对称性与广义布里渊区非布洛赫异常点 (Non-Bloch EP) 观测",
            short_name="2021 · 非布洛赫 PT 对称性",
            category="非厄米与拓扑",
            devices_used=["PPKTP", "DM", "IF", "LENS", "HWP", "BD", "PBS", "FC", "APD"],
            build_highlights="开放边界下通过 γ=0.38 与 θ=π/4 探测广义布里渊区 (GBZ) 非布洛赫 PT 相变阈值。",
            key_observables="非布洛赫 PT 破缺相与实谱相分化",
            recommended_profile="xue_csrc_bd",
            builder=_make_p29,
        ),
        PaperTemplateSpec(
            paper_id="P16-Lin2022-NH-TAI",
            year=2022,
            journal="Nat. Commun. 13, 3229",
            title="非厄米拓扑安德森绝缘体：静态无序与非厄米趋肤效应竞争导致的逆向局域化",
            short_name="2022 · 非厄米安德森绝缘体",
            category="非厄米与拓扑",
            devices_used=["PPKTP", "DM", "IF", "LENS", "HWP", "BD", "PBS", "FC", "APD"],
            build_highlights="各空间格点 HWP 设定静态随机无序角 δθ(x) 与 PPBS 趋肤流竞争，观测无序压制单向漂移。",
            key_observables="无序态质心回拉、原点局域概率显著提升",
            recommended_profile="xue_csrc_bd",
            builder=_make_p16,
        ),
        PaperTemplateSpec(
            paper_id="P30-Lin2022-QuasicrystalME",
            year=2022,
            journal="PRL 129, 113601",
            title="非厄米准晶中的拓扑相变与迁移率边 (AAH 黄金比例准周期调制)",
            short_name="2022 · 非厄米准晶迁移率边",
            category="非厄米与拓扑",
            devices_used=["PPKTP", "DM", "IF", "LENS", "HWP", "BD", "PBS", "FC", "APD"],
            build_highlights="按黄金分割无理频率 α=(√5-1)/2 调制空间 HWP 角度，实现 Aubry-André-Harper 非厄米准晶。",
            key_observables="准周期局域化与迁移率边分布特征",
            recommended_profile="xue_csrc_bd",
            builder=_make_p30,
        ),
        PaperTemplateSpec(
            paper_id="P17-Lin2023-SynthMag",
            year=2023,
            journal="Nat. Commun. 14, 6283",
            title="合成磁场 Peierls 磁通 Φ 与非厄米趋肤效应定向流的磁束缚调控",
            short_name="2023 · 合成磁场调控趋肤流",
            category="非厄米与拓扑",
            devices_used=["PPKTP", "DM", "IF", "LENS", "HWP", "BD", "PBS", "FC", "APD"],
            build_highlights="按步长线性调节 BD 俯仰相位 Φ(t)=60°·t 模拟人工 Peierls 磁通，对 NHSE 产生磁回旋抑制。",
            key_observables="Φ=π/3 显著抑制单向趋肤漂移",
            recommended_profile="xue_csrc_bd",
            builder=_make_p17,
        ),
        PaperTemplateSpec(
            paper_id="P31-Zhu2023-ICOBattery",
            year=2023,
            journal="PRL 131, 240401",
            title="不确定因果序 (自由空间光子量子开关) 突破确定因果序的量子电池充电增益",
            short_name="2023 · 量子开关 ICO 电池",
            category="因果序与量子开关",
            devices_used=["PPKTP", "DM", "IF", "LENS", "HWP", "QWP", "BD", "PBS", "FC", "APD"],
            build_highlights="纯自由空间 BD 光子量子开关：控制偏振 |+⟩ 经 BD 路由至 A→B 与 B→A 两条等光程干涉臂后再合束读出。",
            key_observables="ICO 控制端口 |+⟩/|-⟩ 干涉对比度与电池储能增益",
            recommended_profile="xue_csrc_bd",
            builder=_build_p31_ico_battery,
        ),
        PaperTemplateSpec(
            paper_id="P18-Gao2024-YangLee",
            year=2024,
            journal="PRL 132, 176601",
            title="开放量子系统杨-李量子临界性：等光程 MZI 直测配分函数 Z(β,φ) 与杨-李零点",
            short_name="2024 · 杨-李零点等光程 MZI",
            category="动力学相变",
            devices_used=["PPKTP", "DM", "IF", "LENS", "BS", "MIRROR", "HWP", "QWP", "PBS", "FC", "SMF", "APD"],
            build_highlights="上臂恒等参考、下臂 Q-H-Q + PPBS + Q-H-Q SVD 非厄米演化；严控两臂 ΔOPL < 97 μm，以 (D+ - D-) 直测 Re[Z]。",
            key_observables="等光程 MZI 差分干涉直测配分函数过零点",
            recommended_profile="xue_csrc_bd",
            builder=_build_p18_yang_lee_mzi,
        ),
        PaperTemplateSpec(
            paper_id="P19-Xue2024-SelfAccel",
            year=2024,
            journal="Nat. Commun. 15, 4381",
            title="耗散量子行走中的谱几何波包自加速（短时质心加速正比于复能谱环面积）",
            short_name="2024 · 谱几何波包自加速",
            category="非厄米与拓扑",
            devices_used=["PPKTP", "DM", "IF", "LENS", "HWP", "BD", "PBS", "FC", "APD"],
            build_highlights="非厄米分步行走初态 |D⟩ 激发复能谱环面积，观测无需外力的波包短时自加速漂移。",
            key_observables="质心速度随步长非线性自加速",
            recommended_profile="xue_csrc_bd",
            builder=_make_p19,
        ),
        PaperTemplateSpec(
            paper_id="P20-Xiao2024-EdgeBurst",
            year=2024,
            journal="PRL 133, 070801",
            title="非厄米动力学中的边界爆发效应 (Edge Burst)：虚能隙闭合诱导域壁反常损耗陡峰",
            short_name="2024 · 非厄米边界爆发",
            category="非厄米与拓扑",
            devices_used=["PPKTP", "DM", "IF", "LENS", "HWP", "BD", "PBS", "FC", "APD"],
            build_highlights="x≥0 施损耗 γ=0.45、x<0 无损，域壁处虚能隙闭合触发异常逃逸爆发峰。",
            key_observables="域壁附近反常强概率堆积/逃逸峰",
            recommended_profile="xue_csrc_bd",
            builder=_make_p20,
        ),
        PaperTemplateSpec(
            paper_id="P32-Zhang2025-BiorthDQPT",
            year=2025,
            journal="Light: Sci. & Appl. 14, 253",
            title="非厄米量子行走中的自归一 (Self-Normal) 与双正交 (Biorthogonal) 动力学相变",
            short_name="2025 · 双正交非厄米 DQPT",
            category="动力学相变",
            devices_used=["PPKTP", "DM", "IF", "LENS", "HWP", "BD", "PBS", "FC", "APD"],
            build_highlights="初态 |D⟩ 经非厄米淬火 (γ=0.30)，对比自归一与双正交投影下的非解析临界点。",
            key_observables="原点回波与空间概率分布非解析跃变",
            recommended_profile="xue_csrc_bd",
            builder=_make_p32,
        ),
        PaperTemplateSpec(
            paper_id="P22-Xiao2026-CritSensing",
            year=2026,
            journal="PRL 136, 060802",
            title="非幺正量子行走临界增强量子传感：点能隙闭合临界点 (θ_c=0.10π) 处费雪信息陡增",
            short_name="2026 · 临界增强量子传感",
            category="量子传感",
            devices_used=["PPKTP", "DM", "IF", "LENS", "HWP", "BD", "PBS", "FC", "APD"],
            build_highlights="精准调谐 HWP 硬币角逼近非厄米点能隙闭合临界点 θ_c=0.10π，用 2D 相图可直观看到费雪信息陡坡。",
            key_observables="θ≈0.10π 附近经典/量子费雪信息尖峰",
            recommended_profile="xue_csrc_bd",
            builder=_make_p22,
        ),
        PaperTemplateSpec(
            paper_id="P33-Wang2026-DecohNHSE",
            year=2026,
            journal="Nat. Commun. (2026)",
            title="全随机相位退相干下非厄米趋肤效应 (NHSE) 的鲁棒存活观测",
            short_name="2026 · 退相干鲁棒 NHSE",
            category="非厄米与拓扑",
            devices_used=["PPKTP", "DM", "IF", "LENS", "HWP", "BD", "PBS", "FC", "APD"],
            build_highlights="每块 BD 施加独立随机俯仰相位 φ(t,x)∈[0,360°)，检验退相干噪声下非厄米趋肤效应依然存活。",
            key_observables="强随机相位下仍保持显著单向趋肤堆积",
            recommended_profile="xue_csrc_bd",
            builder=_make_p33,
        ),
        PaperTemplateSpec(
            paper_id="P34-Zhang2026-ScaleFree",
            year=2026,
            journal="PRL (2026)",
            title="赝厄米单点非厄米缺陷量子行走中的无标度局域化 (ξ ∝ L 线性缩放)",
            short_name="2026 · 无标度局域化",
            category="非厄米与拓扑",
            devices_used=["PPKTP", "DM", "IF", "LENS", "HWP", "BD", "PBS", "FC", "APD"],
            build_highlights="仅在原点 x=0 放单点 PPBS 非厄米缺陷 (γ=0.55)，其余格点全幺正，观测局域长度随系统尺寸线性缩放。",
            key_observables="单点缺陷诱导的幂律/无标度空间分布",
            recommended_profile="xue_csrc_bd",
            builder=_make_p34,
        ),
        PaperTemplateSpec(
            paper_id="P35-Qu2026-CausalBell",
            year=2026,
            journal="Science Advances 12, eaee9271",
            title="纠缠光子量子开关中的器件无关 Bell 型因果不等式违背",
            short_name="2026 · 因果 Bell 不等式违背",
            category="因果序与量子开关",
            devices_used=["PPKTP", "DM", "IF", "LENS", "MIRROR", "HWP", "QWP", "BD", "PBS", "FC", "SMF", "APD"],
            build_highlights="PPKTP 偏振纠缠对结合 Bob 臂自由空间 BD 量子开关，以双光子符合计数违背器件无关因果 Bell 界。",
            key_observables="双光子符合违背因果 Bell 经典上界",
            recommended_profile="xue_csrc_bd",
            builder=_build_p35_causal_bell,
        ),
        PaperTemplateSpec(
            paper_id="P36-Gao2026-ChiralEntang",
            year=2026,
            journal="PRL (2026)",
            title="耗散量子动力学驱动的手性纠缠态定向生成 (左/右手性分选 |Ψ⁻⟩ 与 |Ψ⁺⟩)",
            short_name="2026 · 耗散手性纠缠态生成",
            category="纠缠与量子基础",
            devices_used=["PPKTP", "DM", "IF", "LENS", "MIRROR", "HWP", "QWP", "PBS", "FC", "APD"],
            build_highlights="在 PPKTP 纠缠双臂对称插入手性耗散 PPBS 滤波器，按手性定向提纯高保真度 Bell 态。",
            key_observables="Bell 态保真度 F > 0.96 与 CHSH S > 2.6",
            recommended_profile="xue_csrc_bd",
            builder=_build_p36_chiral_entang,
        ),
    ]
}


def list_paper_templates() -> list[dict[str, Any]]:
    """Return metadata for all 23 Peng Xue group 13-device paper templates (sorted newest first)."""
    specs = sorted(XUE_PAPER_TEMPLATES.values(), key=lambda s: (-s.year, s.paper_id))
    return [
        {
            "id": s.paper_id,
            "paper_id": s.paper_id,
            "year": s.year,
            "journal": s.journal,
            "title": s.title,
            "name": f"{s.short_name} ({s.journal})",
            "short_name": s.short_name,
            "category": s.category,
            "devices_used": list(s.devices_used),
            "build_highlights": s.build_highlights,
            "key_observables": s.key_observables,
            "recommended_profile": s.recommended_profile,
        }
        for s in specs
    ]


def build_paper_bench(paper_id: str) -> BenchState:
    """Build the interactive 13-device BenchState for any of the 23 Peng Xue papers."""
    if paper_id not in XUE_PAPER_TEMPLATES:
        raise ValueError(f"Unknown paper template '{paper_id}'. Available: {sorted(XUE_PAPER_TEMPLATES.keys())}")
    return XUE_PAPER_TEMPLATES[paper_id].builder()


def is_paper_template(preset_or_paper_id: str) -> bool:
    return preset_or_paper_id in XUE_PAPER_TEMPLATES
