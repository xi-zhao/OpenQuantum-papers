"""Optical circuits shared by the paper gallery and the independent solver comparisons."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
from scipy.optimize import minimize

from liangguang.core.types import BenchState, ComponentSpec, ComponentType
from liangguang.physics.jones import hwp_matrix, qwp_matrix
from liangguang.physics.optical_path import parallel_walkoff_layout

def _decompose_su2_to_qhq(u_target: np.ndarray) -> tuple[float, float, float]:
    """Decompose any 2x2 unitary U (up to global phase) into QWP(q2) · HWP(h) · QWP(q1)."""
    # Normalize determinant to SU(2)
    det = np.linalg.det(u_target)
    u = u_target / np.sqrt(det)

    def loss(x: np.ndarray) -> float:
        q1, h, q2 = float(x[0]), float(x[1]), float(x[2])
        m = qwp_matrix(q2) @ hwp_matrix(h) @ qwp_matrix(q1)
        # Overlap |Tr(u^dag m)| / 2 == 1 iff m == e^{i phi} u
        tr_ov = abs(np.trace(u.conj().T @ m)) / 2.0
        return 1.0 - tr_ov

    best = (1e9, (0.0, 0.0, 0.0))
    for q1_0 in (0.0, 45.0, 90.0):
        for h_0 in (0.0, 22.5, 67.5):
            for q2_0 in (0.0, 45.0):
                res = minimize(loss, np.array([q1_0, h_0, q2_0]), method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-11})
                if res.fun < best[0]:
                    best = (float(res.fun), (float(res.x[0]) % 180.0, float(res.x[1]) % 180.0, float(res.x[2]) % 180.0))
                    if best[0] < 1e-9:
                        return best[1]
    return best[1]


def _build_split_step_bench(
    steps: int,
    theta1_rad: float,
    theta2_neg_rad: float,
    theta2_pos_rad: float,
    init_pol: str = "H",
    gamma_m1: float = 0.0,
    gamma_m2: float = 0.0,
    chiral_symmetric_frame: bool = False,
) -> BenchState:
    """General split-step BD optical bench supporting Hermitian, PT-symmetric, NHSE, and Chiral frames.

    If chiral_symmetric_frame is False:
      U = T_down · R_y(th2(x)) · M_2(gamma_m2) · T_up · R_y(th1) · M_1(gamma_m1)
    If chiral_symmetric_frame is True:
      U = R_y(th1/2) · T_down · R_y(th2(x)) · T_up · R_y(th1/2)
    """
    y_mid = steps + 1
    height = 2 * steps + 3
    comps: list[ComponentSpec] = [
        ComponentSpec(
            id="ppktp",
            type=ComponentType.PPKTP,
            x=0,
            y=y_mid,
            params={"spdc_mode": "heralded", "emit_dir": "E", "initial_pol": init_pol, "crystal_temp_c": 25.0, "target_temp_c": 25.0},
        ),
        ComponentSpec(id="dm", type=ComponentType.DM, x=1, y=y_mid),
        ComponentSpec(id="if", type=ComponentType.IF, x=2, y=y_mid, params={"center_nm": 810.0, "fwhm_nm": 2.5}),
    ]

    col = 3
    active_xs = {0}

    def add_ry(tag: str, xs: set[int], angle_fn) -> None:
        nonlocal col
        for xp in sorted(xs):
            deg = (-math.degrees(angle_fn(xp)) / 4.0) % 180.0
            comps.append(ComponentSpec(id=f"{tag}a_{xp}", type=ComponentType.HWP, x=col, y=y_mid + xp, params={"angle_deg": deg}))
        col += 1
        for xp in sorted(xs):
            comps.append(ComponentSpec(id=f"{tag}b_{xp}", type=ComponentType.HWP, x=col, y=y_mid + xp, params={"angle_deg": 0.0}))
        col += 1

    def add_ppbs_loss(tag: str, xs: set[int], t_h: float, t_v: float) -> None:
        nonlocal col
        for xp in sorted(xs):
            comps.append(
                ComponentSpec(
                    id=f"{tag}_{xp}",
                    type=ComponentType.PBS,
                    x=col,
                    y=y_mid + xp,
                    params={"t_h": t_h, "t_v": t_v, "beam_dump_reflected": True, "transmission": 0.995},
                )
            )
        col += 1

    for s in range(steps):
        if gamma_m1 > 0.0:
            add_ppbs_loss(f"m1_{s}", active_xs, 1.0, math.exp(-2.0 * gamma_m1))

        th1_use = theta1_rad / 2.0 if chiral_symmetric_frame else theta1_rad
        add_ry(f"r1_{s}", active_xs, lambda _x, a=th1_use: a)

        # T_up: BD(H, +1)
        after_up: set[int] = set()
        for xp in sorted(active_xs):
            comps.append(
                ComponentSpec(id=f"bdup_{s}_{xp}", type=ComponentType.BD, x=col, y=y_mid + xp, params={"displaced_pol": "H", "displacement_dir": 1})
            )
            after_up.add(xp)
            after_up.add(xp + 1)
        col += 1

        if gamma_m2 > 0.0:
            # Passive PT/NHSE complementary loss diag(e^-gamma, 1)
            add_ppbs_loss(f"m2_{s}", after_up, math.exp(-2.0 * gamma_m2), 1.0)

        add_ry(f"r2_{s}", after_up, lambda xp: theta2_pos_rad if xp >= 0 else theta2_neg_rad)

        # T_down: BD(V, -1)
        after_dn: set[int] = set()
        for xp in sorted(after_up):
            comps.append(
                ComponentSpec(id=f"bddn_{s}_{xp}", type=ComponentType.BD, x=col, y=y_mid + xp, params={"displaced_pol": "V", "displacement_dir": -1})
            )
            after_dn.add(xp)
            after_dn.add(xp - 1)
        col += 1

        if chiral_symmetric_frame:
            add_ry(f"r3_{s}", after_dn, lambda _x: theta1_rad / 2.0)

        active_xs = after_dn

    apd_x = col + 1
    for xp in range(-steps, steps + 1):
        comps.append(ComponentSpec(id=f"apd_{xp}", type=ComponentType.APD, label=f"x={xp}", x=apd_x, y=y_mid + xp))
    return parallel_walkoff_layout(BenchState(width=apd_x + 2, height=height, components=comps))


def _ry_two_hwp_angles(theta_rad: float) -> tuple[float, float]:
    """Exact optical decomposition of R_y(theta) = exp(-i (theta/2) sigma_y) via two HWPs: H(0) @ H(-theta/4)."""
    return math.degrees(-theta_rad / 4.0), 0.0


def _build_general_split_step_bench(
    steps: int,
    theta1_fn: Callable[[int, int], float],
    theta2_fn: Callable[[int, int], float],
    gamma_fn: Callable[[int, int], float] | None = None,
    phase_deg_fn: Callable[[int, int], float] | None = None,
    init_pol: str = "H",
) -> BenchState:
    """Build a real 13-device (PPKTP, DM, IF, HWP, BD, PPBS, APD) non-Hermitian split-step QW bench.

    Implements U(t) = R_2(x,t) * S_2 * G(x,t) * R_1(x,t) * S_1 on sites x in [-steps, +steps],
    where:
      - S_1 shifts |H> to x-1, |V> stays
      - S_2 shifts |V> to x+1, |H> stays
      - G(x,t) applies PPBS loss exp(-2*gamma) on |V> (or exp(+2*gamma) relative to |H> when gamma < 0)
      - phase_deg_fn(t, x) injects step/site-dependent BD relative phase (for dephasing or magnetic flux).
    """
    y0 = steps + 2
    comps: list[ComponentSpec] = [
        ComponentSpec(id="src", type=ComponentType.PPKTP, x=0, y=y0, params={"emit_dir": "E", "initial_pol": init_pol}),
        ComponentSpec(id="dm", type=ComponentType.DM, x=1, y=y0, params={"transmission_810": 1.0}),
        ComponentSpec(id="if", type=ComponentType.IF, x=2, y=y0, params={"center_nm": 810.0, "fwhm_nm": 2.0, "peak_transmission": 1.0}),
    ]
    col = 3
    for st in range(steps):
        # Active sites at start of step st: x in [-st, st]
        for x in range(-st, st + 1):
            y = y0 + x
            g = gamma_fn(st, x) if gamma_fn else 0.0
            if gamma_fn is not None:  # Install a matched transparent cube at zero-loss sites.
                th_t = 1.0 if g >= 0 else math.exp(4.0 * g)
                tv_t = math.exp(-4.0 * g) if g >= 0 else 1.0
                comps.append(
                    ComponentSpec(
                        id=f"g_{st}_{x}",
                        type=ComponentType.PBS,
                        x=col,
                        y=y,
                        params={"t_h": th_t, "t_v": tv_t, "beam_dump_reflected": True, "transmission": 1.0},
                    )
                )
            a1, b1 = _ry_two_hwp_angles(theta1_fn(st, x))
            comps.append(ComponentSpec(id=f"r1a_{st}_{x}", type=ComponentType.HWP, x=col + 1, y=y, params={"angle_deg": a1, "transmission": 1.0}))
            comps.append(ComponentSpec(id=f"r1b_{st}_{x}", type=ComponentType.HWP, x=col + 2, y=y, params={"angle_deg": b1, "transmission": 1.0}))
            ph = phase_deg_fn(st, x) if phase_deg_fn else 0.0
            comps.append(
                ComponentSpec(
                    id=f"bd1_{st}_{x}",
                    type=ComponentType.BD,
                    x=col + 3,
                    y=y,
                    params={"displaced_pol": "H", "displacement_dir": -1, "phase_offset_deg": ph, "transmission": 1.0},
                )
            )
        # After S_1 (H shifts -1), active sites span [-st-1, st]
        for x in range(-st - 1, st + 1):
            y = y0 + x
            comps.append(
                ComponentSpec(
                    id=f"bd2_{st}_{x}",
                    type=ComponentType.BD,
                    x=col + 4,
                    y=y,
                    params={"displaced_pol": "V", "displacement_dir": 1, "transmission": 1.0},
                )
            )
        # After S_2 (V shifts +1), active sites span [-st-1, st+1]
        for x in range(-st - 1, st + 2):
            y = y0 + x
            a2, b2 = _ry_two_hwp_angles(theta2_fn(st, x))
            comps.append(ComponentSpec(id=f"r2a_{st}_{x}", type=ComponentType.HWP, x=col + 5, y=y, params={"angle_deg": a2, "transmission": 1.0}))
            comps.append(ComponentSpec(id=f"r2b_{st}_{x}", type=ComponentType.HWP, x=col + 6, y=y, params={"angle_deg": b2, "transmission": 1.0}))
        col += 7

    for x in range(-steps, steps + 1):
        comps.append(ComponentSpec(id=f"apd_{x}", type=ComponentType.APD, x=col + 1, y=y0 + x))
    return BenchState(width=col + 4, height=2 * steps + 5, components=comps)


def build_p04(t, th1, th2) -> BenchState:
    y0 = 1
    comps: list[ComponentSpec] = [
        ComponentSpec(id="ppktp", type=ComponentType.PPKTP, x=0, y=y0, params={"emit_dir": "E", "initial_pol": "H"}),
        ComponentSpec(id="dm", type=ComponentType.DM, x=1, y=y0),
        ComponentSpec(id="if", type=ComponentType.IF, x=2, y=y0, params={"center_nm": 810.0, "fwhm_nm": 2.5}),
    ]
    col = 3
    active_xs = {0}
    d1 = (-math.degrees(th1) / 4.0) % 180.0
    d2 = (-math.degrees(th2) / 4.0) % 180.0
    for s in range(t):
        # R_y(th1)
        for xp in sorted(active_xs):
            comps.append(ComponentSpec(id=f"a1_{s}_{xp}", type=ComponentType.HWP, x=col, y=y0 + xp, params={"angle_deg": d1}))
        col += 1
        for xp in sorted(active_xs):
            comps.append(ComponentSpec(id=f"b1_{s}_{xp}", type=ComponentType.HWP, x=col, y=y0 + xp, params={"angle_deg": 0.0}))
        col += 1
        # BD(H, +1)
        nxt_xs: set[int] = set()
        for xp in sorted(active_xs):
            comps.append(ComponentSpec(id=f"bd_{s}_{xp}", type=ComponentType.BD, x=col, y=y0 + xp, params={"displaced_pol": "H", "displacement_dir": 1}))
            nxt_xs.add(xp)
            nxt_xs.add(xp + 1)
        col += 1
        # R_y(th2)
        for xp in sorted(nxt_xs):
            comps.append(ComponentSpec(id=f"a2_{s}_{xp}", type=ComponentType.HWP, x=col, y=y0 + xp, params={"angle_deg": d2}))
        col += 1
        for xp in sorted(nxt_xs):
            comps.append(ComponentSpec(id=f"b2_{s}_{xp}", type=ComponentType.HWP, x=col, y=y0 + xp, params={"angle_deg": 0.0}))
        col += 1
        # For intermediate steps s < t-1, dump |V> (PPBS t_h=1, t_v=0) so only surviving |H> advances!
        if s < t - 1:
            for xp in sorted(nxt_xs):
                comps.append(
                    ComponentSpec(
                        id=f"abs_{s}_{xp}",
                        type=ComponentType.PBS,
                        x=col,
                        y=y0 + xp,
                        params={"t_h": 1.0, "t_v": 0.0, "beam_dump_reflected": True, "transmission": 1.0},
                    )
                )
            col += 1
        active_xs = nxt_xs

    # At final step t, measure escaped |V> probability at every site x (compensated for passive HWP/BD/DM/IF insertion loss)
    for xp in range(t + 1):
        comps.append(ComponentSpec(id=f"apd_{xp}", type=ComponentType.APD, x=col + 1, y=y0 + xp))
    return BenchState(width=col + 3, height=t + 4, components=comps)


def build_p05(qp1, hp, qp2, qe1, he, qe2, qm1, hm, qm2) -> BenchState:
    return BenchState(
        width=16,
        height=6,
        components=[
            ComponentSpec(id="src", type=ComponentType.PPKTP, x=0, y=2, params={"emit_dir": "E", "initial_pol": "H"}),
            ComponentSpec(id="dm", type=ComponentType.DM, x=1, y=2),
            ComponentSpec(id="if", type=ComponentType.IF, x=2, y=2),
            # Prepare |psi_i(k)>
            ComponentSpec(id="p1", type=ComponentType.QWP, x=3, y=2, params={"angle_deg": qp1}),
            ComponentSpec(id="p2", type=ComponentType.HWP, x=4, y=2, params={"angle_deg": hp}),
            ComponentSpec(id="p3", type=ComponentType.QWP, x=5, y=2, params={"angle_deg": qp2}),
            # Evolve under U_f(k)^t
            ComponentSpec(id="e1", type=ComponentType.QWP, x=6, y=2, params={"angle_deg": qe1}),
            ComponentSpec(id="e2", type=ComponentType.HWP, x=7, y=2, params={"angle_deg": he}),
            ComponentSpec(id="e3", type=ComponentType.QWP, x=8, y=2, params={"angle_deg": qe2}),
            # Project onto |psi_i(k)> via V_prep^dag + PBS
            ComponentSpec(id="m1", type=ComponentType.QWP, x=9, y=2, params={"angle_deg": qm1}),
            ComponentSpec(id="m2", type=ComponentType.HWP, x=10, y=2, params={"angle_deg": hm}),
            ComponentSpec(id="m3", type=ComponentType.QWP, x=11, y=2, params={"angle_deg": qm2}),
            ComponentSpec(id="pbs", type=ComponentType.PBS, x=12, y=2, params={"orientation": "\\"}),
            ComponentSpec(id="apd_l", type=ComponentType.APD, x=14, y=2),
            ComponentSpec(id="apd_o", type=ComponentType.APD, x=12, y=4),
        ],
    )


def build_p06(pol, qv1, hv, qv2, tv_ratio, qu1, hu, qu2) -> BenchState:
    return BenchState(
        width=14,
        height=5,
        components=[
            ComponentSpec(id="s", type=ComponentType.PPKTP, x=0, y=2, params={"emit_dir": "E", "initial_pol": pol}),
            ComponentSpec(id="dm", type=ComponentType.DM, x=1, y=2),
            ComponentSpec(id="if", type=ComponentType.IF, x=2, y=2),
            ComponentSpec(id="v1", type=ComponentType.QWP, x=3, y=2, params={"angle_deg": qv1}),
            ComponentSpec(id="v2", type=ComponentType.HWP, x=4, y=2, params={"angle_deg": hv}),
            ComponentSpec(id="v3", type=ComponentType.QWP, x=5, y=2, params={"angle_deg": qv2}),
            ComponentSpec(id="ppbs", type=ComponentType.PBS, x=6, y=2, params={"t_h": 1.0, "t_v": tv_ratio, "beam_dump_reflected": True, "transmission": 0.995}),
            ComponentSpec(id="u1", type=ComponentType.QWP, x=7, y=2, params={"angle_deg": qu1}),
            ComponentSpec(id="u2", type=ComponentType.HWP, x=8, y=2, params={"angle_deg": hu}),
            ComponentSpec(id="u3", type=ComponentType.QWP, x=9, y=2, params={"angle_deg": qu2}),
            ComponentSpec(id="lens", type=ComponentType.LENS, x=10, y=2, params={"focal_length_mm": 100.0}),
            ComponentSpec(id="apd", type=ComponentType.APD, x=12, y=2),
        ],
    )


def build_p16(steps, gamma, th1_0, th2_0, dth_by_x) -> BenchState:
    xs = range(-steps, steps + 1)
    y0 = steps + 2
    comps: list[ComponentSpec] = [
        ComponentSpec(id="src", type=ComponentType.PPKTP, x=0, y=y0, params={"emit_dir": "E", "initial_pol": "R"}),
        ComponentSpec(id="dm", type=ComponentType.DM, x=1, y=y0),
        ComponentSpec(id="if", type=ComponentType.IF, x=2, y=y0, params={"center_nm": 810.0, "fwhm_nm": 2.0}),
    ]
    col = 3
    tv = math.exp(-4.0 * gamma)
    for st in range(steps):
        for x in range(-st, st + 1):
            y = y0 + x
            th1 = th1_0 + dth_by_x.get(x, 0.0)
            comps.append(
                ComponentSpec(
                    id=f"m_{st}_{x}",
                    type=ComponentType.PBS,
                    x=col,
                    y=y,
                    params={"t_h": 1.0, "t_v": tv, "beam_dump_reflected": True, "transmission": 1.0},
                )
            )
            comps.append(
                ComponentSpec(
                    id=f"r1a_{st}_{x}",
                    type=ComponentType.HWP,
                    x=col + 1,
                    y=y,
                    params={"angle_deg": math.degrees(-th1 / 4.0), "transmission": 1.0},
                )
            )
            comps.append(
                ComponentSpec(
                    id=f"r1b_{st}_{x}",
                    type=ComponentType.HWP,
                    x=col + 2,
                    y=y,
                    params={"angle_deg": 0.0, "transmission": 1.0},
                )
            )
            comps.append(
                ComponentSpec(
                    id=f"bdu_{st}_{x}",
                    type=ComponentType.BD,
                    x=col + 3,
                    y=y,
                    params={"displaced_pol": "H", "displacement_dir": 1, "transmission": 1.0},
                )
            )
        for x in range(-st, st + 2):
            y = y0 + x
            comps.append(
                ComponentSpec(
                    id=f"r2a_{st}_{x}",
                    type=ComponentType.HWP,
                    x=col + 4,
                    y=y,
                    params={"angle_deg": math.degrees(-th2_0 / 4.0), "transmission": 1.0},
                )
            )
            comps.append(
                ComponentSpec(
                    id=f"r2b_{st}_{x}",
                    type=ComponentType.HWP,
                    x=col + 5,
                    y=y,
                    params={"angle_deg": 0.0, "transmission": 1.0},
                )
            )
            comps.append(
                ComponentSpec(
                    id=f"bdd_{st}_{x}",
                    type=ComponentType.BD,
                    x=col + 6,
                    y=y,
                    params={"displaced_pol": "V", "displacement_dir": -1, "transmission": 1.0},
                )
            )
        col += 7

    for x in xs:
        comps.append(ComponentSpec(id=f"apd_{x}", type=ComponentType.APD, x=col + 1, y=y0 + x))
    return parallel_walkoff_layout(BenchState(width=col + 4, height=2 * steps + 6, components=comps))


def build_p17(t, h_ang, gamma, phi_deg) -> BenchState:
    y0 = t + 2
    comps: list[ComponentSpec] = [
        ComponentSpec(id="src", type=ComponentType.PPKTP, x=0, y=y0, params={"emit_dir": "E", "initial_pol": "R"}),
        ComponentSpec(id="dm", type=ComponentType.DM, x=1, y=y0),
        ComponentSpec(id="if", type=ComponentType.IF, x=2, y=y0, params={"center_nm": 810.0, "fwhm_nm": 2.0}),
    ]
    col = 3
    tv = math.exp(-4.0 * gamma)
    for st in range(t):
        for x in range(-st, st + 1):
            y = y0 + x
            comps.append(ComponentSpec(id=f"c1_{st}_{x}", type=ComponentType.HWP, x=col, y=y, params={"angle_deg": h_ang, "transmission": 1.0}))
            comps.append(ComponentSpec(id=f"c2_{st}_{x}", type=ComponentType.HWP, x=col + 1, y=y, params={"angle_deg": 0.0, "transmission": 1.0}))
            comps.append(ComponentSpec(id=f"m_{st}_{x}", type=ComponentType.PBS, x=col + 2, y=y, params={"t_h": 1.0, "t_v": tv, "beam_dump_reflected": True, "transmission": 1.0}))
            # S_x with spin-independent Peierls flux e^{i * x_dest * Phi}:
            # |H> shifts x -> x-1 (so destination site is x-1 -> phase = (x-1)*phi_deg)
            comps.append(
                ComponentSpec(
                    id=f"bd1_{st}_{x}",
                    type=ComponentType.BD,
                    x=col + 3,
                    y=y,
                    params={"displaced_pol": "H", "displacement_dir": -1, "phase_offset_deg": (x - 1) * phi_deg, "transmission": 1.0},
                )
            )
        for x in range(-st - 1, st + 1):
            y = y0 + x
            # |V> shifts x -> x+1 (destination site is x+1 -> phase = (x+1)*phi_deg)
            comps.append(
                ComponentSpec(
                    id=f"bd2_{st}_{x}",
                    type=ComponentType.BD,
                    x=col + 4,
                    y=y,
                    params={"displaced_pol": "V", "displacement_dir": 1, "phase_offset_deg": (x + 1) * phi_deg, "transmission": 1.0},
                )
            )
        col += 5
    for x in range(-t, t + 1):
        comps.append(ComponentSpec(id=f"apd_{x}", type=ComponentType.APD, x=col + 1, y=y0 + x))
    return BenchState(width=col + 4, height=2 * t + 6, components=comps)


def build_p19(t, h_ang, gamma) -> BenchState:
    y0 = t + 2
    comps: list[ComponentSpec] = [
        ComponentSpec(id="src", type=ComponentType.PPKTP, x=0, y=y0, params={"emit_dir": "E", "initial_pol": "R"}),
        ComponentSpec(id="dm", type=ComponentType.DM, x=1, y=y0),
        ComponentSpec(id="if", type=ComponentType.IF, x=2, y=y0, params={"center_nm": 810.0, "fwhm_nm": 2.0}),
    ]
    col = 3
    tv = math.exp(-4.0 * gamma)
    for st in range(t):
        for x in range(-st, st + 1):
            y = y0 + x
            comps.append(ComponentSpec(id=f"c1_{st}_{x}", type=ComponentType.HWP, x=col, y=y, params={"angle_deg": h_ang, "transmission": 1.0}))
            comps.append(ComponentSpec(id=f"c2_{st}_{x}", type=ComponentType.HWP, x=col + 1, y=y, params={"angle_deg": 0.0, "transmission": 1.0}))
            if gamma > 0:
                comps.append(ComponentSpec(id=f"m_{st}_{x}", type=ComponentType.PBS, x=col + 2, y=y, params={"t_h": 1.0, "t_v": tv, "beam_dump_reflected": True, "transmission": 1.0}))
            comps.append(ComponentSpec(id=f"bd1_{st}_{x}", type=ComponentType.BD, x=col + 3, y=y, params={"displaced_pol": "H", "displacement_dir": -1, "transmission": 1.0}))
        for x in range(-st - 1, st + 1):
            y = y0 + x
            comps.append(ComponentSpec(id=f"bd2_{st}_{x}", type=ComponentType.BD, x=col + 4, y=y, params={"displaced_pol": "V", "displacement_dir": 1, "transmission": 1.0}))
        col += 5
    for x in range(-t, t + 1):
        comps.append(ComponentSpec(id=f"apd_{x}", type=ComponentType.APD, x=col + 1, y=y0 + x))
    return BenchState(width=col + 4, height=2 * t + 6, components=comps)


def build_p20(t_prev, x0, tv, th_l, th1_r, th2_r) -> BenchState:
    y0 = 6
    comps: list[ComponentSpec] = [
        ComponentSpec(id="src", type=ComponentType.PPKTP, x=0, y=y0 + x0, params={"emit_dir": "E", "initial_pol": "H"}),
        ComponentSpec(id="dm", type=ComponentType.DM, x=1, y=y0 + x0, params={"transmission_810": 1.0}),
        ComponentSpec(id="if", type=ComponentType.IF, x=2, y=y0 + x0, params={"center_nm": 810.0, "fwhm_nm": 2.0, "peak_transmission": 1.0}),
    ]
    col = 3
    active_min, active_max = x0, x0
    for st in range(t_prev):
        # U = R(th2/2) S R(th1/2) L(gamma)
        for x in range(active_min, active_max + 1):
            y = y0 + x
            th1 = th_l if x <= 0 else th1_r
            comps.append(ComponentSpec(id=f"l_{st}_{x}", type=ComponentType.PBS, x=col, y=y, params={"t_h": 1.0, "t_v": tv, "beam_dump_reflected": True, "transmission": 1.0}))
            comps.append(ComponentSpec(id=f"r1a_{st}_{x}", type=ComponentType.HWP, x=col + 1, y=y, params={"angle_deg": math.degrees(-th1 / 4.0), "transmission": 1.0}))
            comps.append(ComponentSpec(id=f"r1b_{st}_{x}", type=ComponentType.HWP, x=col + 2, y=y, params={"angle_deg": 0.0, "transmission": 1.0}))
            comps.append(ComponentSpec(id=f"bd1_{st}_{x}", type=ComponentType.BD, x=col + 3, y=y, params={"displaced_pol": "H", "displacement_dir": -1, "transmission": 1.0}))
        for x in range(active_min - 1, active_max + 1):
            y = y0 + x
            comps.append(ComponentSpec(id=f"bd2_{st}_{x}", type=ComponentType.BD, x=col + 4, y=y, params={"displaced_pol": "V", "displacement_dir": 1, "transmission": 1.0}))
        active_min -= 1
        active_max += 1
        for x in range(active_min, active_max + 1):
            y = y0 + x
            th2 = th_l if x <= 0 else th2_r
            comps.append(ComponentSpec(id=f"r2a_{st}_{x}", type=ComponentType.HWP, x=col + 5, y=y, params={"angle_deg": math.degrees(-th2 / 4.0), "transmission": 1.0}))
            comps.append(ComponentSpec(id=f"r2b_{st}_{x}", type=ComponentType.HWP, x=col + 6, y=y, params={"angle_deg": 0.0, "transmission": 1.0}))
        col += 7
    for x in range(active_min, active_max + 1):
        if 0 <= y0 + x < 20:
            comps.append(ComponentSpec(id=f"apd_{x}", type=ComponentType.APD, x=col + 1, y=y0 + x))
    return BenchState(width=col + 4, height=20, components=comps)


def build_p22(steps, tv, th_fix, th_var) -> BenchState:
    y0 = steps + 2
    comps: list[ComponentSpec] = [
        ComponentSpec(id="src", type=ComponentType.PPKTP, x=0, y=y0, params={"emit_dir": "E", "initial_pol": "V"}),
        ComponentSpec(id="dm", type=ComponentType.DM, x=1, y=y0),
        ComponentSpec(id="if", type=ComponentType.IF, x=2, y=y0, params={"center_nm": 810.0, "fwhm_nm": 2.0}),
    ]
    col = 3
    for st in range(steps):
        # U = R(th1/2) S R(th2/2) Gamma(gamma), left x<=0: (th1=th_fix, th2=th_var), right x>0: (th1=th_var, th2=th_fix)
        for x in range(-st, st + 1):
            y = y0 + x
            th2 = th_var if x <= 0 else th_fix
            comps.append(ComponentSpec(id=f"g_{st}_{x}", type=ComponentType.PBS, x=col, y=y, params={"t_h": 1.0, "t_v": tv, "beam_dump_reflected": True, "transmission": 1.0}))
            comps.append(ComponentSpec(id=f"r2a_{st}_{x}", type=ComponentType.HWP, x=col + 1, y=y, params={"angle_deg": math.degrees(-th2 / 4.0), "transmission": 1.0}))
            comps.append(ComponentSpec(id=f"r2b_{st}_{x}", type=ComponentType.HWP, x=col + 2, y=y, params={"angle_deg": 0.0, "transmission": 1.0}))
            comps.append(ComponentSpec(id=f"bd1_{st}_{x}", type=ComponentType.BD, x=col + 3, y=y, params={"displaced_pol": "H", "displacement_dir": -1, "transmission": 1.0}))
        for x in range(-st - 1, st + 1):
            y = y0 + x
            comps.append(ComponentSpec(id=f"bd2_{st}_{x}", type=ComponentType.BD, x=col + 4, y=y, params={"displaced_pol": "V", "displacement_dir": 1, "transmission": 1.0}))
        for x in range(-st - 1, st + 2):
            y = y0 + x
            th1 = th_fix if x <= 0 else th_var
            comps.append(ComponentSpec(id=f"r1a_{st}_{x}", type=ComponentType.HWP, x=col + 5, y=y, params={"angle_deg": math.degrees(-th1 / 4.0), "transmission": 1.0}))
            comps.append(ComponentSpec(id=f"r1b_{st}_{x}", type=ComponentType.HWP, x=col + 6, y=y, params={"angle_deg": 0.0, "transmission": 1.0}))
        col += 7
    for x in range(-steps, steps + 1):
        comps.append(ComponentSpec(id=f"apd_{x}", type=ComponentType.APD, x=col + 1, y=y0 + x))
    return BenchState(width=col + 4, height=2 * steps + 6, components=comps)


def floquet_coin(k: float, t1: float, t2: float) -> np.ndarray:
    def ry(th):
        return np.array([[math.cos(th / 2.0), -math.sin(th / 2.0)], [math.sin(th / 2.0), math.cos(th / 2.0)]], dtype=np.complex128)
    s1 = np.array([[np.exp(-1j * k), 0.0], [0.0, 1.0]], dtype=np.complex128)
    s2 = np.array([[1.0, 0.0], [0.0, np.exp(1j * k)]], dtype=np.complex128)
    return ry(t1 / 2.0) @ s2 @ ry(t2) @ s1 @ ry(t1 / 2.0)

def build_bell_collective_bench(bell_state: str) -> BenchState:
    # Preparation of Path (0=y2, 1=y3) ⊗ Pol (H, V) Bell states:
    # Start at y=2 with |H>, HWP(22.5°) -> (|H>+|V>)/√2 -> BD1(V,+1) -> (|0,H> + |1,V>)/√2 = |Phi+>!
    # Local ops on y=3 convert |Phi+> into all 4 Bell states:
    #   Phi+: no op on y=3 -> (|0,H> + |1,V>)/√2
    #   Phi-: HWP(0°) on y=3 flips |V> -> -|V> => (|0,H> - |1,V>)/√2
    #   Psi+: HWP(45°) on y=3 flips |V> -> |H>, wait: need |0,V> + |1,H>:
    #         HWP(45°) on BOTH y=2 and y=3 gives (|0,V> + |1,H>)/√2 = |Psi+>!
    #   Psi-: HWP(45°) on y=2, HWP(-45°)? HWP(45°) on y=2 (|H>->|V>) and HWP(45°)+HWP(0°) on y=3 (|V>->|H>->+|H>):
    #         use BD phase 180° on y=2->y=3 for minus sign!
    comps: list[ComponentSpec] = [
        ComponentSpec(id="src", type=ComponentType.PPKTP, x=0, y=2, params={"emit_dir": "E", "initial_pol": "H"}),
        ComponentSpec(id="dm", type=ComponentType.DM, x=1, y=2),
        ComponentSpec(id="if", type=ComponentType.IF, x=2, y=2, params={"center_nm": 810.0, "fwhm_nm": 2.5}),
        ComponentSpec(id="prep_h", type=ComponentType.HWP, x=3, y=2, params={"angle_deg": 22.5}),
        ComponentSpec(
            id="prep_bd",
            type=ComponentType.BD,
            x=4,
            y=2,
            params={"displaced_pol": "V", "displacement_dir": 1, "phase_offset_deg": 180.0 if bell_state in ("phi_minus", "psi_minus") else 0.0},
        ),
    ]
    if bell_state in ("psi_plus", "psi_minus"):
        comps.append(ComponentSpec(id="p_sw2", type=ComponentType.HWP, x=5, y=2, params={"angle_deg": 45.0}))
        comps.append(ComponentSpec(id="p_sw3", type=ComponentType.HWP, x=5, y=3, params={"angle_deg": 45.0}))

    comps.extend(
        [
            # Disentangling CNOT stage: y=2 BD(V, +1) sends |0,V> down to y=3; y=3 BD(V, -1) sends |1,V> up to y=2!
            ComponentSpec(id="cnot_2", type=ComponentType.BD, x=7, y=2, params={"displaced_pol": "V", "displacement_dir": 1}),
            ComponentSpec(id="cnot_3", type=ComponentType.BD, x=7, y=3, params={"displaced_pol": "V", "displacement_dir": -1}),
            # Hadamard Bell readout stage on y=2 (Phi±) and y=3 (Psi±)
            ComponentSpec(id="h_phi", type=ComponentType.HWP, x=8, y=2, params={"angle_deg": 22.5}),
            ComponentSpec(id="h_psi", type=ComponentType.HWP, x=8, y=3, params={"angle_deg": 22.5}),
            # Polarization separation onto 4 distinct APDs!
            ComponentSpec(id="ro_phi", type=ComponentType.BD, x=9, y=2, params={"displaced_pol": "V", "displacement_dir": -1}),
            ComponentSpec(id="ro_psi", type=ComponentType.BD, x=9, y=3, params={"displaced_pol": "V", "displacement_dir": 1}),
            ComponentSpec(id="apd_phi_minus", type=ComponentType.APD, label="Φ⁻", x=12, y=1),
            ComponentSpec(id="apd_phi_plus", type=ComponentType.APD, label="Φ⁺", x=12, y=2),
            ComponentSpec(id="apd_psi_plus", type=ComponentType.APD, label="Ψ⁺", x=12, y=3),
            ComponentSpec(id="apd_psi_minus", type=ComponentType.APD, label="Ψ⁻", x=12, y=4),
        ]
    )
    # At the Phi output, the two components accumulated oo versus ee.
    # Two opposed H-displacing crystals give H two extraordinary traversals
    # and V two ordinary traversals, restoring both polarization and rail.
    for c in comps:
        if c.x >= 8:
            c.x += 2
    for x, y, direction in [(8, 2, -1), (9, 1, 1), (9, 2, 1)]:
        comps.append(ComponentSpec(id=f"echo_{x}_{y}", type=ComponentType.BD, x=x, y=y,
                                   params={"displaced_pol": "H", "displacement_dir": direction}))
    return BenchState(width=16, height=6, components=comps)
