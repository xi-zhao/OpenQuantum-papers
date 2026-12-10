"""Coherent multi-path quantum optics propagation engine for all 13 lab devices.

Single source of truth for:
  - Headless Python / Gymnasium / MCP RLVR rollouts
  - Interactive Web Optical Bench GUI visualization & live APD counting
  - Anti-reward-hacking exact density-matrix & energy-conservation auditing
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np

from liangguang.core.catalog import get_component_meta
from liangguang.core.types import (
    APDReadout,
    BeamSegment,
    BenchState,
    CHSHMeasurement,
    CoincidenceEntry,
    ComponentSpec,
    ComponentType,
    Direction,
    SimulationResult,
    StokesVector,
    WaveplateScanPoint,
    WaveplateScanResult,
)
from liangguang.physics.jones import (
    PAULI_I,
    bd_displace_matrix,
    bd_pass_matrix,
    bell_state_vector,
    bloch_to_rho,
    compute_chsh_from_rho,
    concurrence_two_qubit,
    fiber_birefringence_matrix,
    horodecki_chsh_max,
    hwp_matrix,
    jones_to_stokes,
    pbs_reflect_matrix,
    pbs_transmit_matrix,
    qwp_matrix,
    rho_to_stokes,
    state_vector,
    uhlmann_fidelity,
)

# 45-degree reflection map for "/" and "\" mirror/splitter planes
REFLECT_SLASH: dict[Direction, Direction] = {
    Direction.E: Direction.N,
    Direction.N: Direction.E,
    Direction.W: Direction.S,
    Direction.S: Direction.W,
}

REFLECT_BACKSLASH: dict[Direction, Direction] = {
    Direction.E: Direction.S,
    Direction.S: Direction.E,
    Direction.W: Direction.N,
    Direction.N: Direction.W,
}


def reflect_dir(d: Direction, orientation: str) -> Direction:
    return REFLECT_SLASH[d] if orientation == "/" else REFLECT_BACKSLASH[d]


def bd_displacement_delta(d: Direction, displacement_dir: int) -> tuple[int, int]:
    """Lateral displacement vector applied by a Beam Displacer along propagation step."""
    sign = 1 if int(displacement_dir) >= 0 else -1
    if d == Direction.E:
        return (1, sign)
    if d == Direction.W:
        return (-1, sign)
    if d == Direction.S:
        return (sign, 1)
    return (sign, -1)


@dataclass
class _WavePacket:
    """Coherent optical path carrying a 2x2 Jones transfer matrix from source."""

    x: int
    y: int
    direction: Direction
    arm: str  # "signal" | "idler"
    transfer: np.ndarray  # 2x2 complex transfer matrix
    path_len_cells: float = 0.0
    pump_rate_hz: float = 0.0
    coherence: float = 0.72  # Broadband SPDC coherence before narrowband IF
    mode_quality: float = 1.0  # Gaussian transverse mode overlap quality
    has_dm: bool = False
    has_if: bool = False
    has_lens: bool = False
    waist_error: float = 0.35  # Baseline waist mismatch before Lens matching
    hops: int = 0


@dataclass
class _DetectorAccumulator:
    """Collects all coherent & partially coherent paths incident on one APD."""

    comp: ComponentSpec
    arm: str = "signal"
    packets: list[_WavePacket] = field(default_factory=list)
    pump_rate_hz: float = 0.0


def _pol_classification(s0: float, s1: float, s2: float, s3: float, pump_ratio: float) -> tuple[str, float, float]:
    if pump_ratio > 0.45:
        return "PUMP", 0.5, 0.5
    h_frac = max(0.0, min(1.0, 0.5 * (1.0 + s1)))
    v_frac = 1.0 - h_frac
    if h_frac >= 0.88:
        return "H", h_frac, v_frac
    if v_frac >= 0.88:
        return "V", h_frac, v_frac
    return "SUPER", h_frac, v_frac


def _get_param(comp: ComponentSpec, key: str, default=None):
    if key in comp.params:
        return comp.params[key]
    meta = get_component_meta(comp.type)
    if key in meta.default_params:
        return meta.default_params[key]
    return default


def _dead_time_rate(true_rate_hz: float, dead_time_ns: float) -> float:
    """Non-paralyzable APD dead-time saturation model R_obs = R / (1 + R * tau_d)."""
    tau_s = max(0.0, dead_time_ns) * 1e-9
    return true_rate_hz / (1.0 + true_rate_hz * tau_s)


class QuantumOpticsEngine:
    """Deterministic coherent quantum optics simulator with seeded Poisson photon counting."""

    def __init__(self, max_hops: int = 128, intensity_cutoff: float = 1e-8) -> None:
        self.max_hops = max_hops
        self.intensity_cutoff = intensity_cutoff

    def simulate(
        self,
        bench: BenchState,
        seed: int = 42,
        integration_time_s: float | None = None,
        deterministic_counts: bool = False,
    ) -> SimulationResult:
        rng = np.random.default_rng(seed)
        int_time = float(integration_time_s if integration_time_s is not None else bench.integration_time_s)
        int_time = max(1e-4, int_time)

        grid: dict[tuple[int, int], ComponentSpec] = {}
        sources: list[ComponentSpec] = []
        apds: list[ComponentSpec] = []
        warnings: list[str] = []

        for comp in bench.components:
            pos = (comp.x, comp.y)
            if pos in grid:
                warnings.append(f"组件重叠于 ({comp.x}, {comp.y}): {grid[pos].id} 与 {comp.id}")
            grid[pos] = comp
            if comp.type == ComponentType.PPKTP:
                sources.append(comp)
            elif comp.type == ComponentType.APD:
                apds.append(comp)

        if not sources:
            warnings.append("实验台上未放置 PPKTP 光源，无法产生光子流。")
            return SimulationResult(
                spdc_mode="heralded",
                apds=[
                    APDReadout(
                        detector_id=a.id,
                        label=a.label or a.id,
                        x=a.x,
                        y=a.y,
                        dark_count_hz=float(_get_param(a, "dark_count_hz", 150.0)),
                        total_rate_hz=float(_get_param(a, "dark_count_hz", 150.0)),
                        counts=int(
                            round(float(_get_param(a, "dark_count_hz", 150.0)) * int_time)
                            if deterministic_counts
                            else rng.poisson(float(_get_param(a, "dark_count_hz", 150.0)) * int_time)
                        ),
                        integration_time_s=int_time,
                    )
                    for a in apds
                ],
                warnings=warnings,
            )

        # Primary PPKTP source determines mode & input quantum state
        src = sources[0]
        spdc_mode = str(_get_param(src, "spdc_mode", "heralded")).lower()
        pair_rate_hz = float(_get_param(src, "pair_rate_hz", 50000.0))
        pump_power_mw = float(_get_param(src, "pump_power_mw", 10.0))
        # Scale pair rate realistically with pump power relative to 10 mW nominal
        effective_pair_rate = pair_rate_hz * (pump_power_mw / 10.0)
        pump_leakage_base = float(_get_param(src, "pump_leakage_hz", 45000.0)) * (pump_power_mw / 10.0)
        if "pump_leakage_override_hz" in src.hidden_params:
            pump_leakage_base = float(src.hidden_params["pump_leakage_override_hz"])

        # Crystal quasi-phase-matching temperature physics
        temp_c = float(_get_param(src, "crystal_temp_c", 25.0))
        target_temp = float(_get_param(src, "target_temp_c", 25.0)) + float(
            src.hidden_params.get("temp_offset_c", 0.0)
        )
        delta_t = temp_c - target_temp
        crystal_vis = math.exp(-0.5 * (delta_t / 2.2) ** 2)
        crystal_phase_rad = math.radians(38.0 * delta_t + float(src.hidden_params.get("phase_fault_deg", 0.0)))

        # Build input single-qubit or two-qubit density matrix
        rho_in_single = self._build_single_input_rho(src, crystal_vis, crystal_phase_rad)
        rho_in_two = self._build_two_photon_input_rho(src, crystal_vis, crystal_phase_rad)

        # Seed initial wave packets from PPKTP source
        initial_packets: list[_WavePacket] = []
        emit_dir = Direction(str(_get_param(src, "emit_dir", "E")))
        dx, dy = emit_dir.delta()
        nx, ny = src.x + dx, src.y + dy
        if 0 <= nx < bench.width and 0 <= ny < bench.height:
            initial_packets.append(
                _WavePacket(
                    x=nx,
                    y=ny,
                    direction=emit_dir,
                    arm="signal",
                    transfer=np.eye(2, dtype=np.complex128),
                    path_len_cells=1.0,
                    pump_rate_hz=pump_leakage_base,
                    coherence=0.74 * crystal_vis,
                    mode_quality=float(src.hidden_params.get("initial_mode_quality", 1.0)),
                )
            )

        if spdc_mode == "entangled":
            idler_dir = Direction(str(_get_param(src, "idler_dir", "S")))
            idx, idy = idler_dir.delta()
            inx, iny = src.x + idx, src.y + idy
            if 0 <= inx < bench.width and 0 <= iny < bench.height:
                initial_packets.append(
                    _WavePacket(
                        x=inx,
                        y=iny,
                        direction=idler_dir,
                        arm="idler",
                        transfer=np.eye(2, dtype=np.complex128),
                        path_len_cells=1.0,
                        pump_rate_hz=pump_leakage_base * 0.7,
                        coherence=0.74 * crystal_vis,
                        mode_quality=float(src.hidden_params.get("initial_mode_quality", 1.0)),
                    )
                )

        # Trace initial segments leaving PPKTP
        beam_map: dict[tuple[float, float, float, float, str], dict] = {}
        self._record_beam(
            beam_map,
            src.x,
            src.y,
            src.x + dx,
            src.y + dy,
            "signal",
            np.eye(2, dtype=np.complex128),
            rho_in_single if spdc_mode != "entangled" else 0.5 * PAULI_I,
            pump_leakage_base / max(effective_pair_rate, 1.0),
            0.74 * crystal_vis,
        )
        if spdc_mode == "entangled":
            idler_dir = Direction(str(_get_param(src, "idler_dir", "S")))
            idx, idy = idler_dir.delta()
            self._record_beam(
                beam_map,
                src.x,
                src.y,
                src.x + idx,
                src.y + idy,
                "idler",
                np.eye(2, dtype=np.complex128),
                0.5 * PAULI_I,
                (pump_leakage_base * 0.7) / max(effective_pair_rate, 1.0),
                0.74 * crystal_vis,
            )

        # Wavefront propagation with coherent merging at identical (x, y, dir, arm, has_if)
        detectors: dict[str, _DetectorAccumulator] = {
            a.id: _DetectorAccumulator(comp=a, arm=str(_get_param(a, "arm", "auto")))
            for a in apds
        }

        frontier: list[_WavePacket] = initial_packets
        max_transfer_norm = 1.0

        for _hop in range(self.max_hops):
            if not frontier:
                break
            next_layer: list[_WavePacket] = []

            # Coherently merge packets entering the same cell & direction on the same arm
            merged_buckets: dict[tuple[int, int, Direction, str], list[_WavePacket]] = {}
            for pkt in frontier:
                if not (0 <= pkt.x < bench.width and 0 <= pkt.y < bench.height):
                    continue
                norm_sq = float(np.real(np.trace(pkt.transfer.conj().T @ pkt.transfer))) * 0.5
                if norm_sq < self.intensity_cutoff:
                    continue
                key = (pkt.x, pkt.y, pkt.direction, pkt.arm)
                merged_buckets.setdefault(key, []).append(pkt)

            for (cx, cy, cdir, arm), group in merged_buckets.items():
                comp = grid.get((cx, cy))
                if comp is not None and comp.type == ComponentType.APD:
                    acc = detectors[comp.id]
                    if acc.arm == "auto":
                        acc.arm = arm
                    acc.packets.extend(group)
                    acc.pump_rate_hz += sum(p.pump_rate_hz for p in group)
                    continue

                # If multiple coherent paths meet at a cell, propagate each cleanly (or merge if identical coherence)
                # Merging packets with same (has_dm, has_if, has_lens, round(coherence, 3)) preserves exact interference
                # while keeping exponential blowup bounded in multi-step BD quantum walks!
                sub_buckets: dict[tuple[bool, bool, bool, int], _WavePacket] = {}
                for p in group:
                    skey = (p.has_dm, p.has_if, p.has_lens, int(round(p.coherence * 200)))
                    if skey not in sub_buckets:
                        sub_buckets[skey] = copy.deepcopy(p)
                    else:
                        existing = sub_buckets[skey]
                        existing.transfer = existing.transfer + p.transfer
                        existing.pump_rate_hz += p.pump_rate_hz
                        existing.mode_quality = min(existing.mode_quality, p.mode_quality)
                        existing.path_len_cells = 0.5 * (existing.path_len_cells + p.path_len_cells)

                for pkt in sub_buckets.values():
                    # Check spectral norm for energy conservation audit
                    sv = float(np.linalg.svd(pkt.transfer, compute_uv=False)[0])
                    if sv > max_transfer_norm:
                        max_transfer_norm = sv

                    out_packets = self._step_packet(pkt, comp, bench)
                    for op in out_packets:
                        self._record_beam(
                            beam_map,
                            cx,
                            cy,
                            op.x,
                            op.y,
                            op.arm,
                            op.transfer,
                            rho_in_single if spdc_mode != "entangled" else 0.5 * PAULI_I,
                            op.pump_rate_hz / max(effective_pair_rate, 1.0),
                            op.coherence,
                        )
                        if 0 <= op.x < bench.width and 0 <= op.y < bench.height:
                            next_layer.append(op)

            frontier = next_layer

        # Evaluate each APD readout
        apd_readouts: list[APDReadout] = []
        apd_effective_transfers: dict[str, tuple[str, np.ndarray, float]] = {}
        total_detected_prob = 0.0
        total_pump_leakage = 0.0
        total_signal_rate = 0.0
        weighted_vis_num = 0.0
        weighted_vis_den = 0.0
        rho_out_accum = np.zeros((2, 2), dtype=np.complex128)

        for comp in apds:
            acc = detectors[comp.id]
            base_qe = float(_get_param(comp, "quantum_efficiency", 0.65))
            rel_eff = float(_get_param(comp, "rel_efficiency", 1.0)) * float(
                comp.hidden_params.get("rel_efficiency", 1.0)
            )
            qe = max(0.01, min(1.0, base_qe * rel_eff))
            dark_hz = float(_get_param(comp, "dark_count_hz", 150.0))
            dead_ns = float(_get_param(comp, "dead_time_ns", 50.0))

            rho_local, m_coh, vis_local = self._combine_detector_packets(
                acc.packets,
                rho_in_single if spdc_mode != "entangled" else 0.5 * PAULI_I,
            )
            prob = float(np.real(np.trace(rho_local)))
            prob = max(0.0, min(1.0, prob))
            h_prob = float(max(0.0, np.real(rho_local[0, 0])))
            v_prob = float(max(0.0, np.real(rho_local[1, 1])))
            stokes = rho_to_stokes(rho_local)

            # Extract representative Jones vector (dominant eigenstate of rho_local)
            jones_re_im = self._dominant_jones_re_im(rho_local)

            sig_rate = effective_pair_rate * prob * qe
            pump_rate = acc.pump_rate_hz * qe
            raw_total = sig_rate + pump_rate + dark_hz
            obs_total = _dead_time_rate(raw_total, dead_ns)
            expected_counts = max(0.0, obs_total * int_time)
            sampled_counts = (
                int(round(expected_counts))
                if deterministic_counts
                else int(rng.poisson(min(expected_counts, 1e9)))
            )

            apd_readouts.append(
                APDReadout(
                    detector_id=comp.id,
                    label=comp.label or comp.id,
                    x=comp.x,
                    y=comp.y,
                    arm=acc.arm,
                    exact_prob=round(prob, 8),
                    h_prob=round(h_prob, 8),
                    v_prob=round(v_prob, 8),
                    signal_rate_hz=round(sig_rate, 3),
                    pump_leakage_hz=round(pump_rate, 3),
                    dark_count_hz=round(dark_hz, 3),
                    total_rate_hz=round(obs_total, 3),
                    counts=sampled_counts,
                    integration_time_s=int_time,
                    visibility_local=round(vis_local, 6),
                    stokes=stokes,
                    jones_re_im=jones_re_im,
                )
            )
            apd_effective_transfers[comp.id] = (acc.arm, m_coh, vis_local)

            if acc.arm == "signal" or spdc_mode != "entangled":
                total_detected_prob += prob
                rho_out_accum += rho_local
            total_pump_leakage += pump_rate
            total_signal_rate += sig_rate
            if prob > 1e-6:
                weighted_vis_num += prob * vis_local
                weighted_vis_den += prob

        # Normalize global single-qubit output density matrix (for QST / state-prep verification)
        single_rho_norm = (
            rho_out_accum / float(np.real(np.trace(rho_out_accum)))
            if float(np.real(np.trace(rho_out_accum))) > 1e-12
            else 0.5 * PAULI_I
        )
        purity = float(np.real(np.trace(single_rho_norm @ single_rho_norm)))
        global_vis = (weighted_vis_num / weighted_vis_den) if weighted_vis_den > 1e-9 else crystal_vis

        # Two-photon coincidences & entanglement analytics in entangled mode
        coincidences: list[CoincidenceEntry] = []
        two_qubit_rho = np.zeros((4, 4), dtype=np.complex128)
        concurrence = 0.0
        bell_fid_psi_m = 0.0
        bell_fid_phi_p = 0.0
        chsh_exact = 0.0

        if spdc_mode == "entangled":
            sig_apds = [r for r in apd_readouts if r.arm == "signal"]
            idl_apds = [r for r in apd_readouts if r.arm == "idler"]
            tau_c = bench.coincidence_window_ns * 1e-9

            # Compute effective two-photon state arriving at the analysis stations
            # (taking the pre-PBS / combined optical channel on each arm)
            m_sig_total = np.zeros((2, 2), dtype=np.complex128)
            m_idl_total = np.zeros((2, 2), dtype=np.complex128)
            vis_sig_list: list[float] = []
            vis_idl_list: list[float] = []

            for ra in sig_apds:
                _, ma, va = apd_effective_transfers[ra.detector_id]
                m_sig_total += ma
                if ra.exact_prob > 1e-5:
                    vis_sig_list.append(va)
            for rb in idl_apds:
                _, mb, vb = apd_effective_transfers[rb.detector_id]
                m_idl_total += mb
                if rb.exact_prob > 1e-5:
                    vis_idl_list.append(vb)

            # Effective joint visibility from both arms
            v_s = float(np.mean(vis_sig_list)) if vis_sig_list else crystal_vis
            v_i = float(np.mean(vis_idl_list)) if vis_idl_list else crystal_vis
            v_joint = max(0.0, min(1.0, v_s * v_i))
            rho_ab_vis = v_joint * rho_in_two + (1.0 - v_joint) * (0.25 * np.eye(4, dtype=np.complex128))

            for ra in sig_apds:
                _, ma, va = apd_effective_transfers[ra.detector_id]
                qe_a = float(_get_param(grid[(ra.x, ra.y)], "quantum_efficiency", 0.65))
                for rb in idl_apds:
                    _, mb, vb = apd_effective_transfers[rb.detector_id]
                    qe_b = float(_get_param(grid[(rb.x, rb.y)], "quantum_efficiency", 0.65))
                    op = np.kron(ma, mb)
                    # Local joint visibility between this pair of paths
                    vj = max(0.0, min(1.0, va * vb))
                    rho_pair = vj * rho_in_two + (1.0 - vj) * (0.25 * np.eye(4, dtype=np.complex128))
                    c_prob = float(np.real(np.trace(op @ rho_pair @ op.conj().T)))
                    c_prob = max(0.0, min(1.0, c_prob))
                    true_c_rate = effective_pair_rate * c_prob * qe_a * qe_b
                    acc_rate = ra.total_rate_hz * rb.total_rate_hz * tau_c
                    exp_c = max(0.0, (true_c_rate + acc_rate) * int_time)
                    c_counts = (
                        int(round(exp_c))
                        if deterministic_counts
                        else int(rng.poisson(min(exp_c, 1e9)))
                    )
                    coincidences.append(
                        CoincidenceEntry(
                            apd_a=ra.detector_id,
                            apd_b=rb.detector_id,
                            exact_prob=round(c_prob, 8),
                            true_rate_hz=round(true_c_rate, 3),
                            accidental_rate_hz=round(acc_rate, 3),
                            counts=c_counts,
                        )
                    )

            # Reconstruct the transmitted 2-qubit density matrix across Signal & Idler arms
            # (If PBS splits each arm into 2 APDs, sum of projectors reconstructs the channel before PBS!)
            if np.linalg.norm(m_sig_total) > 1e-6 and np.linalg.norm(m_idl_total) > 1e-6:
                op_tot = np.kron(m_sig_total, m_idl_total)
                raw_two = op_tot @ rho_ab_vis @ op_tot.conj().T
                tr_two = float(np.real(np.trace(raw_two)))
                if tr_two > 1e-12:
                    two_qubit_rho = raw_two / tr_two
                else:
                    two_qubit_rho = rho_ab_vis
                concurrence = concurrence_two_qubit(two_qubit_rho)
                psi_m = bell_state_vector("psi_minus")
                phi_p = bell_state_vector("phi_plus")
                bell_fid_psi_m = uhlmann_fidelity(two_qubit_rho, np.outer(psi_m, psi_m.conj()))
                bell_fid_phi_p = uhlmann_fidelity(two_qubit_rho, np.outer(phi_p, phi_p.conj()))
                # Accidental coincidence degradation factor on CHSH
                total_true_c = sum(c.true_rate_hz for c in coincidences)
                total_acc_c = sum(c.accidental_rate_hz for c in coincidences)
                snr_factor = total_true_c / max(total_true_c + total_acc_c, 1e-9)
                chsh_raw = horodecki_chsh_max(two_qubit_rho)
                chsh_exact = chsh_raw * snr_factor

        # Pump suppression & SNR diagnostics
        total_bg = total_pump_leakage + sum(r.dark_count_hz for r in apd_readouts)
        snr_linear = total_signal_rate / max(total_bg, 1.0)
        snr_db = 10.0 * math.log10(max(snr_linear, 1e-6))
        pump_suppression_ok = total_pump_leakage < max(1200.0, 0.05 * max(total_signal_rate, 1000.0))
        if not pump_suppression_ok:
            warnings.append(
                f"检测到 405 nm 泵浦光严重泄漏 ({total_pump_leakage:.0f} cps)，请检查二向色镜 (DM) 与窄带滤波片 (IF)。"
            )
        if global_vis < 0.85 and total_detected_prob > 0.05:
            warnings.append(
                f"光子干涉可见度偏低 (V = {global_vis * 100:.1f}%)，可能缺少窄带滤波片 (IF)、存在晶体温漂或空间模式失配。"
            )

        energy_conserved = (total_detected_prob <= 1.0 + 1e-6) and (max_transfer_norm <= 1.0 + 1e-6)

        beams = [BeamSegment(**b) for b in beam_map.values()]

        return SimulationResult(
            spdc_mode=spdc_mode,
            beams=beams,
            apds=apd_readouts,
            coincidences=coincidences,
            total_detected_prob=round(total_detected_prob, 8),
            energy_conserved=energy_conserved,
            max_transfer_norm=round(max_transfer_norm, 8),
            global_visibility=round(global_vis, 6),
            pump_suppression_ok=pump_suppression_ok,
            pump_leakage_total_hz=round(total_pump_leakage, 3),
            snr_db=round(snr_db, 3),
            single_qubit_rho_re=np.real(single_rho_norm).round(8).tolist(),
            single_qubit_rho_im=np.imag(single_rho_norm).round(8).tolist(),
            two_qubit_rho_re=np.real(two_qubit_rho).round(8).tolist() if np.any(two_qubit_rho) else [],
            two_qubit_rho_im=np.imag(two_qubit_rho).round(8).tolist() if np.any(two_qubit_rho) else [],
            purity=round(max(0.0, min(1.0, purity)), 6),
            concurrence=round(concurrence, 6),
            bell_fidelity_psi_minus=round(bell_fid_psi_m, 6),
            bell_fidelity_phi_plus=round(bell_fid_phi_p, 6),
            chsh_exact=round(chsh_exact, 6),
            warnings=warnings,
        )

    def _build_single_input_rho(
        self,
        src: ComponentSpec,
        crystal_vis: float,
        crystal_phase_rad: float,
    ) -> np.ndarray:
        if "hidden_bloch" in src.hidden_params:
            s1, s2, s3 = src.hidden_params["hidden_bloch"]
            return bloch_to_rho(float(s1), float(s2), float(s3))
        pol = str(_get_param(src, "initial_pol", "H"))
        ket = state_vector(pol)
        # Apply phase shift on |V> component from crystal temperature detuning
        ket = np.array([ket[0], ket[1] * np.exp(1j * crystal_phase_rad)], dtype=np.complex128)
        rho_pure = np.outer(ket, ket.conj())
        vis = max(0.0, min(1.0, crystal_vis * float(src.hidden_params.get("purity_factor", 1.0))))
        return vis * rho_pure + (1.0 - vis) * (0.5 * PAULI_I)

    def _build_two_photon_input_rho(
        self,
        src: ComponentSpec,
        crystal_vis: float,
        crystal_phase_rad: float,
    ) -> np.ndarray:
        if "nonmax_angle_deg" in src.hidden_params:
            # Non-maximally entangled SPDC state cos(a)|HV> - sin(a)|VH> (controlled by 405nm pump HWP)
            a_rad = math.radians(float(src.hidden_params["nonmax_angle_deg"]))
            ket = np.array([0.0, math.cos(a_rad), -math.sin(a_rad), 0.0], dtype=np.complex128)
        else:
            state_name = str(src.hidden_params.get("hidden_entangled_state", _get_param(src, "entangled_state", "psi_minus")))
            ket = bell_state_vector(state_name)
        # Crystal phase shifts |VH> relative to |HV> (and |VV> relative to |HH>)
        phase_diag = np.array(
            [1.0, 1.0, np.exp(1j * crystal_phase_rad), np.exp(1j * crystal_phase_rad)],
            dtype=np.complex128,
        )
        ket = ket * phase_diag
        rho_pure = np.outer(ket, ket.conj())
        vis_override = float(src.hidden_params.get("werner_visibility", 0.995))
        vis = max(0.0, min(1.0, crystal_vis * vis_override))
        return vis * rho_pure + (1.0 - vis) * (0.25 * np.eye(4, dtype=np.complex128))

    def _step_packet(
        self,
        pkt: _WavePacket,
        comp: ComponentSpec | None,
        bench: BenchState,
    ) -> list[_WavePacket]:
        """Propagate one coherent wavepacket through an empty cell or one of the 13 optical devices."""
        if comp is None or comp.type == ComponentType.PPKTP:
            dx, dy = pkt.direction.delta()
            nxt = copy.deepcopy(pkt)
            nxt.x += dx
            nxt.y += dy
            nxt.path_len_cells += 1.0
            nxt.hops += 1
            return [nxt]

        ctype = comp.type

        if ctype == ComponentType.DM:
            rej_db = float(_get_param(comp, "pump_rejection_db", 38.0))
            trans = float(_get_param(comp, "transmission_810", 0.985))
            cutoff = float(_get_param(comp, "cutoff_nm", 550.0))
            # If cutoff is misconfigured (> 780 nm), 810 nm is reflected/blocked instead of transmitted
            if cutoff > 770.0:
                trans *= 0.15
            dx, dy = pkt.direction.delta()
            nxt = copy.deepcopy(pkt)
            nxt.transfer = math.sqrt(max(0.0, min(1.0, trans))) * pkt.transfer
            nxt.pump_rate_hz = pkt.pump_rate_hz * (10.0 ** (-rej_db / 10.0))
            nxt.has_dm = True
            nxt.x += dx
            nxt.y += dy
            nxt.path_len_cells += 1.0
            nxt.hops += 1
            return [nxt]

        if ctype == ComponentType.IF:
            center = float(_get_param(comp, "center_nm", 810.0))
            fwhm = float(_get_param(comp, "fwhm_nm", 3.0))
            aoi_deg = float(_get_param(comp, "aoi_deg", 0.0))
            peak_t = float(_get_param(comp, "peak_transmission", 0.96))
            # Snell blue-shift for tilted interference filter: lambda(theta) = lambda_0 * sqrt(1 - sin^2(theta)/n_eff^2)
            n_eff = 2.05
            sin_t = math.sin(math.radians(aoi_deg))
            eff_center = center * math.sqrt(max(0.1, 1.0 - (sin_t / n_eff) ** 2))
            detune = abs(eff_center - 810.0)
            eff_t = peak_t * math.exp(-0.5 * (detune / max(fwhm * 0.6, 0.5)) ** 2)
            # Narrowband filter dramatically boosts temporal coherence length & blocks 405 nm pump
            coherence_boost = 0.996 if fwhm <= 4.0 else max(0.78, 0.996 - 0.015 * (fwhm - 4.0))
            dx, dy = pkt.direction.delta()
            nxt = copy.deepcopy(pkt)
            nxt.transfer = math.sqrt(max(0.0, min(1.0, eff_t))) * pkt.transfer
            nxt.pump_rate_hz = pkt.pump_rate_hz * 1e-4
            nxt.coherence = max(pkt.coherence, coherence_boost)
            nxt.has_if = True
            nxt.x += dx
            nxt.y += dy
            nxt.path_len_cells += 1.0
            nxt.hops += 1
            return [nxt]

        if ctype == ComponentType.HWP:
            angle = (
                float(_get_param(comp, "angle_deg", 0.0))
                + float(_get_param(comp, "zero_offset_deg", 0.0))
                + float(comp.hidden_params.get("zero_offset_deg", 0.0))
            )
            tilt_deg = float(_get_param(comp, "tilt_deg", 0.0)) + float(comp.hidden_params.get("tilt_deg", 0.0))
            ret_err = (
                float(_get_param(comp, "retardance_err_deg", 0.0))
                + float(comp.hidden_params.get("retardance_err_deg", 0.0))
                + 0.015 * (tilt_deg**2)
            )
            trans = float(_get_param(comp, "transmission", 0.992))
            j = math.sqrt(max(0.0, min(1.0, trans))) * hwp_matrix(angle, ret_err)
            dx, dy = pkt.direction.delta()
            nxt = copy.deepcopy(pkt)
            nxt.transfer = j @ pkt.transfer
            nxt.x += dx
            nxt.y += dy
            nxt.path_len_cells += 1.0
            nxt.hops += 1
            return [nxt]

        if ctype == ComponentType.QWP:
            angle = (
                float(_get_param(comp, "angle_deg", 0.0))
                + float(_get_param(comp, "zero_offset_deg", 0.0))
                + float(comp.hidden_params.get("zero_offset_deg", 0.0))
            )
            tilt_deg = float(_get_param(comp, "tilt_deg", 0.0)) + float(comp.hidden_params.get("tilt_deg", 0.0))
            ret_err = (
                float(_get_param(comp, "retardance_err_deg", 0.0))
                + float(comp.hidden_params.get("retardance_err_deg", 0.0))
                + 0.015 * (tilt_deg**2)
            )
            trans = float(_get_param(comp, "transmission", 0.992))
            j = math.sqrt(max(0.0, min(1.0, trans))) * qwp_matrix(angle, ret_err)
            dx, dy = pkt.direction.delta()
            nxt = copy.deepcopy(pkt)
            nxt.transfer = j @ pkt.transfer
            nxt.x += dx
            nxt.y += dy
            nxt.path_len_cells += 1.0
            nxt.hops += 1
            return [nxt]

        if ctype == ComponentType.BD:
            disp_dir = int(_get_param(comp, "displacement_dir", 1))
            if comp.hidden_params.get("flip_displacement", False):
                disp_dir = -disp_dir
            disp_pol = str(_get_param(comp, "displaced_pol", "V"))
            pitch_mrad = float(_get_param(comp, "pitch_tilt_mrad", 0.0)) + float(
                comp.hidden_params.get("pitch_tilt_mrad", 0.0)
            )
            walkoff_mm = float(_get_param(comp, "walkoff_mm", 4.0))
            # Calcite/YVO4 BD tilt phase sensitivity scales linearly with crystal walk-off (~42 deg/mrad @ 4 mm)
            tilt_phase_deg = 42.0 * (walkoff_mm / 4.0) * pitch_mrad
            phase_deg = (
                float(_get_param(comp, "phase_offset_deg", 0.0))
                + tilt_phase_deg
                + float(comp.hidden_params.get("phase_fault_deg", 0.0))
            )
            trans = float(_get_param(comp, "transmission", 0.985)) * float(
                comp.hidden_params.get("transmission_scale", 1.0)
            )
            trans = max(0.05, min(1.0, trans))
            mode_vis = max(
                0.0,
                min(
                    1.0,
                    float(_get_param(comp, "mode_visibility", 1.0))
                    * float(comp.hidden_params.get("mode_visibility", 1.0)),
                ),
            )

            m_pass = bd_pass_matrix(disp_pol, trans)
            m_disp = bd_displace_matrix(disp_pol, phase_deg, trans)

            dx_s, dy_s = pkt.direction.delta()
            dx_d, dy_d = bd_displacement_delta(pkt.direction, disp_dir)

            p_straight = copy.deepcopy(pkt)
            p_straight.transfer = m_pass @ pkt.transfer
            p_straight.coherence = pkt.coherence * mode_vis
            p_straight.pump_rate_hz = pkt.pump_rate_hz * 0.5
            p_straight.x += dx_s
            p_straight.y += dy_s
            p_straight.path_len_cells += 1.0
            p_straight.hops += 1

            p_disp = copy.deepcopy(pkt)
            p_disp.transfer = m_disp @ pkt.transfer
            p_disp.coherence = pkt.coherence * mode_vis
            p_disp.pump_rate_hz = pkt.pump_rate_hz * 0.5
            p_disp.x += dx_d
            p_disp.y += dy_d
            p_disp.path_len_cells += 1.0
            p_disp.hops += 1

            return [p_straight, p_disp]

        if ctype == ComponentType.PBS:
            orient = str(_get_param(comp, "orientation", "/"))
            ext = float(_get_param(comp, "extinction_ratio", 1000.0))
            trans = float(_get_param(comp, "transmission", 0.985)) * float(
                comp.hidden_params.get("transmission_scale", 1.0)
            )
            trans = max(0.05, min(1.0, trans))

            if "t_h" in comp.params or "t_v" in comp.params:
                # Partially Polarizing Beam Splitter (PPBS) mode — exact unitary passive split
                th = max(0.0, min(1.0, float(comp.params.get("t_h", 1.0))))
                tv = max(0.0, min(1.0, float(comp.params.get("t_v", 1.0 / max(ext, 10.0)))))
                eff = math.sqrt(max(0.0, min(1.0, trans)))
                m_t = eff * np.array([[math.sqrt(th), 0.0], [0.0, math.sqrt(tv)]], dtype=np.complex128)
                m_r = eff * np.array([[math.sqrt(1.0 - th), 0.0], [0.0, math.sqrt(1.0 - tv)]], dtype=np.complex128)
            else:
                m_t = pbs_transmit_matrix(ext, trans)
                m_r = pbs_reflect_matrix(ext, trans)

            dx_t, dy_t = pkt.direction.delta()
            r_dir = reflect_dir(pkt.direction, orient)
            dx_r, dy_r = r_dir.delta()

            p_t = copy.deepcopy(pkt)
            p_t.transfer = m_t @ pkt.transfer
            p_t.pump_rate_hz = pkt.pump_rate_hz * 0.5
            p_t.x += dx_t
            p_t.y += dy_t
            p_t.path_len_cells += 1.0
            p_t.hops += 1

            if comp.params.get("beam_dump_reflected", False):
                # PPBS / loss plate dumping rejected polarization out-of-plane into beam block
                return [p_t]

            p_r = copy.deepcopy(pkt)
            p_r.transfer = m_r @ pkt.transfer
            p_r.pump_rate_hz = pkt.pump_rate_hz * 0.5
            p_r.direction = r_dir
            p_r.x += dx_r
            p_r.y += dy_r
            p_r.path_len_cells += 1.0
            p_r.hops += 1

            return [p_t, p_r]

        if ctype == ComponentType.BS:
            orient = str(_get_param(comp, "orientation", "/"))
            refl = float(_get_param(comp, "reflectivity", 0.5))
            refl = max(0.01, min(0.99, refl))
            loss = max(0.0, min(0.5, float(_get_param(comp, "transmission_loss", 0.01))))
            eff = 1.0 - loss
            t_amp = math.sqrt(eff * (1.0 - refl))
            r_amp = 1j * math.sqrt(eff * refl)

            dx_t, dy_t = pkt.direction.delta()
            r_dir = reflect_dir(pkt.direction, orient)
            dx_r, dy_r = r_dir.delta()

            p_t = copy.deepcopy(pkt)
            p_t.transfer = t_amp * pkt.transfer
            p_t.pump_rate_hz = pkt.pump_rate_hz * (1.0 - refl)
            p_t.x += dx_t
            p_t.y += dy_t
            p_t.path_len_cells += 1.0
            p_t.hops += 1

            p_r = copy.deepcopy(pkt)
            p_r.transfer = r_amp * pkt.transfer
            p_r.pump_rate_hz = pkt.pump_rate_hz * refl
            p_r.direction = r_dir
            p_r.x += dx_r
            p_r.y += dy_r
            p_r.path_len_cells += 1.0
            p_r.hops += 1

            return [p_t, p_r]

        if ctype == ComponentType.MIRROR:
            orient = str(_get_param(comp, "orientation", "/"))
            pitch = float(_get_param(comp, "tip_tilt_mrad", 0.0)) + float(
                comp.hidden_params.get("tilt_fault_mrad", 0.0)
            )
            yaw = float(_get_param(comp, "yaw_tilt_mrad", 0.0)) + float(
                comp.hidden_params.get("yaw_fault_mrad", 0.0)
            )
            net_tilt = math.hypot(pitch, yaw)
            piezo_nm = float(_get_param(comp, "piezo_nm", 0.0))
            # 45 deg incidence optical path phase shift: dphi = (2*sqrt(2)*180 / 810 nm) * dz_nm
            piezo_phase_deg = (2.0 * math.sqrt(2.0) * 180.0 / 810.0) * piezo_nm
            phase_deg = (
                float(_get_param(comp, "phase_shift_deg", 0.0))
                + piezo_phase_deg
                + float(comp.hidden_params.get("phase_fault_deg", 0.0))
            )
            refl = float(_get_param(comp, "reflectivity", 0.995))

            # Severe mirror misalignment causes beam clipping / mode mismatch
            align_eff = math.exp(-0.5 * (net_tilt / 2.2) ** 2)
            # Slight coherence degradation if misaligned (spatial overlap drops)
            vis_factor = math.exp(-0.25 * (net_tilt / 3.0) ** 2)

            r_dir = reflect_dir(pkt.direction, orient)
            dx, dy = r_dir.delta()
            amp = math.sqrt(max(0.0, min(1.0, refl * align_eff))) * np.exp(1j * math.radians(phase_deg))

            nxt = copy.deepcopy(pkt)
            nxt.transfer = amp * pkt.transfer
            nxt.direction = r_dir
            nxt.mode_quality = pkt.mode_quality * align_eff
            nxt.coherence = pkt.coherence * vis_factor
            nxt.x += dx
            nxt.y += dy
            nxt.path_len_cells += 1.0
            nxt.hops += 1
            return [nxt]

        if ctype == ComponentType.LENS:
            focal = float(_get_param(comp, "focal_length_mm", 100.0))
            net_offset = float(_get_param(comp, "axial_offset_mm", 0.0)) + float(
                comp.hidden_params.get("defocus_fault_mm", 0.0)
            )
            decenter_um = float(_get_param(comp, "decenter_um", 0.0)) + float(
                comp.hidden_params.get("decenter_fault_um", 0.0)
            )
            trans = float(_get_param(comp, "transmission", 0.99))
            # Optimal mode matching when focal_length near 100mm and net_offset/decenter near 0
            angular_dev_mrad = abs(decenter_um) / max(focal, 10.0)  # um / mm == mrad
            waist_err = abs(net_offset) / 15.0 + abs(focal - 100.0) / 250.0 + angular_dev_mrad / 2.5
            match_eff = math.exp(-0.5 * waist_err**2)

            dx, dy = pkt.direction.delta()
            nxt = copy.deepcopy(pkt)
            nxt.transfer = math.sqrt(max(0.0, min(1.0, trans))) * pkt.transfer
            nxt.has_lens = True
            nxt.waist_error = max(0.0, waist_err * 0.4)
            nxt.mode_quality = min(1.0, max(pkt.mode_quality, 0.98 * match_eff))
            nxt.x += dx
            nxt.y += dy
            nxt.path_len_cells += 1.0
            nxt.hops += 1
            return [nxt]

        if ctype == ComponentType.FC:
            nx_um = float(_get_param(comp, "align_x_um", 0.0)) + float(comp.hidden_params.get("offset_x_um", 0.0))
            ny_um = float(_get_param(comp, "align_y_um", 0.0)) + float(comp.hidden_params.get("offset_y_um", 0.0))
            ntilt = float(_get_param(comp, "align_tilt_mrad", 0.0)) + float(
                comp.hidden_params.get("offset_tilt_mrad", 0.0)
            )
            max_c = float(_get_param(comp, "max_coupling", 0.92))
            # Gaussian fiber-mode overlap integral
            lateral_exp = (nx_um**2 + ny_um**2) / (3.2**2)
            angular_exp = (ntilt**2) / (1.5**2)
            waist_penalty = 0.0 if pkt.has_lens else 0.08
            eta = max_c * (1.0 - waist_penalty) * math.exp(-0.5 * (lateral_exp + angular_exp)) * pkt.mode_quality

            dx, dy = pkt.direction.delta()
            nxt = copy.deepcopy(pkt)
            nxt.transfer = math.sqrt(max(0.0, min(1.0, eta))) * pkt.transfer
            nxt.pump_rate_hz = pkt.pump_rate_hz * max(0.02, eta)
            nxt.mode_quality = min(1.0, 0.96)
            nxt.x += dx
            nxt.y += dy
            nxt.path_len_cells += 1.0
            nxt.hops += 1
            return [nxt]

        if ctype == ComponentType.SMF:
            net_rot = float(_get_param(comp, "pc_comp_deg", 0.0)) + float(comp.hidden_params.get("biref_rot_deg", 0.0))
            net_ph = float(_get_param(comp, "pc_phase_deg", 0.0)) + float(
                comp.hidden_params.get("biref_phase_deg", 0.0)
            )
            trans = float(_get_param(comp, "transmission", 0.94))
            # Spatial mode filtering converts residual spatial mismatch to loss while restoring mode purity
            eff_t = trans * (0.65 + 0.35 * pkt.mode_quality)
            j = math.sqrt(max(0.0, min(1.0, eff_t))) * fiber_birefringence_matrix(net_rot, net_ph)

            dx, dy = pkt.direction.delta()
            nxt = copy.deepcopy(pkt)
            nxt.transfer = j @ pkt.transfer
            nxt.mode_quality = 0.995
            nxt.coherence = min(0.998, max(pkt.coherence, 0.94 if pkt.has_if else 0.80))
            nxt.x += dx
            nxt.y += dy
            nxt.path_len_cells += 1.0
            nxt.hops += 1
            return [nxt]

        return []

    def _combine_detector_packets(
        self,
        packets: list[_WavePacket],
        rho_in: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Exact partially coherent CPTP combination of all paths incident on a single APD."""
        if not packets:
            return np.zeros((2, 2), dtype=np.complex128), np.zeros((2, 2), dtype=np.complex128), 1.0

        m_coh = np.zeros((2, 2), dtype=np.complex128)
        rho_incoh = np.zeros((2, 2), dtype=np.complex128)
        vis_num = 0.0
        vis_den = 0.0
        for p in packets:
            c = max(0.0, min(1.0, p.coherence))
            m_coh += math.sqrt(c) * p.transfer
            rho_incoh += (1.0 - c) * (p.transfer @ rho_in @ p.transfer.conj().T)
            p_weight = float(np.real(np.trace(p.transfer @ rho_in @ p.transfer.conj().T)))
            vis_num += p_weight * c
            vis_den += p_weight

        rho_total = m_coh @ rho_in @ m_coh.conj().T + rho_incoh
        # Clean coherent transfer matrix (preserving full amplitude for two-photon channel audit)
        m_sum = sum((p.transfer for p in packets), np.zeros((2, 2), dtype=np.complex128))
        vis_local = (vis_num / vis_den) if vis_den > 1e-12 else 1.0
        return rho_total, m_sum, max(0.0, min(1.0, vis_local))

    def _dominant_jones_re_im(self, rho: np.ndarray) -> list[float]:
        tr = float(np.real(np.trace(rho)))
        if tr <= 1e-12:
            return [0.0, 0.0, 0.0, 0.0]
        vals, vecs = np.linalg.eigh(0.5 * (rho + rho.conj().T))
        idx = int(np.argmax(vals))
        amp = math.sqrt(max(0.0, float(vals[idx])))
        v = vecs[:, idx] * amp
        return [round(float(v[0].real), 6), round(float(v[0].imag), 6), round(float(v[1].real), 6), round(float(v[1].imag), 6)]

    def _record_beam(
        self,
        beam_map: dict,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        arm: str,
        transfer: np.ndarray,
        rho_in: np.ndarray,
        pump_ratio: float,
        coherence: float,
    ) -> None:
        rho_seg = transfer @ rho_in @ transfer.conj().T
        st = rho_to_stokes(rho_seg)
        intensity = st.s0
        if intensity < 1e-5 and pump_ratio < 0.05:
            return
        pol_label, h_frac, v_frac = _pol_classification(st.s0, st.s1, st.s2, st.s3, pump_ratio)
        key = (round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2), arm)
        if key not in beam_map:
            beam_map[key] = {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "arm": arm,
                "wavelength_nm": 405.0 if pol_label == "PUMP" else 810.0,
                "intensity": round(min(1.0, intensity), 5),
                "pol_label": pol_label,
                "h_fraction": round(h_frac, 4),
                "v_fraction": round(v_frac, 4),
                "phase_rad": 0.0,
                "coherence": round(coherence, 4),
                "mode_waist_mm": 1.0,
            }
        else:
            existing = beam_map[key]
            new_int = min(1.0, existing["intensity"] + intensity)
            w1 = existing["intensity"] / max(new_int, 1e-9)
            w2 = 1.0 - w1
            existing["intensity"] = round(new_int, 5)
            existing["h_fraction"] = round(w1 * existing["h_fraction"] + w2 * h_frac, 4)
            existing["v_fraction"] = round(1.0 - existing["h_fraction"], 4)
            if existing["h_fraction"] >= 0.88:
                existing["pol_label"] = "H"
            elif existing["v_fraction"] >= 0.88:
                existing["pol_label"] = "V"
            else:
                existing["pol_label"] = "SUPER"


def run_waveplate_scan(
    engine: QuantumOpticsEngine,
    bench: BenchState,
    component_id: str,
    num_points: int = 37,
    seed: int = 42,
    integration_time_s: float | None = None,
    deterministic_counts: bool = False,
) -> WaveplateScanResult:
    """Scan an HWP or QWP from 0° to 180° and record APD probability & count curves."""
    target = bench.get_component(component_id)
    if target is None:
        raise ValueError(f"Component '{component_id}' not found on bench.")
    if target.type not in (ComponentType.HWP, ComponentType.QWP):
        raise ValueError(f"Waveplate scan requires HWP or QWP, got {target.type.value}.")

    angles = np.linspace(0.0, 180.0, max(5, min(91, num_points)))
    points: list[WaveplateScanPoint] = []
    probs_series: dict[str, list[float]] = {}

    for idx, ang in enumerate(angles):
        cloned = bench.model_copy(deep=True)
        comp = cloned.get_component(component_id)
        assert comp is not None
        comp.params["angle_deg"] = float(ang)
        sim = engine.simulate(
            cloned,
            seed=seed + idx * 17,
            integration_time_s=integration_time_s,
            deterministic_counts=deterministic_counts,
        )
        d_probs = {a.detector_id: a.exact_prob for a in sim.apds}
        d_counts = {a.detector_id: a.counts for a in sim.apds}
        for did, p in d_probs.items():
            probs_series.setdefault(did, []).append(p)
        coinc_total = sum(c.true_rate_hz for c in sim.coincidences)
        points.append(
            WaveplateScanPoint(
                angle_deg=round(float(ang), 2),
                detector_probs=d_probs,
                detector_counts=d_counts,
                coincidence_rate_hz=round(coinc_total, 2),
            )
        )

    vis_by_det: dict[str, float] = {}
    for did, vals in probs_series.items():
        vmax, vmin = max(vals), min(vals)
        vis_by_det[did] = round((vmax - vmin) / max(vmax + vmin, 1e-9), 4) if vmax > 1e-5 else 0.0

    return WaveplateScanResult(
        component_id=component_id,
        component_label=target.label or target.id,
        points=points,
        visibility_by_detector=vis_by_det,
    )


def evaluate_chsh_experiment(
    engine: QuantumOpticsEngine,
    bench: BenchState,
    hwp_a_id: str,
    hwp_b_id: str,
    a_deg: float = 0.0,
    a_prime_deg: float = 22.5,
    b_deg: float = 11.25,
    b_prime_deg: float = 33.75,
    integration_time_s: float = 1.0,
    seed: int = 42,
    deterministic_counts: bool = False,
) -> CHSHMeasurement:
    """Execute a genuine 4-setting Bell-CHSH measurement by rotating Alice & Bob HWPs."""
    ca = bench.get_component(hwp_a_id)
    cb = bench.get_component(hwp_b_id)
    if ca is None or cb is None:
        raise ValueError(f"CHSH measurement requires valid Alice ({hwp_a_id}) and Bob ({hwp_b_id}) HWPs.")

    settings = [
        ("ab", a_deg, b_deg),
        ("abp", a_deg, b_prime_deg),
        ("apb", a_prime_deg, b_deg),
        ("apbp", a_prime_deg, b_prime_deg),
    ]
    corrs_exact: dict[str, float] = {}
    corrs_meas: dict[str, float] = {}
    vars_meas: dict[str, float] = {}

    for idx, (key, ta, tb) in enumerate(settings):
        cloned = bench.model_copy(deep=True)
        cloned.get_component(hwp_a_id).params["angle_deg"] = float(ta)  # type: ignore[union-attr]
        cloned.get_component(hwp_b_id).params["angle_deg"] = float(tb)  # type: ignore[union-attr]
        sim = engine.simulate(
            cloned,
            seed=seed + idx * 101,
            integration_time_s=integration_time_s,
            deterministic_counts=deterministic_counts,
        )
        sig_ids = [a.detector_id for a in sim.apds if a.arm == "signal"]
        idl_ids = [a.detector_id for a in sim.apds if a.arm == "idler"]
        if len(sig_ids) < 2 or len(idl_ids) < 2:
            corrs_exact[key] = 0.0
            corrs_meas[key] = 0.0
            vars_meas[key] = 0.0
            continue

        # Identify H-port (+1) and V-port (-1) on each arm by transmitted vs reflected order
        a_plus, a_minus = sig_ids[0], sig_ids[1]
        b_plus, b_minus = idl_ids[0], idl_ids[1]
        c_map = {(c.apd_a, c.apd_b): c for c in sim.coincidences}

        def get_pair(da: str, db: str) -> tuple[float, int]:
            entry = c_map.get((da, db))
            if entry is None:
                return 0.0, 0
            return entry.true_rate_hz + entry.accidental_rate_hz, entry.counts

        r_pp, n_pp = get_pair(a_plus, b_plus)
        r_pm, n_pm = get_pair(a_plus, b_minus)
        r_mp, n_mp = get_pair(a_minus, b_plus)
        r_mm, n_mm = get_pair(a_minus, b_minus)

        r_tot = r_pp + r_pm + r_mp + r_mm
        corrs_exact[key] = ((r_pp + r_mm - r_pm - r_mp) / r_tot) if r_tot > 1e-9 else 0.0

        n_tot = n_pp + n_pm + n_mp + n_mm
        if n_tot > 0:
            e_m = (n_pp + n_mm - n_pm - n_mp) / n_tot
            corrs_meas[key] = e_m
            vars_meas[key] = max(0.0, (1.0 - e_m * e_m) / n_tot)
        else:
            corrs_meas[key] = 0.0
            vars_meas[key] = 1.0

    def chsh_max(c: dict[str, float]) -> float:
        s1 = abs(c["ab"] - c["abp"] + c["apb"] + c["apbp"])
        s2 = abs(c["ab"] + c["abp"] + c["apb"] - c["apbp"])
        s3 = abs(-c["ab"] + c["abp"] + c["apb"] + c["apbp"])
        s4 = abs(c["ab"] + c["abp"] - c["apb"] + c["apbp"])
        return max(s1, s2, s3, s4)

    s_exact = chsh_max(corrs_exact)
    s_meas = chsh_max(corrs_meas)
    s_stderr = math.sqrt(sum(vars_meas.values()))

    return CHSHMeasurement(
        a_deg=a_deg,
        a_prime_deg=a_prime_deg,
        b_deg=b_deg,
        b_prime_deg=b_prime_deg,
        e_ab=round(corrs_meas["ab"], 5),
        e_ab_prime=round(corrs_meas["abp"], 5),
        e_a_prime_b=round(corrs_meas["apb"], 5),
        e_a_prime_b_prime=round(corrs_meas["apbp"], 5),
        s_exact=round(s_exact, 5),
        s_measured=round(s_meas, 5),
        s_stderr=round(s_stderr, 5),
    )
