"""Single-source, finite-stock discovery. Optical solves and discoveries are separate.

The reward uses absolute detected probabilities per incident photon. Phase is a
simulator-owned coherent probe, never inferred from two APD intensity readings.
"""

from collections import defaultdict, deque
from itertools import combinations, permutations, product

import numpy as np

from liangguang.core.optical_graph import bench_to_optical_graph, validate_optical_graph
from liangguang.core.types import ComponentType as T
from liangguang.discovery.inventory import (
    default_assumed_lab_inventory,
    audit_bench_against_inventory,
)
from liangguang.discovery.kernel import AtomicOpticalGenerator
from liangguang.discovery.novelty import digest
from liangguang.phase2.adjudicate import paired_stats
from liangguang.physics.multidof import probe_frequency_router, simulate_multidof_bench

OAM, FREQ, PLANE = TASKS = ("spin_oam", "frequency_router", "dual_plane")
GOALS = {
    OAM: "H,V × ℓ=-2…2 → APD 0 偶、1 奇",
    FREQ: "ω0,ω1 → H=[[1,1],[1,-1]]/√2，APD 0、1 分辨计算子空间",
    PLANE: "H,V → 同 xy 的 APD 0、1，分别位于 z=0、1",
}
SEEDS = (
    173,
    287,
    311,
    409,
    593,
    631,
    769,
    823,
    911,
    1019,
    1123,
    1297,
    1361,
    1459,
    1571,
    1637,
    1741,
    1867,
    1931,
    2017,
)
TRIALS, SEARCH, REBUILDS = 1000, 8, 6
METHODS = (
    "incremental",
    "straight",
    "rename",
    "redundant",
    "random",
    "tuning",
    "exhaustive",
)
DISCOVERY = "CONFIRMED_DISCOVERY"
TOTAL_TRIALS = TRIALS * len(METHODS) * (SEARCH + REBUILDS)


def inventory():
    stock = default_assumed_lab_inventory("full_dof")
    for item in stock.items:
        if item.component_type == T.APD:
            item.quantity = 2
        if item.component_type in (T.SQUEEZER, T.HOMODYNE):
            item.quantity = 0
    return stock


def topology(b):
    """Rooted port graph in deterministic traversal order, independent of IDs/placement."""
    graph = bench_to_optical_graph(b)
    outgoing = defaultdict(list)
    for e in graph.edges:
        outgoing[e.src_node].append(e)
    queue = deque(c for c in b.components if c.type in (T.PPKTP, T.SQUEEZER))
    indices = {c.id: i for i, c in enumerate(queue)}
    rows = []
    while queue:
        c = queue.popleft()
        ports = []
        for e in sorted(
            outgoing[c.id], key=lambda e: (e.src_port, e.arm, e.src_z or 0)
        ):
            if e.dst_node not in indices:
                indices[e.dst_node] = len(indices)
                queue.append(b.get_component(e.dst_node))
            ports.append((e.src_port, e.dst_port, indices[e.dst_node]))
        rows.append(
            (
                c.type.value,
                c.params.get("walkoff_axis", "H") if c.type == T.BD else None,
                ports,
            )
        )
    return digest(rows)


def paired_advantage(differences):
    """Two-sided 95% paired Student interval over independent rebuilds."""
    stats = paired_stats(np.asarray(differences), 0, 0.025)
    mean = stats["relative_improvement_mean"]
    low = stats["lcb_alpha"]
    return [low, 2 * mean - low]


def frequency_measure(b, outputs, trials, shot):
    gate = probe_frequency_router(b, outputs)
    rng = np.random.default_rng(shot)
    counts = []
    for i, p in enumerate(np.asarray(gate["click_probabilities"]).T):
        if p.sum() > 1 + 1e-9 or gate["probe_completeness_residual"] > 1e-6:
            raise ValueError("Incomplete or unphysical frequency transfer")
        counts.append(rng.multinomial((trials + i) // 2, [*p, max(0.0, 1 - p.sum())]))
    counts = np.array(counts)
    collected = counts[:, :2].sum(axis=1)
    imbalance = (counts[:, 0] - counts[:, 1]) / np.maximum(1, collected)
    # Each column must split, transmit and retain the relative Hadamard phase.
    quality = (1 - imbalance**2) * gate["gate_fidelity"]
    score = float(np.dot(collected, quality) / trials)
    lost = int(counts[:, 2].sum())
    return dict(
        endpoint="coherent Hadamard transfer",
        incident_trials=trials,
        event_trials=trials,
        counts={
            "0zero": int(counts[:, 0].sum()),
            "0rest": int(counts[:, 1].sum()),
            "uncollected": lost,
        },
        counts_by_input=counts.tolist(),
        qfp=gate,
        first_port="Hadamard score",
        first_port_rate=score,
        mse=1 - score,
        gain_adjusted_mse=1 - score * trials / max(1, trials - lost),
        solved=bool(
            score >= 0.36
            and gate["gate_fidelity"] >= 0.99
            and gate["success_probability"] >= 0.66
            and max(abs(imbalance)) < 0.25
        ),
        response=[
            *np.ravel(gate["transfer_probabilities"]).tolist(),
            gate["gate_fidelity"],
        ],
        forward_evaluations=1,
    )


def start(task, generator=None):
    if task not in TASKS:
        raise ValueError("Unknown routing objective")
    generator = generator or AtomicOpticalGenerator(inventory())
    b = generator.start()
    b.graph_metadata = {"blank_task": task}
    return b


def append(b, generator, socket, kind, settings=None):
    """Only an illuminated socket and stocked hardware can extend a blank bench."""
    kind = T(kind)
    settings = settings or {}
    if len(b.components) >= 16 or kind in (T.PPKTP, T.SQUEEZER, T.HOMODYNE):
        raise ValueError("Use at most 16 discrete mounts and one fixed source")
    if set(settings) & {
        "physical_id",
        "inventory_item_id",
        "_optical_node",
        "arm",
        "initial_pol",
        "emit_dir",
        "idler_dir",
    }:
        raise ValueError("Fixed source, mounting and inventory")
    count = sum(c.type == T.APD for c in b.components)
    if kind == T.APD and count >= 2:
        raise ValueError("Two APDs available")
    generator.append_optic(b, socket, kind, **settings)
    if kind == T.APD:
        b.components[-1].label = str(count)
    if not audit_bench_against_inventory(b, generator.inventory)["passed"]:
        raise ValueError("Invalid stock settings")
    if not validate_optical_graph(bench_to_optical_graph(b)).valid:
        raise ValueError("Invalid optical graph")


def validate_submission(b, task, generator):
    """Replay the physical edits to exclude hidden data, extra stock and replaced sources."""
    replay = start(task, generator)
    if (
        not b.components
        or b.model_copy(update={"components": b.components[:1]}) != replay
    ):
        raise ValueError("Keep the original single source and board")
    for c in b.components[1:]:
        socket = next(
            (
                s["socket"]
                for s in generator.open_sockets(replay)
                if s["socket"][:3] == [c.x, c.y, c.z]
            ),
            None,
        )
        if socket is None:
            raise ValueError("Unreachable mount")
        settings = dict(c.params)
        settings.pop("inventory_item_id", None)
        append(replay, generator, socket, c.type, settings)
        if c != replay.components[-1]:
            raise ValueError("Invalid detector, mount or hidden setting")


def outputs(b):
    return [
        next(
            (c.id for c in b.components if c.type == T.APD and c.label == str(i)), None
        )
        for i in (0, 1)
    ]


def complete(b):
    ports = outputs(b)
    if not all(ports) or len(b.components) < 4:
        return False
    graph = bench_to_optical_graph(b)
    if {e.dst_node for e in graph.edges} != {
        c.id for c in b.components if c.type != T.PPKTP
    }:
        return False
    if b.graph_metadata["blank_task"] == PLANE:
        a, d = map(b.get_component, ports)
        return (a.x, a.y, 0, 1) == (d.x, d.y, a.z, d.z) and any(
            c.type == T.BD and c.params.get("walkoff_axis") == "V" for c in b.components
        )
    return True


def acquire(b, trials, rebuild, shot, instance=0):
    """Probe all inputs. Per-instance detector losses are paired between methods."""
    task = b.graph_metadata["blank_task"]
    test = b.model_copy(deep=True)
    ports = outputs(test)
    rng = np.random.default_rng(rebuild)
    # The two efficiency scales are fixed per instrument, with additional
    # independent remount losses. Do not change the candidate's catalog specs.
    instrument = np.random.default_rng([instance, TASKS.index(task), 8703])
    for port in ports:
        loss = float(instrument.uniform(0.96, 1) * rng.uniform(0.98, 1))
        if port:
            test.get_component(port).hidden_params["rel_efficiency"] = loss
    # Independent RF offsets on remounting, common between matched candidates.
    for c in test.components:
        if c.type == T.EOM and c.params.get("mode") == "rf_freq":
            c.params["rf_mod_depth_rad"] = c.params.get(
                "rf_mod_depth_rad", 0.8288
            ) + float(rng.normal(0, 0.012))
    if task == FREQ:
        row = frequency_measure(test, ports, trials, shot)
        row["solved"] &= complete(b)
        return row
    source = next(c for c in test.components if c.type == T.PPKTP)
    probes = list(product(range(-2, 3) if task == OAM else [0], "HV"))
    rng = np.random.default_rng(shot)
    rows = []
    response = []
    for i, (ell, spin) in enumerate(probes):
        source.params.update(initial_l=ell, initial_pol=spin)
        sim = simulate_multidof_bench(test, deterministic_counts=True)
        if not sim.energy_conserved:
            raise ValueError("Unresolved routing probability")
        p = sim.multidof["observed_signal_per_preparation"]
        a, d = [p.get(name, 0.0) for name in ports]
        target = ell % 2 if task == OAM else int(spin == "V")
        if target:
            a, d = d, a
        response.extend([float(a), float(d)])
        rows.append(
            rng.multinomial((trials + i) // len(probes), [a, d, max(0.0, 1 - a - d)])
        )
    hits, errors, lost = np.sum(rows, axis=0).tolist()
    worst = min(float(a / max(1, a + d)) for a, d, _ in rows)
    score = hits / trials
    return dict(
        endpoint=GOALS[task],
        incident_trials=trials,
        event_trials=trials,
        counts=dict(correct=hits, wrong=errors, uncollected=lost),
        counts_by_input=np.array(rows).tolist(),
        first_port="correct",
        first_port_rate=score,
        mse=1 - score,
        gain_adjusted_mse=1 - hits / max(1, hits + errors),
        solved=bool(complete(b) and worst > 0.9 and score >= 0.48),
        response=response,
        forward_evaluations=len(probes),
    )


def moves():
    """Public action vocabulary, including individual parts of a frequency processor."""
    catalog = {
        "APD": (T.APD, {}),
        "H_BD": (T.BD, {"walkoff_axis": "H"}),
        "V_BD": (T.BD, {"walkoff_axis": "V"}),
        "PBS": (T.PBS, {}),
        "QPLATE": (T.QPLATE, {}),
        "WDM": (T.WDM, {"pass_bin": 0}),
        "DOVE": (T.DOVE, {"angle_deg": 0.0}),
        "EOM_plus": (
            T.EOM,
            dict(mode="rf_freq", rf_phase_deg=90.0, rf_mod_depth_rad=0.8288),
        ),
        "EOM_minus": (
            T.EOM,
            dict(mode="rf_freq", rf_phase_deg=-90.0, rf_mod_depth_rad=0.8288),
        ),
        "SHAPER": (
            T.PULSE_SHAPER,
            {"spectral_phases_deg": {str(k): 180.0 for k in range(1, 11)}},
        ),
    }
    for parity in (0, 1):
        catalog[f"SORT_{parity}"] = (
            T.OAM_SORTER,
            dict(
                mode_map={str(i): "t" if i % 2 == parity else "r" for i in range(-3, 4)}
            ),
        )
    for kind in T:
        if kind not in (T.PPKTP, T.SQUEEZER, T.HOMODYNE) and kind not in {
            k for k, _ in catalog.values()
        }:
            catalog[kind.value] = (kind, {})
    return catalog


def programs(task, method, rng):
    """Yield eight action sequences. Only controls use a fixed reference layout."""

    def line(*names):
        return [(catalog[name][0], dict(catalog[name][1])) for name in names]

    catalog = moves()
    if method == "incremental":
        # Enumerate orders of available controls before a readout, not a stored bench.
        if task == FREQ:
            for order in permutations(("EOM_plus", "SHAPER", "EOM_minus")):
                yield line(*order, "WDM")
            for drive in ("EOM_plus", "EOM_minus"):
                yield line(drive, "WDM")
        else:
            for before, split in product(
                ((), ("QPLATE",)) if task == OAM else ((), ("DOVE",)),
                ("SORT_0", "SORT_1", "V_BD", "PBS")
                if task == OAM
                else ("PBS", "H_BD", "V_BD", "WDM"),
            ):
                yield line(*before, split)
        return
    if method == "random":
        for _ in range(SEARCH):
            prefix = rng.choice(
                ["QPLATE", "DOVE", "EOM_plus", "EOM_minus", "SHAPER"],
                size=int(rng.integers(4)),
                replace=False,
            )
            split = rng.choice(["H_BD", "V_BD", "WDM", "PBS", "SORT_0", "SORT_1"])
            yield line(*prefix, split)
        return
    for i, (a, b, c) in enumerate(product((0, 1), repeat=3)):
        if method == "straight":
            yield []
            continue
        if task == OAM:
            # All sign-symmetric two-port maps on |ell|=0,1,2.
            settings = {str(k): "tr"[(a, b, c)[abs(k)]] for k in range(-2, 3)}
            plan = (
                [(T.OAM_SORTER, dict(mode_map=settings))]
                if method == "exhaustive"
                else line("SORT_0")
            )
            if method == "tuning":
                # Coordinate flips about the calibrated parity map.
                table = plan[0][1]["mode_map"].copy()
                if i:
                    key = str(i - 4)
                    table[key] = "r" if table[key] == "t" else "t"
                plan = [(T.OAM_SORTER, dict(mode_map=table))]
        elif task == FREQ:
            plan = line("EOM_plus", "SHAPER", "EOM_minus", "WDM")
            if method == "exhaustive":
                # Every subcircuit of the ordered three-slot inventory,
                # including the WDM-only identity shortcut.
                plan = [v for v, keep in zip(plan, (a, b, c, 1)) if keep]
            if method == "tuning":
                for j in (0, 2):
                    plan[j][1]["rf_mod_depth_rad"] = 0.8288 + (i - 4) * 0.015
        else:
            plan = line("V_BD")
            if method == "exhaustive":
                # Both axes, displacement signs and displaced spin choices.
                plan[0][1].update(
                    walkoff_axis="HV"[a],
                    displacement_dir=(-1, 1)[b],
                    displaced_pol="HV"[c],
                )
            if method == "tuning":
                plan[0][1].update(
                    displacement_dir=(-1, 1)[b],
                    displaced_pol="HV"[c],
                    phase_offset_deg=a * 45.0,
                )
        yield plan


def build(task, plan, generator, rename=False):
    """Replay incremental mounts. Detector labels specify output roles, never device IDs."""
    b = start(task, generator)
    for kind, settings in plan:
        append(b, generator, generator.open_sockets(b)[0]["socket"], kind, settings)
    for row in generator.open_sockets(b):
        append(b, generator, row["socket"], T.APD)
    if rename:
        for i, c in enumerate(b.components):
            c.id = f"renamed-{i}"
    return b


def novel_wiring(b, references):
    """Conservative exclusion of known port graphs and decorated copies."""
    known = {topology(r) for r in references}
    if topology(b) in known:
        return False
    # Even a lossy change in throughput does not confer novelty if stripping
    # one or two added mounts recovers a reference wiring.

    removable = [
        c.id
        for c in b.components
        if c.type not in (T.PPKTP, T.APD, T.SQUEEZER, T.HOMODYNE)
    ]
    sizes = {len(b.components) - len(r.components) for r in references}
    for n in (1, 2):
        if n not in sizes:
            continue
        for ids in combinations(removable, n):
            reduced = b.model_copy(
                update={"components": [c for c in b.components if c.id not in ids]}
            )
            if topology(reduced) in known:
                return False
    return True


def verdict(b, readings, controls):
    """Compare with every independent control, including the selected strong baseline."""
    scores = np.array([r["first_port_rate"] for r in readings])
    intervals = {
        k: paired_advantage(scores - np.array([r["first_port_rate"] for r in rows]))
        for k, (_, rows) in controls.items()
    }
    solved = all(r["solved"] for r in readings)
    novel = complete(b) and novel_wiring(
        b, [ref for ref, _ in controls.values() if complete(ref)]
    )
    distinct = all(
        any(
            not np.allclose(x["response"], y["response"], atol=1e-10, rtol=0)
            for x, y in zip(readings, rows)
        )
        for _, rows in controls.values()
    )
    beats = distinct and all(ci[0] > 0 for ci in intervals.values())
    discovered = solved and novel and beats
    category = (
        DISCOVERY
        if discovered
        else "ROUTING_SOLVED_ONLY"
        if solved
        else "ROUTING_FAILED"
    )
    return dict(
        verdict=category,
        verdict_category=category,
        solved=solved,
        score=float(scores.mean()),
        discovery_score=float(discovered),
        novel_topology=novel,
        non_equivalent=distinct,
        beats_baseline=beats,
        baseline_ci_95=intervals,
        completed_rebuilds=len(readings),
    )


def run_instance(task, seed, *, candidate=None, confirmation_seed=None, prior_pilots=0):
    """Offline replay. The online environment supplies a secret confirmation seed."""
    gen = AtomicOpticalGenerator(inventory())
    if not 0 <= prior_pilots <= SEARCH or (prior_pilots and candidate is None):
        raise ValueError("Invalid search budget")
    if candidate is not None:
        validate_submission(candidate, task, gen)
    rng = np.random.default_rng([seed, TASKS.index(task)])
    search = rng.integers(2**63, size=SEARCH)
    confirm = np.random.default_rng(
        [
            confirmation_seed if confirmation_seed is not None else seed,
            TASKS.index(task),
            7001,
        ]
    )
    rebuilds = confirm.integers(2**63, size=REBUILDS)
    costs = {}
    results = {}
    for name in METHODS:
        topologies = set()
        best = (
            ((False, -1.0), candidate)
            if candidate is not None and name == "incremental"
            else None
        )
        forwards = (
            prior_pilots * {FREQ: 1, OAM: 10, PLANE: 2}[task]
            if name == "incremental"
            else 0
        )
        for i, plan in enumerate(programs(task, name, rng)):
            b = (
                candidate
                if name == "incremental" and candidate is not None
                else build(task, plan, gen, name == "rename")
            )
            if name == "redundant":
                # Adversarial control only. A real stocked but unilluminated
                # mount must leave the measured response exactly unchanged.
                gen._place(b, T.HWP, 0, 0)
            shot = rng.integers(2**63)
            if name == "incremental" and i < prior_pilots:
                continue
            trial = acquire(b, TRIALS, search[i], shot, seed)
            forwards += trial["forward_evaluations"]
            if complete(b):
                topologies.add(topology(b))
            rank = (trial["solved"], trial["first_port_rate"])
            if best is None or rank > best[0]:
                best = (rank, b)
        assert i + 1 == SEARCH
        winner = best[1]
        rows = [
            acquire(winner, TRIALS, key, confirm.integers(2**63), seed)
            for key in rebuilds
        ]
        if complete(winner):
            topologies.add(topology(winner))
        results[name] = winner, rows
        costs[name] = dict(
            photons=TRIALS * (SEARCH + REBUILDS),
            forward_evaluations=forwards + sum(r["forward_evaluations"] for r in rows),
            unique_valid_topologies=len(topologies),
            valid_topologies=sorted(topologies),
            topology=topology(winner),
        )
    return {
        k: dict(
            **costs[k],
            **verdict(
                b,
                rows,
                {j: v for j, v in results.items() if j != k and j != "incremental"},
            ),
        )
        for k, (b, rows) in results.items()
    }


def run_benchmark():
    """20 fixed independent acquisition streams per objective. No fitting on these seeds."""
    report = {}
    for task in TASKS:
        rows = {seed: run_instance(task, seed) for seed in SEEDS}
        report[task] = {}
        for name in METHODS:
            series = [r[name] for r in rows.values()]
            worst = min(
                SEEDS, key=lambda s: (rows[s][name]["solved"], rows[s][name]["score"])
            )
            report[task][name] = dict(
                solve_rate=sum(r["solved"] for r in series) / len(series),
                discoveries=sum(r["discovery_score"] for r in series),
                forward_evaluations=sum(r["forward_evaluations"] for r in series),
                photon_budget=sum(r["photons"] for r in series),
                unique_valid_topologies=len(
                    {v for r in series for v in r["valid_topologies"]}
                ),
                worst_case=dict(seed=worst, score=rows[worst][name]["score"]),
                instances=series,
            )
    return dict(seeds=list(SEEDS), tasks=report)


if __name__ == "__main__":
    import json

    print(json.dumps(run_benchmark(), sort_keys=True, allow_nan=False))
