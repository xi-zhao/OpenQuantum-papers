"""Unified CLI for LiangGuang Twin (serve, mcp, tasks, eval, export)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from liangguang.paths import check_output, data_dir
from liangguang.agents.benchmark import run_benchmark
from liangguang.tasks.curriculum import list_task_specs
from liangguang.tasks.custom import Family, sample_procedural_design_task
from liangguang.trajectories.exporter import (
    export_dpo_jsonl,
    export_grpo_jsonl,
    export_raw_jsonl,
    export_sft_jsonl,
)
from liangguang.trajectories.store import TrajectoryStore, append_history, atomic_write
from liangguang.validation.runner import reference_value, run_full_validation

app = typer.Typer(name="liangguang", help="量光孪生 (LiangGuang Twin) — Quantum Optics Digital Twin & RLVR CLI")
console = Console()


@app.command()
def ray2d(preset: str = "fabry_perot", svg_out: Path | None = None,
          reflectivity: float | None = None, cavity_length_mm: float | None = None,
          perimeter_mm: float | None = None, phase_detune_deg: float | None = None,
          hwp_angle_deg: float | None = None, phase_shift_deg: float | None = None):
    """Trace a fabry_perot, triangular_sagnac or bowtie_ring bench and export a millimetre blueprint."""
    from liangguang.physics.continuous_ray import PRESETS, ContinuousRayEngine, render_continuous_ray_svg

    options = dict(reflectivity=reflectivity, cavity_length_mm=cavity_length_mm, perimeter_mm=perimeter_mm,
                   phase_detune_deg=phase_detune_deg, hwp_angle_deg=hwp_angle_deg, phase_shift_deg=phase_shift_deg)
    params = {key: value for key, value in options.items() if value is not None}
    try:
        bench = PRESETS[preset](**params)
        result = ContinuousRayEngine.simulate(bench)
    except (KeyError, TypeError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if svg_out:
        svg_out.write_text(render_continuous_ray_svg(bench, result), encoding="utf-8")
    typer.echo(json.dumps({k: result[k] for k in ("detectors", "fsr_hz", "total_power", "escaped_power", "truncated_ray_power")}))


@app.command()
def bench_physics(
    mode: str = typer.Option(..., help="multiphoton, oam or lindblad"),
    bench: Path | None = typer.Option(None, help="BenchState JSON; defaults to a worked optical bench"),
):
    """Run the session physics solver on a bench and emit its JSON measurements."""
    from liangguang.core.types import BenchState
    from liangguang.physics.bench_examples import hom_bench, oam_walk_bench, reservoir_bench
    from liangguang.physics.multiphoton_bench import simulate_multiphoton_bench
    from liangguang.physics.oam_bench import simulate_oam_bench
    from liangguang.physics.open_system_bench import simulate_open_system_bench

    options = {
        "multiphoton": (hom_bench, simulate_multiphoton_bench),
        "oam": (oam_walk_bench, simulate_oam_bench),
        "lindblad": (reservoir_bench, simulate_open_system_bench),
    }
    if mode not in options:
        raise typer.BadParameter("Expected multiphoton, oam or lindblad")
    example, solve = options[mode]
    model = BenchState.model_validate_json(bench.read_text()) if bench else example()
    typer.echo(json.dumps(solve(model), ensure_ascii=False))


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
    reload: bool = typer.Option(False, help="Enable auto-reload"),
) -> None:
    """Start the FastAPI + Web Optical Bench Studio server."""
    console.print(f"[bold cyan]量光孪生 (LiangGuang Twin)[/bold cyan] running at http://{host}:{port}")
    uvicorn.run("liangguang.api.server:app", host=host, port=port, reload=reload)


@app.command()
def mcp() -> None:
    """Start the Model Context Protocol (MCP) stdio server for tool-use agents."""
    from liangguang.mcp_server.server import main as mcp_main

    mcp_main()


@app.command()
def tasks(
    tier: Optional[str] = typer.Option(None, help="Filter by tier L1–L5 or MULTIDOF"),
    include_frontier: bool = False,
    include_multidof: bool = False,
) -> None:
    """List curriculum tasks and optionally the six frontier challenges."""
    specs = list_task_specs(
        include_frontier=include_frontier or (tier or "").upper() == "L5",
        include_multidof=include_multidof or (tier or "").upper() == "MULTIDOF",
    )
    if tier:
        specs = [s for s in specs if s.tier.value == tier.upper()]
    table = Table(title="LiangGuang Twin RLVR Curriculum")
    table.add_column("Tier", style="cyan", no_wrap=True)
    table.add_column("Task ID", style="bold", min_width=max((len(s.task_id) for s in specs), default=7), no_wrap=True)
    table.add_column("Title")
    table.add_column("Max Steps", justify="right")
    table.add_column("Budget / Mode")
    for s in specs:
        mode = f"Noisy ≤{s.max_integration_s}s" if s.hide_exact_probs else (f"Add {s.component_budget}" if s.component_budget else "Calibration")
        table.add_row(s.tier.value, s.task_id, s.title, str(s.max_steps), mode)
    console.print(table)


@app.command(name="frontier-eval")
def frontier_eval(tasks: str = "l5_bian_sic_povm,l5_gao_yang_lee_mzi", seeds: str = "42,101",
                  out: Path | None = None, max_sim_calls: int = 12000, max_steps: int = 80,
                  all_tasks: bool = typer.Option(False, "--all"), overwrite_frozen: bool = False):
    """Evaluate three blind design strategies on identical resource ceilings."""
    from liangguang.agents.frontier_benchmark import ALL_FRONTIER, run_frontier_ablation, save_report
    benchmarks = data_dir() / "benchmarks"
    out = out or (benchmarks if overwrite_frozen else benchmarks / "runs")
    frozen = {benchmarks.resolve(), Path(__file__).resolve().parents[1] / "data/benchmarks"}
    if out.resolve() in frozen and not overwrite_frozen:
        raise typer.BadParameter("Writing frozen reports requires --overwrite-frozen.")
    result = run_frontier_ablation(ALL_FRONTIER if all_tasks else [t.strip() for t in tasks.split(",")],
                                   [int(s) for s in seeds.split(",")], max_sim_calls, max_steps)
    save_report(result, out)
    console.print((out / "l5_ablation_report.md").read_text())


@app.command()
def discover(
    track: str = typer.Option("all", help="all, track1_drift_4port_polarimetry or track2a_correlated_drift_phase_sensing"),
    seeds: str = typer.Option("42,101", help="Comma-separated seeds, each run independently"),
    max_evals: int = typer.Option(32, min=1, help="Candidate budget per track and seed"),
    out: Optional[Path] = typer.Option(None, help="Run directory (default: data volume / benchmarks/runs)"),
):
    """Run an offline discovery rehearsal on the selected track(s)."""
    import hashlib
    from liangguang.discovery.tracks import REPORT_NAME, run_v2_offline_rehearsal

    directory = out or data_dir() / "benchmarks/runs"
    try:
        report = run_v2_offline_rehearsal(
            tuple(map(int, seeds.split(","))), track=track, max_evals=max_evals, output_dir=directory
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"evidence_status={report['evidence_status']}")
    for run in report["campaigns"]:
        typer.echo(f"{run['task_id']} seed={run['seed'][0]} stop_reason={run['stop_reason']}")
    for ext in ("json", "md"):
        path = directory / f"{REPORT_NAME}.{ext}"
        typer.echo(f"{path}  SHA-256 {hashlib.sha256(path.read_bytes()).hexdigest()}")


@app.command(name="paper-bench")
def paper_bench(
    solvers: str = typer.Option("random_blind,structured_blind", "--solvers", "--agents"),
    seeds: str = "42,101",
    llm_model: str = "gpt-4o",
    llm_base_url: Optional[str] = None,
    llm_timeout_s: float = 60.0,
    out: Optional[Path] = None,
):
    """Evaluate six public paper targets and the continuous-cavity supplement."""
    from liangguang.agents.paper_generalization import run_paper_generalization_benchmark, save_report
    try:
        directory = check_output(out or data_dir() / "benchmarks/runs")
        report = run_paper_generalization_benchmark(
            [s.strip() for s in solvers.split(",")], [int(s) for s in seeds.split(",")],
            dict(model=llm_model, base_url=llm_base_url, timeout_s=llm_timeout_s),
        )
        save_report(report, directory)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(directory / "paper_generalization_report.json")


@app.command()
def explore(
    list_worlds: bool = typer.Option(False, "--list"),
    arena: str = "arena_drift_polarimetry",
    seed: int = typer.Option(42, min=0),
    out: Path | None = None,
):
    """列出开放世界，或运行合成隐藏实验台的参考探索。"""
    from liangguang.env.exploration import (
        ALL_ARENAS as ARENAS,
        TITLES,
        list_arenas,
        run_reference_exploration_demo,
    )

    if list_worlds:
        for world in list_arenas(include_multidof=True):
            typer.echo(f"{world['title']} ({world['arena_id']}) · {world['max_steps']} 步 · "
                       f"{world['photon_budget']} 光子试次 · 强基线 {', '.join(world['strong_baselines'])}")
        for action, title in TITLES.items():
            typer.echo(f"{title}  {action}")
        return
    if arena not in ARENAS:
        raise typer.BadParameter("未知世界，请用 --list 查看")
    if out:
        out = out.resolve()
        if out.is_dir():
            raise typer.BadParameter("--out 需要 JSON 文件路径")
        try:
            check_output(out.parent)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
    trace = run_reference_exploration_demo(arena, seed)
    typer.echo(f"{ARENAS[arena][0]} · 合成隐藏实验台 · 参考演练")
    for row in trace["history"]:
        typer.echo(f"{row['step_index']:2d} {row['human_title']}  {row['human_summary']} "
                   f"剩余 {row['budget_remaining']['photon_trials']} 试次 · 奖励 {row['reward']:+g}")
    last = trace["history"][-1]
    typer.echo(f"最终裁决 {last['verdict_card']['verdict']} · 奖励 {last['reward']:+g}")
    if out:
        atomic_write(out, json.dumps(trace, ensure_ascii=False, indent=2))


@app.command()
def train_rl(out: Path = typer.Option(lambda: data_dir() / "benchmarks/runs", "--out", "--out-dir")):
    """Train the PPO policies and save both holdout reports."""
    from liangguang.agents.rl_trainer import generate, save

    save(generate(), out)
    typer.echo(out / "rl_learning_proof.json")


@app.command()
def custom_sample(family: Family = "target_state", seed: int = 42, holdout_topology: bool = False):
    """Sample a reproducible custom design specification."""
    spec = sample_procedural_design_task(family, seed, holdout_topology)
    typer.echo(spec.model_dump_json(exclude_none=True))


@app.command()
def dof_demo(preset: str = typer.Option(..., "--preset"), out: Optional[Path] = None):
    """Simulate a multi-DOF preset and optionally export its complete run sheet."""
    from liangguang.physics.dof_analysis import MultiExperiment, readouts, simulate
    from liangguang.physics.run_sheet import export_experiment_run_sheet

    try:
        bench = MultiExperiment(preset_id=preset).resolve()
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    sim = simulate(bench)
    table = Table(title=preset)
    table.add_column("Observable")
    table.add_column("Simulation")
    table.add_row("active_dofs", ", ".join(sim.active_dofs))
    for key, value in readouts(sim).items():
        table.add_row(key, json.dumps(value, ensure_ascii=False))
    for detector in sim.apds:
        table.add_row(detector.detector_id, f"{detector.exact_prob:.6g}")
    console.print(table)
    if out is not None:
        bundle = export_experiment_run_sheet(bench, out)
        typer.echo(json.dumps(bundle, ensure_ascii=False))
        if bundle.get("export_ok") is False:
            raise typer.Exit(1)


@app.command()
def dual_blueprint(preset: str = typer.Option("quantum_walk_3step", "--preset", "--paper"),
                   out: Path = typer.Option(lambda: data_dir() / "blueprints", "--out", "--out-dir"), theme: str = "print"):
    """Export the logical schematic, millimetre hole layout and optical BOM."""
    from liangguang.physics.layout import dual_blueprint as render, write_dual_blueprint
    from liangguang.physics.presets import build_preset

    files = write_dual_blueprint(render(build_preset(preset), theme=theme), out, preset)
    typer.echo(json.dumps(files, ensure_ascii=False))


@app.command()
def run_sheet(
    preset: str = typer.Option("he2026_hardy_kcbs", "--preset"),
    out: Path = typer.Option(..., "--out"),
    board_width_mm: Optional[float] = None,
    board_height_mm: Optional[float] = None,
):
    """Publish one version of the alignment drawings, BOM and all settings."""
    from liangguang.physics.presets import build_preset
    from liangguang.physics.run_sheet import export_experiment_run_sheet

    if (board_width_mm is None) != (board_height_mm is None):
        raise typer.BadParameter("Specify width and height together.")
    board = None if board_width_mm is None else [board_width_mm, board_height_mm]
    result = export_experiment_run_sheet(build_preset(preset), out, board_size_mm=board)
    typer.echo(json.dumps(result, ensure_ascii=False))
    if result.get("export_ok") is False:
        raise typer.Exit(1)


@app.command(name="eval")
def evaluate(
    agents: str = typer.Option("random,heuristic,expert", help="Comma-separated agent names"),
    seeds: str = typer.Option("42,101,202", help="Comma-separated seeds"),
    tasks_filter: Optional[str] = typer.Option(None, "--tasks", help="Comma-separated task IDs"),
    llm_model: Optional[str] = typer.Option(None),
    llm_base_url: Optional[str] = typer.Option(None),
    llm_timeout_s: float = typer.Option(60.0),
    llm_max_parse_retries: int = typer.Option(1, min=0),
    workers: int = typer.Option(4, help="Parallel rollout workers"),
    save: bool = typer.Option(True, help="Persist trajectories into data/trajectories"),
    out: Optional[Path] = typer.Option(None, help="Optional JSON report output path"),
) -> None:
    """Run concurrent RLVR benchmark evaluation and print Pass@1 leaderboard."""
    agent_list = [a.strip() for a in agents.split(",") if a.strip()]
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    task_list = (
        [t.strip() for t in tasks_filter.split(",") if t.strip()]
        if tasks_filter
        else None
    )

    store = TrajectoryStore()
    report = run_benchmark(
        task_ids=task_list,
        seeds=seed_list,
        agent_names=agent_list,
        agent_kwargs={
            name: {
                k: v
                for k, v in dict(
                    model=llm_model,
                    base_url=llm_base_url,
                    timeout_s=llm_timeout_s,
                    max_parse_retries=llm_max_parse_retries,
                ).items()
                if v is not None
            }
            for name in agent_list
            if name.lower() in ("llm", "openai")
        },
        max_workers=workers,
        store=store,
        save_trajectories=save,
    )

    table = Table(
        title=f"RLVR Benchmark ({report['total_episodes']} episodes in {report['elapsed_s']}s · {report['throughput_eps_per_s']} eps/s)"
    )
    table.add_column("Agent", style="bold cyan")
    table.add_column("Pass@1", justify="right")
    table.add_column("Mean Reward", justify="right")
    table.add_column("Mean Steps", justify="right")
    table.add_column("Hard Viol %", justify="right")
    for row in report["leaderboard"]:
        table.add_row(
            row["model_name"],
            f"{row['pass_at_1'] * 100:.1f}% ({row['passed']}/{row['episodes']})",
            f"{row['mean_reward']:.3f}",
            f"{row['mean_steps']:.1f}",
            f"{row['hard_violation_rate'] * 100:.1f}%",
        )
    console.print(table)
    if save:
        append_history(data_dir() / "benchmarks/history.json", report)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        console.print(f"[green]Saved benchmark report to {out}[/green]")


@app.command()
def export(
    fmt: str = typer.Option("sft", help="Dataset format: raw | sft | dpo | grpo"),
    out: Path = typer.Option(lambda: data_dir() / "exports/dataset.jsonl", help="Output JSONL path"),
    min_reward: float = typer.Option(0.75, help="Minimum reward for SFT"),
    min_margin: float = typer.Option(0.15, help="Minimum margin for DPO pairs"),
) -> None:
    """Export recorded trajectories into Raw / SFT / DPO / GRPO JSONL datasets."""
    store = TrajectoryStore()
    trajs = store.list_all()
    if fmt == "raw":
        content, meta = export_raw_jsonl(trajs)
    elif fmt == "sft":
        content, meta = export_sft_jsonl(trajs, only_passed=True, min_reward=min_reward)
    elif fmt == "dpo":
        content, meta = export_dpo_jsonl(trajs, min_margin=min_margin)
    elif fmt == "grpo":
        content, meta = export_grpo_jsonl(trajs)
    else:
        raise typer.BadParameter("fmt must be one of: raw, sft, dpo, grpo")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")
    console.print(f"[green]Exported {meta['records']} records ({meta['format']}) -> {out}[/green]")


@app.command()
def calibrate_published() -> None:
    """Fit shared optical offsets on published steps 1–5 and evaluate steps 6–7."""
    from liangguang.physics.published_source_data import calibrate_against_xue2020_published_exp

    result = calibrate_against_xue2020_published_exp()
    typer.echo(f"DOI {result['doi']}\nSource {result['url']}\nSHA-256 {result['sha256']}")
    for key, label in (("train", "Train (1–5)"), ("holdout", "Holdout (6–7)")):
        r = result[key]
        typer.echo(f"{label}  TVD {r['uncalibrated_tvd']:.7f} → {r['calibrated_tvd']:.7f}")
        if r["dof"]:
            typer.echo(f"  χ²/dof (step 7, {r['dof']} positive errors) "
                       f"{r['uncalibrated_chi2_per_dof']:.4f} → {r['calibrated_chi2_per_dof']:.4f}")
        else:
            typer.echo("  χ²/dof unavailable (no published error bars)")


@app.command()
def validate(
    out_dir: Path = typer.Option(lambda: data_dir() / "validation", help="Output directory for JSON + Markdown validation reports"),
) -> None:
    """Run 74 checks: Level 1 (24 cross-solver), Level 2 (40 paper checks), Level 3 (10 sim-to-real)."""
    report = run_full_validation(output_dir=out_dir)
    l1 = report["level1"]
    l2 = report["level2"]
    l3 = report.get("level3")

    t1 = Table(title=f"Level 1 · QuTiP {l1['qutip_version']} Cross-Solver Validation ({l1['passed_count']}/{l1['total_count']})")
    t1.add_column("ID", style="cyan")
    t1.add_column("Benchmark")
    t1.add_column("Metrics")
    t1.add_column("Result", justify="center")
    for c in l1["checks"]:
        m = ", ".join(f"{k}={v}" for k, v in c["metrics"].items())
        t1.add_row(c["id"], c["name"], m, "[green]PASS[/green]" if c["passed"] else "[red]FAIL[/red]")
    console.print(t1)

    t2 = Table(title=f"Level 2 · Published Paper Reproductions ({l2['passed_count']}/{l2['total_count']} · 2022–2026: {l2.get('recent_passed', 0)}/{l2.get('recent_count', 0)})")
    t2.add_column("ID", style="cyan")
    t2.add_column("Year", justify="center")
    t2.add_column("Group")
    t2.add_column("Citation")
    t2.add_column("Result", justify="center")
    for p in l2["papers"]:
        t2.add_row(p["id"], str(p.get("year", "—")), p.get("group", "—"), p["citation"], "[green]PASS[/green]" if p["passed"] else "[red]FAIL[/red]")
    console.print(t2)

    if l3:
        members = ", ".join(l3.get("published_exp_mean_gap_members", []))
        t3 = Table(title=f"Level 3 · Simulation Benchmarks ({l3['passed_count']}/{l3['total_count']} · 公开实测均值残差 {l3['published_exp_mean_gap_pct']}% [{members}] · 合成留出 TVD {l3['synthetic_system_id_holdout_tvd_pct']}%)")
        t3.add_column("ID", style="cyan")
        t3.add_column("Observable")
        t3.add_column("Reference")
        t3.add_column("Calibrated Twin")
        t3.add_column("Gap %", justify="right")
        t3.add_column("Result", justify="center")
        for s in l3["checks"]:
            if not s["passed"]:
                res_cell = "[red]FAIL[/red]"
            elif s.get("gate_scope") == "engineering_tolerance_only":
                res_cell = f"[yellow]PASS (工程容限, {s['residual_sigma']:+.1f}σ)[/yellow]"
            elif s.get("gate_scope") == "wigner_origin_1sigma_only":
                res_cell = "[yellow]PASS (仅判 W(0,0))[/yellow]"
            else:
                res_cell = "[green]PASS[/green]"
            t3.add_row(
                s["id"],
                s["evidence_label_zh"] + " · " + s["observable"],
                reference_value(s),
                f"{s['calibrated_twin_mean']} ± {s['calibrated_twin_std']}",
                f"{s['calibrated_gap_pct']}%",
                res_cell,
            )
        console.print(t3)

    console.print(
        f"[bold {'green' if report['all_passed'] else 'red'}]Validation {'ALL PASSED' if report['all_passed'] else 'FAILED'}[/bold {'green' if report['all_passed'] else 'red'}] "
        f"({report['summary']['total_passed']}/{report['summary']['total_checks']} in {report['elapsed_s']}s) -> {out_dir / 'VALIDATION_REPORT.md'}"
    )
    if not report["all_passed"]:
        raise typer.Exit(code=1)


@app.command()
def blueprint(
    preset: str = typer.Option("quantum_walk_3step", help="Core preset ID or any of the 23 Peng Xue paper IDs (e.g. P07-Xiao2020-NHSE, P18-Gao2024-YangLee)"),
    out: Path = typer.Option(lambda: data_dir() / "validation/LAB_ALIGNMENT_GUIDE.md", help="Output Markdown SOP path"),
    svg_out: Path | None = typer.Option(None, help="Optional 1:1 M6 Engineering Blueprint SVG path (defaults next to --out)"),
    theme: str = typer.Option("print", help="SVG theme: print (white paper) | dark (lab CAD)"),
) -> None:
    """Export both a 1:1 M6 Engineering Blueprint SVG and Markdown Alignment SOP for experimentalists."""
    from liangguang.physics.lab_engineering import format_alignment_guide_markdown, generate_alignment_guide
    from liangguang.physics.manufacturability import diagnose_bench_manufacturability, generate_blueprint_svg
    from liangguang.physics.presets import build_preset

    bench = build_preset(preset)
    guide = generate_alignment_guide(bench)
    diag = diagnose_bench_manufacturability(bench, compact=True)
    md = format_alignment_guide_markdown(guide, title=f"量光孪生 · 实验室装调参考指导书 ({preset})")
    svg = generate_blueprint_svg(bench, title=f"量光孪生 · 1:1 M6 装调工程蓝图 ({preset})", theme=theme)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    svg_path = svg_out or out.with_suffix(".svg")
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text(svg, encoding="utf-8")
    s = diag["summary"]
    console.print(
        f"[green]Exported 1:1 M6 Blueprint + Alignment SOP ({preset})[/green]\n"
        f"  Verdict: {s['verdict_zh']} (score={s['manufacturability_score']:.2f}, ΔOPL={s['max_opl_mismatch_um']} μm, collisions={s['mount_collision_count']})\n"
        f"  SVG:     {svg_path}\n"
        f"  SOP MD:  {out}"
    )


@app.command()
def papers() -> None:
    """List all 23 Peng Xue group (2015–2026) 13-device paper templates loadable by Humans and Agents."""
    from liangguang.physics.paper_templates import list_paper_templates

    items = list_paper_templates()
    t = Table(title=f"Peng Xue Group 13-Device Paper Templates ({len(items)} papers, 2015–2026)")
    t.add_column("Paper ID", style="cyan")
    t.add_column("Year", justify="center")
    t.add_column("Journal")
    t.add_column("Category")
    t.add_column("Key Experimental Observable")
    for it in items:
        t.add_row(it["paper_id"], str(it["year"]), it["journal"], it["category"], it["key_observables"])
    console.print(t)


@app.command()
def diagnose(
    preset: str = typer.Option("P18-Gao2024-YangLee", help="Preset or paper ID to audit"),
) -> None:
    """Run physical manufacturability audit (OPL mismatch, mount clearance, clipping, tightest tolerances)."""
    from liangguang.physics.manufacturability import diagnose_bench_manufacturability
    from liangguang.physics.presets import build_preset

    bench = build_preset(preset)
    d = diagnose_bench_manufacturability(bench, compact=True)
    s = d["summary"]
    console.print(
        f"[bold cyan]{preset}[/bold cyan] -> [bold]{s['verdict_zh']}[/bold] (score={s['manufacturability_score']:.2f})\n"
        f"  ΔOPL max = {s['max_opl_mismatch_um']} μm (L_c = {s['coherence_length_um']} μm) | "
        f"Collisions = {s['mount_collision_count']} | Clipping = {s['clipping_warning_count']} | Critical Tols = {s['critical_tolerance_count']}"
    )
    for fix in s["actionable_fixes"]:
        console.print(f"  [yellow]•[/yellow] {fix}")


@app.command()
def gaussian3d(
    preset: str = typer.Option("quantum_walk_3step", help="Preset ID: quantum_walk_3step | bell_chsh | mzi"),
    waist_um: float = typer.Option(28.0, help="Initial PPKTP beam waist w0 in micrometers"),
    delta_temp_c: float = typer.Option(0.0, help="Ambient temperature drift in Celsius"),
    lens_tilt_deg: float = typer.Option(0.0, help="Collimation lens tilt angle in degrees (Coddington astigmatism)"),
) -> None:
    """Trace 3D astigmatic Gaussian ABCD beam caustic, aperture clipping, thermal drift & 5 μm SMF overlap."""
    from liangguang.core.types import ComponentType
    from liangguang.physics.gaussian_3d import trace_3d_gaussian_bench
    from liangguang.physics.presets import build_preset

    bench = build_preset(preset)
    if abs(lens_tilt_deg) > 1e-6:
        for c in bench.components:
            if c.type == ComponentType.LENS:
                c.params["tilt_deg"] = lens_tilt_deg
    res = trace_3d_gaussian_bench(bench, initial_waist_um=waist_um, ambient_delta_temp_c=delta_temp_c)

    t = Table(title=f"3D Gaussian ABCD Beam Trace ({preset}, w₀={waist_um} μm, ΔT={delta_temp_c:+.1f}°C)")
    t.add_column("Element", style="cyan")
    t.add_column("z (mm)", justify="right")
    t.add_column("w_x (mm)", justify="right")
    t.add_column("w_y (mm)", justify="right")
    t.add_column("Clip T", justify="right")
    t.add_column("SA Strehl", justify="right")
    t.add_column("Δφ_T (°)", justify="right")
    for p in res["profile"]:
        if p["type"] == "FREE_SPACE":
            continue
        t.add_row(
            f"{p['component_id']} ({p['type']})",
            f"{p['z_mm']:.1f}",
            f"{p['wx_mm']:.4f}",
            f"{p['wy_mm']:.4f}",
            f"{p['clipping_transmission']:.5f}",
            f"{p['strehl_sa']:.5f}",
            f"{p['thermal_phase_deg']:+.2f}",
        )
    console.print(t)
    console.print(f"[cyan]Mode-Matching Advice:[/cyan] {res['mode_matching_advice']}")


@app.command()
def calibrate(
    csv_file: Path | None = typer.Option(None, help="Collaborator CSV count file (omit to run blind 27-param sub-0.3% demo)"),
    preset: str = typer.Option("quantum_walk_3step", help="Base preset ID for CSV calibration"),
    seed: int = typer.Option(2026, help="Random seed for blind benchmark demo"),
) -> None:
    """Fit a laboratory CSV or run the synthetic System-ID holdout benchmark."""
    from liangguang.core.types import ComponentType
    from liangguang.physics.presets import build_preset
    from liangguang.physics.system_id import (
        generate_blind_lab_benchmark,
        parse_lab_csv_to_settings,
        split_lab_settings,
        run_per_component_system_id,
    )

    if csv_file is not None:
        try:
            bench = build_preset(preset)
            det_ids = [c.id for c in bench.components if c.type == ComponentType.APD]
            rows = parse_lab_csv_to_settings(csv_file.read_text(encoding="utf-8"), det_ids, valid_component_ids={c.id for c in bench.components})
            cal, hold = split_lab_settings(rows)
            res = run_per_component_system_id(bench, calibration_settings=cal, holdout_settings=hold, reg_weight=0.35)
        except (ValueError, KeyError) as exc:
            raise typer.BadParameter(str(exc)) from exc
    else:
        res = generate_blind_lab_benchmark(seed=seed)

    if not res["converged"]:
        typer.echo("System-ID converged=false: fit did not converge", err=True)
        raise typer.Exit(1)
    typer.echo(f"converged=true train={res['num_calibration_settings']} holdout={res['num_holdout_settings']}")
    tr = res["train"]
    ho = res.get("holdout")
    console.print(
        f"[bold green]System-ID {'Converged' if res['converged'] else 'Did not converge'} ({res['num_fitted_params']} params in {res['elapsed_s']}s)[/bold green]\n"
        f"  Train TVD:   {tr['uncalibrated_tvd_pct']:.3f}% -> [bold cyan]{tr['calibrated_tvd_pct']:.3f}%[/bold cyan] "
        f"(Poisson floor {tr['poisson_floor_tvd_pct']:.3f}%)"
    )
    if ho:
        console.print(
            f"  Holdout TVD: {ho['uncalibrated_tvd_pct']:.3f}% -> [bold green]{ho['calibrated_tvd_pct']:.3f}%[/bold green] "
            f"(Poisson floor {ho['poisson_floor_tvd_pct']:.3f}%, χ²/dof={ho['reduced_chi2']})"
        )


@app.command()
def invent(
    target: str = typer.Option("dual_plane_3d_router", "--target", help="Target family ID (use --list to view all 6)"),
    list_targets: bool = typer.Option(False, "--list", help="List all 6 preset-candidate Multi-DOF optimization targets"),
    inventory: str = typer.Option("full_dof", help="Inventory profile: full_dof | xue_13"),
    seed: int = typer.Option(42, min=0),
    max_evals: int = typer.Option(200, min=20),
    out: Path | None = typer.Option(None, "--out", help="Optional directory to write SVG blueprints, BOM, and Run Sheet"),
) -> None:
    """Select and continuously optimize a preset Multi-DOF candidate topology with falsification and tolerance checks."""
    from liangguang.discovery.inventor import (
        InventionSpec,
        export_invention_bundle,
        invent_experiment,
        list_invention_targets,
    )

    if list_targets:
        t = Table(title="Preset-Candidate Multi-DOF Optimization Targets")
        t.add_column("Target ID", style="cyan")
        t.add_column("DOF")
        t.add_column("Xue-13?")
        t.add_column("Goal")
        for item in list_invention_targets():
            t.add_row(item["id"], item["dof"], "Yes" if item["works_with_xue_13"] else "No", item["goal_summary"])
        console.print(t)
        return

    try:
        spec = InventionSpec(
            target_family=target,  # type: ignore[arg-type]
            inventory_profile=inventory,  # type: ignore[arg-type]
            seed=seed,
            max_evals=max_evals,
        )
    except Exception as exc:
        raise typer.BadParameter(str(exc)) from exc

    res = invent_experiment(spec)
    gates = res.get("gates") or {}
    console.print(
        f"[bold cyan]{res['target_title']}[/bold cyan] ({res['target_family']}) -> "
        f"[bold {'green' if res['passed'] else 'yellow'}]{res['status']}[/bold {'green' if res['passed'] else 'yellow'}]\n"
        f"  Scope: {res.get('search_scope', 'preset_candidate_selection_and_continuous_optimization')}\n"
        f"  Score: {res['winning_score']:.5f} (threshold {res['threshold']}, bare={res['bare_baseline_score']:.3f}, random={res['random_baseline_score']:.3f})\n"
        f"  Evals: opt={res.get('optimization_evaluations', 0)}, random={res.get('random_baseline_evaluations', 0)}, verify={res.get('verification_evaluations', 0)}, total={res['total_evaluations']} in {res['elapsed_s']}s | Topology: {res.get('winning_topology', '—')} | Hash: {res.get('invention_hash', '—')}\n"
        f"  Gates: installable={gates.get('installable', False)} | lab_bench_verified={gates.get('lab_bench_verified', False)}"
    )
    if "falsification" in res:
        f = res["falsification"]
        console.print(f"  Causal Falsification: {f['control_name']} -> drop={f['drop']:.4f} ({'PASS' if f['passed'] else 'FAIL'})")
    if "tolerance_robustness" in res:
        r = res["tolerance_robustness"]
        console.print(f"  Lab Tolerance MC: mean={r['mean']:.4f}, min={r['min']:.4f}, std={r['std']:.4f}")
    if out is not None:
        files = export_invention_bundle(res, out)
        typer.echo(json.dumps(files, ensure_ascii=False))
    if not res["passed"]:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
