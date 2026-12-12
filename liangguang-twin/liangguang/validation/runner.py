"""Unified Level 1 + Level 2 (paper observables) + Level 3 (Public Sim-to-Real) Validation Runner."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from liangguang.validation.level1_cross_solver import run_level1_validation
from liangguang.validation.level2_papers import run_level2_validation
from liangguang.validation.level3_sim2real import run_level3_sim2real_validation


def _md_cell(value: Any) -> str:
    return str(value).replace("|", "\\|")


def reference_value(check: dict[str, Any]) -> str:
    if check["evidence_type"] == "literature_envelope":
        return f"{check['envelope_center']} ± {check['envelope_half_width']}（包络）"
    if check.get("published_exp") is not None:
        return f"{check['published_exp']} ± {check['published_err']}"
    if check["evidence_type"] == "published_source_data":
        return str(check.get("reference_label") or "Fig. 3 逐格点实测")
    return "—"


def generate_markdown_report(report: dict[str, Any]) -> str:
    l1 = report["level1"]
    l2 = report["level2"]
    l3 = report.get("level3")
    lines: list[str] = [
        "# 量光孪生 (LiangGuang Twin) · 物理正确性验证报告 (Level 1 + Level 2 + Level 3)",
        "",
        f"- **生成时间**：`{report['generated_at']}`",
        f"- **独立交叉求解器**：`QuTiP {l1['qutip_version']}`、Perceval SLOS、LightPipes，以及解析公式与统计检验",
        f"- **总体结论**：**{'全部通过 (ALL PASSED)' if report['all_passed'] else '存在未通过项'}** "
        f"（Level 1: `{l1['passed_count']}/{l1['total_count']}` · "
        f"Level 2: `{l2['passed_count']}/{l2['total_count']}` (近五年 2022–2026: `{l2.get('recent_passed', 0)}/{l2.get('recent_count', 0)}`) · "
        + (f"Level 3 Sim-to-Real: `{l3['passed_count']}/{l3['total_count']}` (公开实测均值残差 `{l3['mean_sim2real_gap_pct']}%`) · " if l3 else "")
        + f"总耗时 `{report['elapsed_s']}s`）",
        "",
        "---",
        "",
        "## Level 1 · 独立物理求解器交叉验证（QuTiP 5.x + 解析真值 + 统计审计）",
        "",
        "| 编号 | 验证项目 | 独立参考基准 | 关键量化指标 | 验收标准 | 结论 |",
        "|---|---|---|---|---|---|",
    ]
    for c in l1["checks"]:
        m_str = ", ".join(f"`{k}={v}`" for k, v in c["metrics"].items())
        status = "**PASS**" if c["passed"] else "**FAIL**"
        lines.append(f"| `{c['id']}` | {c['name']} | {c['reference']} | {m_str} | {c['threshold']} | {status} |")

    by_group = l2.get("by_group", {})
    group_summary = " · ".join(f"{g}: `{v['passed']}/{v['total']}`" for g, v in by_group.items())
    lines.extend(
        [
            "",
            "---",
            "",
            f"## Level 2 · {l2.get('title', '顶刊自由空间量子光学实验论文复现')}",
            "",
            f"- **分组通过率**：{group_summary}" if group_summary else "",
            f"- **近五年 (2022–2026) 前沿实验**：`{l2.get('recent_passed', 0)}/{l2.get('recent_count', 0)}`",
            "",
            "| 编号 | 年份 | 课题组 / 分类 | 论文出处 | 复现物理现象 | 核心量化结果 | 结论 |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for p in l2["papers"]:
        m_str = ", ".join(f"`{k}={v}`" for k, v in p["metrics"].items())
        status = "**PASS**" if p["passed"] else "**FAIL**"
        grp = p.get("group", "—")
        yr = p.get("year", "—")
        lines.append(f"| `{p['id']}` | `{yr}` | {grp} | {p['citation']} | {p['title']} | {m_str} | {status} |")

    if l3:
        members = ", ".join(l3.get("published_exp_mean_gap_members", []))
        lines.extend(
            [
                "",
                "---",
                "",
                f"## Level 3 · {l3['title']}",
                "",
                f"- 公开实测均值残差（绝对差的百分点） `{l3['published_exp_mean_gap_pct']}%`（成员：`{members}`；不含后续 4 项多自由度 arXiv 留出）",
                f"- 合成 27 参自测留出 TVD `{l3['synthetic_system_id_holdout_tvd_pct']}%`",
                "",
                "| 编号 | 证据来源与出处 | 观测量 | 参考值 | 理想孪生 | 硬件容差孪生 | 差值 / 留出 TVD | 结论 |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for s in l3["checks"]:
            if not s["passed"]:
                status = "**FAIL**"
            elif s.get("gate_scope") == "engineering_tolerance_only":
                status = f"**PASS** (工程容限; `{s['residual_sigma']:+.1f}σ`)"
            elif s.get("gate_scope") == "wigner_origin_1sigma_only":
                status = "**PASS** (仅判 W(0,0); F 另列)"
            else:
                status = "**PASS**"
            lines.append(
                f"| `{_md_cell(s['id'])}` | {_md_cell(s['evidence_label_zh'])} · {_md_cell(s['citation'])} · {_md_cell(s['source_reference_detail'])} | {_md_cell(s['observable'])} ({_md_cell(s['unit'])}) | `{_md_cell(reference_value(s))}` "
                f"| `{_md_cell(s['ideal_twin'])}` | `{_md_cell(s['calibrated_twin_mean'])} ± {_md_cell(s['calibrated_twin_std'])}` "
                f"| `{_md_cell(s['calibrated_gap_pct'])}%` | {_md_cell(status)} |"
            )

        for row in l3["checks"]:
            if row["evidence_type"] == "published_source_data":
                lines.extend(["", row["note"]])

    lines.extend(["", "### Level 2 论文复现细项说明", ""])
    for p in l2["papers"]:
        lines.append(f"#### {p['id']} ({p.get('year', '')}) · {p['title']}")
        lines.append(f"- **分类**：`{p.get('group', '—')}` · `{p.get('era', '—')}`")
        doi_part = f" · DOI: `{p['doi']}`" if p.get("doi") else ""
        arx_part = f" · arXiv: `https://arxiv.org/abs/{p['arxiv']}`" if p.get("arxiv") else ""
        lines.append(f"- **文献**：{p['citation']}{doi_part}{arx_part}")
        lines.append(f"- **模板器件**：`{', '.join(p['devices_used'])}`")
        lines.append(f"- **验收标准**：{p['threshold']}")
        if p.get("method_note"):
            lines.append(p["method_note"])
        lines.append(f"- **仿真与对照指标**：`{json.dumps(p['metrics'], ensure_ascii=False)}`")
        lines.append("")

    return "\n".join(lines)


def run_full_validation(output_dir: str | Path | None = "data/validation") -> dict[str, Any]:
    """Run complete Level 1 + Level 2 (paper observables) + Level 3 (Sim-to-Real) verification suite."""
    t0 = time.perf_counter()
    l1 = run_level1_validation()
    l2 = run_level2_validation()
    l3 = run_level3_sim2real_validation()
    elapsed = round(time.perf_counter() - t0, 3)

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": elapsed,
        "all_passed": bool(l1["all_passed"] and l2["all_passed"] and l3["all_passed"]),
        "summary": {
            "level1_passed": l1["passed_count"],
            "level1_total": l1["total_count"],
            "level2_passed": l2["passed_count"],
            "level2_total": l2["total_count"],
            "level2_recent_passed": l2.get("recent_passed", 0),
            "level2_recent_total": l2.get("recent_count", 0),
            "level3_passed": l3["passed_count"],
            "level3_total": l3["total_count"],
            "total_passed": l1["passed_count"] + l2["passed_count"] + l3["passed_count"],
            "total_checks": l1["total_count"] + l2["total_count"] + l3["total_count"],
        },
        "level1": l1,
        "level2": l2,
        "level3": l3,
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        (out / "VALIDATION_REPORT.md").write_text(generate_markdown_report(report), encoding="utf-8")

    return report
