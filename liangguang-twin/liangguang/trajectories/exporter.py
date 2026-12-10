"""Export recorded RLVR trajectories into Raw, SFT, DPO, and GRPO training JSONL datasets."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from liangguang.core.types import EpisodeTrajectory

SYSTEM_PROMPT = (
    "You are an expert free-space quantum optics physicist operating the LiangGuang Twin optical bench "
    "(13 lab devices: PPKTP, DM, IF, BD, HWP, QWP, PBS, BS, Mirror, Lens, FC, SMF, APD). "
    "Diagnose optical faults, design circuits, perform active photon-budgeted measurements, and pass "
    "the deterministic RLVR verifier without violating any locked hardware or physical constraints."
)


def _prompt(traj: EpisodeTrajectory) -> list[dict[str, str]]:
    context = {"task_prompt": traj.task_prompt or f"Solve task {traj.task_id} (seed={traj.seed}).", "target_metadata": traj.target_metadata}
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
    ]


def _trajectory_to_messages(traj: EpisodeTrajectory) -> list[dict[str, Any]]:
    messages = _prompt(traj)
    for st in traj.steps:
        call_id = f"call_{traj.episode_id}_{st.step_idx}"
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": st.thought or f"Execute {st.action.action_type.value} on optical bench.",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": st.action.action_type.value,
                        "arguments": json.dumps(st.action.params, ensure_ascii=False),
                    },
                }
            ],
        }
        tool_msg: dict[str, Any] = {
            "role": "tool",
            "tool_call_id": call_id,
            "name": st.action.action_type.value,
            "content": json.dumps({**st.observation_summary, "step_reward": st.reward}, ensure_ascii=False),
        }
        messages.append(assistant_msg)
        messages.append(tool_msg)
    return messages


def export_raw_jsonl(trajectories: list[EpisodeTrajectory]) -> tuple[str, dict[str, Any]]:
    """Canonical step-by-step RLVR trajectory JSONL."""
    lines = [t.model_dump_json() for t in trajectories]
    return "\n".join(lines), {"format": "raw_jsonl", "records": len(lines)}


def export_sft_jsonl(
    trajectories: list[EpisodeTrajectory],
    only_passed: bool = True,
    min_reward: float = 0.75,
) -> tuple[str, dict[str, Any]]:
    """OpenAI/Anthropic multi-turn tool-use SFT dataset from verified trajectories."""
    records: list[str] = []
    for t in trajectories:
        if only_passed and not t.passed:
            continue
        if t.final_reward < min_reward:
            continue
        if not t.steps:
            continue
        rec = {
            "episode_id": t.episode_id,
            "task_id": t.task_id,
            "tier": t.tier.value,
            "seed": t.seed,
            "actor_type": t.actor_type,
            "model_name": t.model_name,
            "reward": t.final_reward,
            "terminal_reward": t.terminal_reward,
            "verification_hash": t.final_verification.verification_hash if t.final_verification else "",
            "messages": _trajectory_to_messages(t),
        }
        records.append(json.dumps(rec, ensure_ascii=False))
    return "\n".join(records), {"format": "sft_jsonl", "records": len(records)}


def export_dpo_jsonl(
    trajectories: list[EpisodeTrajectory],
    min_margin: float = 0.15,
) -> tuple[str, dict[str, Any]]:
    """DPO preference-pair JSONL pairing passing/high-reward vs failing/low-reward trajectories."""
    by_key: dict[tuple[str, int], list[EpisodeTrajectory]] = defaultdict(list)
    by_task: dict[str, list[EpisodeTrajectory]] = defaultdict(list)
    for t in trajectories:
        if not t.steps:
            continue
        by_key[(t.task_id, t.seed)].append(t)
        by_task[t.task_id].append(t)

    pairs: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()

    def build_pairs(group: list[EpisodeTrajectory], exact_seed_match: bool) -> None:
        ordered = sorted(group, key=lambda x: x.final_reward, reverse=True)
        for i, win in enumerate(ordered):
            for lose in ordered[i + 1 :]:
                margin = win.final_reward - lose.final_reward
                if win.target_metadata != lose.target_metadata or win.task_prompt != lose.task_prompt:
                    continue
                if margin <= 0 or margin < min_margin:
                    continue
                pair_key = (win.episode_id, lose.episode_id)
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                pairs.append(
                    {
                        "task_id": win.task_id,
                        "tier": win.tier.value,
                        "seed": win.seed,
                        "exact_seed_match": exact_seed_match,
                        "prompt": _prompt(win),
                        "chosen": _trajectory_to_messages(win)[2:],
                        "rejected": _trajectory_to_messages(lose)[2:],
                        "chosen_episode_id": win.episode_id,
                        "rejected_episode_id": lose.episode_id,
                        "chosen_reward": win.final_reward,
                        "chosen_terminal_reward": win.terminal_reward,
                        "rejected_terminal_reward": lose.terminal_reward,
                        "rejected_reward": lose.final_reward,
                        "reward_margin": round(margin, 4),
                        "rejected_violations": [
                            v.code for v in lose.final_verification.violations
                        ]
                        if lose.final_verification
                        else [],
                    }
                )

    for grp in by_key.values():
        build_pairs(grp, exact_seed_match=True)
    # Fallback cross-seed task-level pairing if same-seed pairs are scarce
    for grp in by_task.values():
        build_pairs(grp, exact_seed_match=False)

    lines = [json.dumps(p, ensure_ascii=False) for p in pairs]
    return "\n".join(lines), {"format": "dpo_jsonl", "records": len(lines)}


def export_grpo_jsonl(trajectories: list[EpisodeTrajectory]) -> tuple[str, dict[str, Any]]:
    """GRPO / RLOO grouped-rollout JSONL with verifiable group-normalized advantages."""
    groups: dict[tuple[str, int, str], list[EpisodeTrajectory]] = defaultdict(list)
    for t in trajectories:
        if t.steps:
            context = json.dumps([t.task_prompt, t.target_metadata], sort_keys=True)
            groups[(t.task_id, t.seed, context)].append(t)

    lines: list[str] = []
    for (task_id, seed, _), grp in sorted(groups.items()):
        rewards = [g.final_reward for g in grp]
        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / max(len(rewards), 1)
        std_r = (var_r**0.5) if var_r > 1e-12 else 1.0

        rec = {
            "task_id": task_id,
            "tier": grp[0].tier.value,
            "seed": seed,
            "prompt": _prompt(grp[0]),
            "group_size": len(grp),
            "mean_reward": round(mean_r, 4),
            "pass_rate": round(sum(1 for g in grp if g.passed) / len(grp), 4),
            "rollouts": [
                {
                    "episode_id": g.episode_id,
                    "actor_type": g.actor_type,
                    "model_name": g.model_name,
                    "passed": g.passed,
                    "reward": g.final_reward,
                    "terminal_reward": g.terminal_reward,
                    "advantage": round((g.final_reward - mean_r) / std_r, 4),
                    "total_steps": g.total_steps,
                    "verification_hash": g.final_verification.verification_hash if g.final_verification else "",
                    "messages": _trajectory_to_messages(g)[2:],
                }
                for g in grp
            ],
        }
        lines.append(json.dumps(rec, ensure_ascii=False))
    return "\n".join(lines), {"format": "grpo_jsonl", "records": len(lines)}
