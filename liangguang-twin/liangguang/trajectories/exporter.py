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
    max_cross_seed_pairs_per_task: int = 64,
) -> tuple[str, dict[str, Any]]:
    """DPO preference-pair JSONL pairing passing/high-reward vs failing/low-reward trajectories."""
    if max_cross_seed_pairs_per_task < 0:
        raise ValueError("Cross-seed limit must be nonnegative")
    by_task = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in trajectories:
        if row.steps:
            context = json.dumps([row.task_prompt, row.target_metadata], sort_keys=True)
            by_task[row.task_id][context][row.seed].append(row)

    def ranked_pairs(winners, losers):
        for win in winners:
            for lose in losers:
                margin = win.final_reward - lose.final_reward
                if margin <= 0 or margin < min_margin:
                    break
                yield win, lose

    def cross_seed_pairs(pools):
        # Lowest-reward seeds first. Once a margin fails, higher minima fail too.
        ordered = sorted(pools.values(), key=lambda pool: pool[0].final_reward)
        for winners in ordered:
            for losers in ordered:
                if (
                    winners[-1].final_reward - losers[0].final_reward < min_margin
                    or winners[-1].final_reward <= losers[0].final_reward
                ):
                    break
                if winners is not losers:
                    yield from ranked_pairs(reversed(winners), losers)

    pairs = []
    seen = set()
    for contexts in by_task.values():
        remaining = max_cross_seed_pairs_per_task
        for seed_groups in contexts.values():
            for group in seed_groups.values():
                group.sort(key=lambda x: x.final_reward)
            exact = (
                pair
                for group in seed_groups.values()
                for pair in ranked_pairs(reversed(group), group)
            )
            for same_seed, candidates in (
                (True, exact),
                (False, cross_seed_pairs(seed_groups)),
            ):
                for win, lose in candidates:
                    if not same_seed and remaining == 0:
                        break
                    key = (win.episode_id, lose.episode_id)
                    if key in seen:
                        continue
                    seen.add(key)
                    if not same_seed:
                        remaining -= 1
                    pairs.append(
                        {
                            "task_id": win.task_id,
                            "tier": win.tier.value,
                            "seed": win.seed,
                            "exact_seed_match": same_seed,
                            "prompt": _prompt(win),
                            "chosen": _trajectory_to_messages(win)[2:],
                            "rejected": _trajectory_to_messages(lose)[2:],
                            "chosen_episode_id": win.episode_id,
                            "rejected_episode_id": lose.episode_id,
                            "chosen_reward": win.final_reward,
                            "chosen_terminal_reward": win.terminal_reward,
                            "rejected_reward": lose.final_reward,
                            "rejected_terminal_reward": lose.terminal_reward,
                            "reward_margin": round(
                                win.final_reward - lose.final_reward, 4
                            ),
                            "rejected_violations": [
                                v.code for v in lose.final_verification.violations
                            ]
                            if lose.final_verification
                            else [],
                        }
                    )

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
        varies = len(grp) > 1 and max(rewards) > min(rewards)
        std_r = var_r**0.5 if varies else 1.0

        rec = {
            "task_id": task_id,
            "tier": grp[0].tier.value,
            "seed": seed,
            "prompt": _prompt(grp[0]),
            "has_group_variance": varies,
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
                    "advantage": round((g.final_reward - mean_r) / std_r, 4) if varies else 0.0,
                    "total_steps": g.total_steps,
                    "verification_hash": g.final_verification.verification_hash if g.final_verification else "",
                    "messages": _trajectory_to_messages(g)[2:],
                }
                for g in grp
            ],
        }
        lines.append(json.dumps(rec, ensure_ascii=False))
    return "\n".join(lines), {"format": "grpo_jsonl", "records": len(lines)}
