"""U-curve attention modeling, mid-context cliff detection, and primacy/recency reordering."""
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


class BudgetConfigError(ValueError):
    """Raised when chunk definitions or budget policy parameters are invalid."""


@dataclass(frozen=True)
class BalancerPolicy:
    """Policy controlling token budget, U-curve depth penalty, and cliff thresholds."""

    token_budget: int = 4096
    context_window_limit: int = 8192
    trough_start: float = 0.30
    trough_end: float = 0.70
    high_relevance_threshold: float = 0.75
    cliff_utilization_threshold: float = 0.70
    recency_bias: float = 0.92


@dataclass(frozen=True)
class ContextChunk:
    """A candidate retrieved or pinned context chunk."""

    chunk_id: str
    text: str
    relevance: float
    token_count: int = 0
    pinned_role: str = "evidence"  # "system", "instruction", "evidence", "reference"
    must_keep: bool = False


@dataclass(frozen=True)
class PlacedChunk:
    """A chunk assigned to a specific normalized depth slot in the balanced prompt."""

    chunk_id: str
    pinned_role: str
    relevance: float
    token_count: int
    slot_index: int
    normalized_depth: float
    attention_weight: float
    zone: str  # "primacy", "trough", "recency"


@dataclass(frozen=True)
class AttentionCliffAlert:
    """Warning raised when high-value chunks fall into the mid-context attention trough."""

    code: str
    severity: str
    chunk_id: str
    normalized_depth: float
    message: str


@dataclass(frozen=True)
class BalanceReport:
    """Comparison between original linear order and U-curve balanced context layout."""

    total_candidate_tokens: int
    packed_tokens: int
    utilization_ratio: float
    baseline_expected_recall: float
    balanced_expected_recall: float
    recall_gain: float
    cliff_risk_before: float
    cliff_risk_after: float
    placed_chunks: Tuple[PlacedChunk, ...]
    dropped_chunk_ids: Tuple[str, ...]
    alerts_before: Tuple[AttentionCliffAlert, ...]
    alerts_after: Tuple[AttentionCliffAlert, ...]


def _estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4.0)) if text else 0


def _resolve_tokens(chunk: ContextChunk) -> int:
    return chunk.token_count if chunk.token_count > 0 else _estimate_tokens(chunk.text)


def attention_weight_at(
    normalized_depth: float,
    utilization_ratio: float,
    recency_bias: float = 0.92,
) -> float:
    """Model U-shaped positional attention weight in [0.15, 1.0]."""
    d = max(0.0, min(1.0, normalized_depth))
    u = max(0.0, min(1.5, utilization_ratio))
    edge_factor = min(1.0, ((d - 0.52) / 0.52) ** 2)
    trough_floor = max(0.25, 0.78 - 0.45 * min(1.0, u))
    base = trough_floor + (1.0 - trough_floor) * edge_factor
    if d > 0.52:
        base *= recency_bias + (1.0 - recency_bias) * (1.0 - (d - 0.52) / 0.48)
    return round(max(0.15, min(1.0, base)), 4)


def _zone_for(depth: float, policy: BalancerPolicy) -> str:
    if depth < policy.trough_start:
        return "primacy"
    if depth > policy.trough_end:
        return "recency"
    return "trough"


def _evaluate_sequence(
    ordered: Sequence[ContextChunk],
    policy: BalancerPolicy,
) -> Tuple[List[PlacedChunk], float, List[AttentionCliffAlert], float]:
    total_toks = sum(_resolve_tokens(c) for c in ordered)
    if total_toks == 0:
        return [], 0.0, [], 0.0
    util = total_toks / float(policy.context_window_limit)

    placed: List[PlacedChunk] = []
    alerts: List[AttentionCliffAlert] = []
    weighted_rel_sum = 0.0
    rel_sum = 0.0
    running_toks = 0

    for idx, chunk in enumerate(ordered):
        toks = _resolve_tokens(chunk)
        midpoint = (running_toks + toks / 2.0) / float(total_toks)
        running_toks += toks
        attn = attention_weight_at(midpoint, util, policy.recency_bias)
        zone = _zone_for(midpoint, policy)
        placed.append(
            PlacedChunk(
                chunk_id=chunk.chunk_id,
                pinned_role=chunk.pinned_role,
                relevance=chunk.relevance,
                token_count=toks,
                slot_index=idx,
                normalized_depth=round(midpoint, 4),
                attention_weight=attn,
                zone=zone,
            )
        )
        weighted_rel_sum += chunk.relevance * attn
        rel_sum += max(0.0, chunk.relevance)

        if zone == "trough" and chunk.relevance >= policy.high_relevance_threshold and util >= 0.45:
            alerts.append(
                AttentionCliffAlert(
                    code="HIGH_RELEVANCE_IN_TROUGH",
                    severity="high" if util >= policy.cliff_utilization_threshold else "medium",
                    chunk_id=chunk.chunk_id,
                    normalized_depth=round(midpoint, 4),
                    message=f"High-relevance chunk '{chunk.chunk_id}' sits at depth {midpoint:.2f} inside attention trough",
                )
            )

    expected_recall = round(weighted_rel_sum / rel_sum, 4) if rel_sum > 0 else 0.0
    trough_high = len(alerts)
    cliff_risk = round(min(1.0, (trough_high / max(1, len(ordered))) * (0.5 + 0.5 * min(1.0, util))), 4)
    return placed, expected_recall, alerts, cliff_risk


def balance_context_budget(
    chunks: Sequence[ContextChunk],
    policy: Optional[BalancerPolicy] = None,
) -> BalanceReport:
    """Pack chunks within token budget and reorder into U-curve primacy/recency layout."""
    cfg = policy or BalancerPolicy()
    if cfg.token_budget <= 0 or cfg.context_window_limit <= 0:
        raise BudgetConfigError("token_budget and context_window_limit must be positive")
    if cfg.token_budget > cfg.context_window_limit:
        raise BudgetConfigError("token_budget cannot exceed context_window_limit")
    if not chunks:
        raise BudgetConfigError("chunks must be non-empty")

    seen_ids = set()
    for c in chunks:
        if c.chunk_id in seen_ids:
            raise BudgetConfigError(f"Duplicate chunk_id '{c.chunk_id}'")
        seen_ids.add(c.chunk_id)
        if not (0.0 <= c.relevance <= 1.0):
            raise BudgetConfigError(f"Chunk '{c.chunk_id}' relevance must be in [0.0, 1.0]")

    total_candidate_tokens = sum(_resolve_tokens(c) for c in chunks)

    pinned_keep = [c for c in chunks if c.must_keep]
    optional = [c for c in chunks if not c.must_keep]
    optional_sorted = sorted(
        optional,
        key=lambda c: (c.relevance / max(1, _resolve_tokens(c)), c.relevance),
        reverse=True,
    )

    selected: List[ContextChunk] = []
    dropped: List[str] = []
    used = 0
    for c in pinned_keep:
        toks = _resolve_tokens(c)
        if used + toks > cfg.token_budget:
            raise BudgetConfigError(f"Must-keep chunks exceed token_budget ({used + toks} > {cfg.token_budget})")
        selected.append(c)
        used += toks

    for c in optional_sorted:
        toks = _resolve_tokens(c)
        if used + toks <= cfg.token_budget:
            selected.append(c)
            used += toks
        else:
            dropped.append(c.chunk_id)

    selected_ids = {c.chunk_id for c in selected}
    baseline_seq = [c for c in chunks if c.chunk_id in selected_ids]
    _, baseline_recall, alerts_before, risk_before = _evaluate_sequence(baseline_seq, cfg)

    systems = [c for c in selected if c.pinned_role == "system"]
    instructions = [c for c in selected if c.pinned_role == "instruction"]
    body = [c for c in selected if c.pinned_role not in ("system", "instruction")]
    body_desc = sorted(body, key=lambda c: c.relevance, reverse=True)

    head_slots: List[ContextChunk] = []
    tail_slots: List[ContextChunk] = []
    for idx, chunk in enumerate(body_desc):
        if idx % 2 == 0:
            head_slots.append(chunk)
        else:
            tail_slots.append(chunk)

    balanced_seq = systems + head_slots + list(reversed(tail_slots)) + instructions
    placed_after, balanced_recall, alerts_after, risk_after = _evaluate_sequence(balanced_seq, cfg)

    return BalanceReport(
        total_candidate_tokens=total_candidate_tokens,
        packed_tokens=used,
        utilization_ratio=round(used / float(cfg.context_window_limit), 4),
        baseline_expected_recall=baseline_recall,
        balanced_expected_recall=balanced_recall,
        recall_gain=round(balanced_recall - baseline_recall, 4),
        cliff_risk_before=risk_before,
        cliff_risk_after=risk_after,
        placed_chunks=tuple(placed_after),
        dropped_chunk_ids=tuple(dropped),
        alerts_before=tuple(alerts_before),
        alerts_after=tuple(alerts_after),
    )
