"""CLI entrypoint for attention-cliff-budget-balancer."""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .core import BalancerPolicy, BudgetConfigError, ContextChunk, balance_context_budget


def _demo_chunks() -> List[ContextChunk]:
    return [
        ContextChunk("sys-rules", "Enforce deterministic outputs.", 1.0, 80, "system", must_keep=True),
        ContextChunk("bg-1", "Historical Q1 changelog notes.", 0.25, 220, "reference"),
        ContextChunk("bg-2", "Unrelated dependency table.", 0.20, 240, "reference"),
        ContextChunk("key-trace", "NullPointerError in auth/session.py:88.", 0.96, 180, "evidence"),
        ContextChunk("key-diff", "Commit a91f changed JWT expiry to 0.", 0.92, 160, "evidence"),
        ContextChunk("bg-3", "Old deployment script comments.", 0.30, 210, "reference"),
        ContextChunk("user-ask", "Fix auth regression and add regression test.", 0.98, 70, "instruction", must_keep=True),
    ]


def _load_chunks(path: Path) -> List[ContextChunk]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise BudgetConfigError("Input JSON must be a list of chunk objects")
    return [
        ContextChunk(
            chunk_id=str(item["chunk_id"]),
            text=str(item.get("text", "")),
            relevance=float(item["relevance"]),
            token_count=int(item.get("token_count", 0)),
            pinned_role=str(item.get("pinned_role", "evidence")),
            must_keep=bool(item.get("must_keep", False)),
        )
        for item in raw
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="attention-cliff-budget-balancer",
        description="Detect mid-context attention-cliff risk and balance chunks via U-curve placement.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in attention-cliff demo")
    parser.add_argument("--input", type=Path, help="Path to JSON file of context chunks")
    parser.add_argument("--budget", type=int, default=1200, help="Token budget (default: 1200)")
    parser.add_argument("--window", type=int, default=1300, help="Context window limit (default: 1300)")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report")
    args = parser.parse_args(argv)

    if not args.demo and not args.input:
        parser.print_help(sys.stderr)
        return 2

    try:
        chunks = _demo_chunks() if args.demo else _load_chunks(args.input)
        report = balance_context_budget(
            chunks,
            BalancerPolicy(token_budget=args.budget, context_window_limit=args.window),
        )
    except (OSError, KeyError, TypeError, ValueError, BudgetConfigError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        payload = {
            "packed_tokens": report.packed_tokens,
            "utilization_ratio": report.utilization_ratio,
            "baseline_expected_recall": report.baseline_expected_recall,
            "balanced_expected_recall": report.balanced_expected_recall,
            "recall_gain": report.recall_gain,
            "cliff_risk_before": report.cliff_risk_before,
            "cliff_risk_after": report.cliff_risk_after,
            "order": [p.chunk_id for p in report.placed_chunks],
            "dropped": list(report.dropped_chunk_ids),
        }
        print(json.dumps(payload, indent=2))
    else:
        print(f"Packed: {report.packed_tokens} tokens (util {report.utilization_ratio:.1%})")
        print(f"Recall: {report.baseline_expected_recall:.3f} -> {report.balanced_expected_recall:.3f} (+{report.recall_gain:.3f})")
        print(f"Placed order: {' -> '.join(p.chunk_id for p in report.placed_chunks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
