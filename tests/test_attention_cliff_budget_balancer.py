"""Unit tests for attention-cliff-budget-balancer."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from attention_cliff_budget_balancer import (
    BalancerPolicy,
    BudgetConfigError,
    ContextChunk,
    attention_weight_at,
    balance_context_budget,
)
from attention_cliff_budget_balancer.cli import main


class TestAttentionCliffBudgetBalancer(unittest.TestCase):
    def test_u_curve_has_trough_in_middle(self):
        head = attention_weight_at(0.05, 0.9)
        mid = attention_weight_at(0.50, 0.9)
        tail = attention_weight_at(0.95, 0.9)
        self.assertGreater(head, mid)
        self.assertGreater(tail, mid)

    def test_reordering_improves_expected_recall(self):
        chunks = [
            ContextChunk("noise1", "filler", 0.2, 200),
            ContextChunk("noise2", "filler", 0.2, 200),
            ContextChunk("crit1", "root cause", 0.95, 180),
            ContextChunk("crit2", "hotfix diff", 0.92, 180),
            ContextChunk("noise3", "filler", 0.25, 200),
        ]
        report = balance_context_budget(chunks, BalancerPolicy(token_budget=1000, context_window_limit=1050))
        self.assertGreater(report.balanced_expected_recall, report.baseline_expected_recall)
        self.assertGreater(len(report.alerts_before), len(report.alerts_after))

    def test_must_keep_pins_never_evicted(self):
        chunks = [
            ContextChunk("sys", "system", 0.5, 100, "system", must_keep=True),
            ContextChunk("high", "high", 0.99, 250),
            ContextChunk("low", "low", 0.1, 200),
        ]
        report = balance_context_budget(chunks, BalancerPolicy(token_budget=360, context_window_limit=500))
        placed_ids = [p.chunk_id for p in report.placed_chunks]
        self.assertIn("sys", placed_ids)
        self.assertIn("high", placed_ids)
        self.assertEqual(report.dropped_chunk_ids, ("low",))

    def test_must_keep_exceeding_budget_raises(self):
        chunks = [ContextChunk("sys", "x", 1.0, 500, "system", must_keep=True)]
        with self.assertRaises(BudgetConfigError):
            balance_context_budget(chunks, BalancerPolicy(token_budget=300, context_window_limit=500))

    def test_duplicate_id_and_bad_relevance_raise(self):
        with self.assertRaises(BudgetConfigError):
            balance_context_budget([ContextChunk("a", "x", 0.5, 10), ContextChunk("a", "y", 0.6, 10)])
        with self.assertRaises(BudgetConfigError):
            balance_context_budget([ContextChunk("a", "x", 1.4, 10)])

    def test_cli_demo_and_input(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertGreaterEqual(data["recall_gain"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "chunks.json"
            p.write_text(
                json.dumps([
                    {"chunk_id": "a", "text": "alpha", "relevance": 0.2, "token_count": 100},
                    {"chunk_id": "b", "text": "beta", "relevance": 0.95, "token_count": 100},
                    {"chunk_id": "c", "text": "gamma", "relevance": 0.2, "token_count": 100},
                ]),
                encoding="utf-8",
            )
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = main(["--input", str(p), "--budget", "350", "--window", "400", "--json"])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(buf2.getvalue())["order"][0], "b")


if __name__ == "__main__":
    unittest.main()
