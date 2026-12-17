"""Attention Cliff Budget Balancer: U-curve primacy/recency chunk placement within token budgets."""
from .core import (
    AttentionCliffAlert,
    BalanceReport,
    BalancerPolicy,
    BudgetConfigError,
    ContextChunk,
    PlacedChunk,
    attention_weight_at,
    balance_context_budget,
)

__version__ = "0.1.0"
__all__ = [
    "AttentionCliffAlert",
    "BalanceReport",
    "BalancerPolicy",
    "BudgetConfigError",
    "ContextChunk",
    "PlacedChunk",
    "attention_weight_at",
    "balance_context_budget",
]
