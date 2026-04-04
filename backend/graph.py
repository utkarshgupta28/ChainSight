"""
LangGraph pipeline for ChainSight.

Topology:
           ┌──────────────────┐
           │    START node    │  (validates input, sets job metadata)
           └────────┬─────────┘
                    │ fan-out (tier-gated)
       ┌────────────┼────────────┬──────────────┐
       ▼            ▼            ▼              ▼
 history_agent  counterparty  behavior_agent  token_agent
   (always)    (deep/compl.)  (always, after  (deep/compl.)
                               history)
       └──────────────┴────────────┴──────────────┘
                    │ merge
                    ▼
              score_node          (runs scoring.calculate_risk_score)
                    │
                    ▼
           synthesis_agent        (LLM or template report)
                    │
                    ▼
                  END

Tier gating:
  basic      → history_agent + behavior_agent only
  deep       → all four agents
  compliance → all four agents + flow_summary + cost_basis computed after
"""

from __future__ import annotations

import asyncio
import logging
import sys
import os
import uuid
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from langgraph.graph import StateGraph, START, END

from models  import ChainSightState
from scoring import calculate_risk_score
from agents  import (
    history_agent,
    counterparty_agent,
    behavior_agent,
    token_agent,
    synthesis_agent,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Compliance extras: inflow/outflow breakdown + cost basis per token
# ---------------------------------------------------------------------------

def _compute_flow_summary(wallet: str, tx_history: list) -> dict:
    """
    Normalised inflow vs outflow breakdown per token.

    Returns:
        {
            "by_token":      list of {token, inflow_usd, outflow_usd, net_usd, tx_count},
            "total_inflow":  float,
            "total_outflow": float,
            "net_flow":      float,   # positive = net receiver
        }
    """
    flows: dict[str, dict] = {}

    for tx in tx_history:
        if isinstance(tx, dict):
            symbol    = tx.get("token_symbol", "ETH")
            value_usd = float(tx.get("value_usd", 0.0) or 0.0)
            incoming  = bool(tx.get("is_incoming", False))
        else:
            symbol    = getattr(tx, "token_symbol", "ETH")
            value_usd = float(getattr(tx, "value_usd", 0.0) or 0.0)
            incoming  = bool(getattr(tx, "is_incoming", False))

        if symbol not in flows:
            flows[symbol] = {"inflow_usd": 0.0, "outflow_usd": 0.0, "tx_count": 0}
        if incoming:
            flows[symbol]["inflow_usd"] += value_usd
        else:
            flows[symbol]["outflow_usd"] += value_usd
        flows[symbol]["tx_count"] += 1

    rows: list[dict] = []
    total_in  = 0.0
    total_out = 0.0
    for sym, data in flows.items():
        net = data["inflow_usd"] - data["outflow_usd"]
        rows.append({
            "token":       sym,
            "inflow_usd":  round(data["inflow_usd"],  2),
            "outflow_usd": round(data["outflow_usd"], 2),
            "net_usd":     round(net, 2),
            "tx_count":    data["tx_count"],
        })
        total_in  += data["inflow_usd"]
        total_out += data["outflow_usd"]

    rows.sort(key=lambda x: abs(x["net_usd"]), reverse=True)
    return {
        "by_token":      rows,
        "total_inflow":  round(total_in,  2),
        "total_outflow": round(total_out, 2),
        "net_flow":      round(total_in - total_out, 2),
    }


def _compute_cost_basis(tx_history: list, token_exposure: dict) -> list:
    """
    Estimate cost basis per token from inbound transaction history.

    Returns list of:
        {token, total_inflow_usd, current_value_usd, unrealized_pnl_usd, pnl_pct}
    """
    inflows: dict[str, float] = {}

    for tx in tx_history:
        if isinstance(tx, dict):
            symbol    = tx.get("token_symbol", "ETH")
            value_usd = float(tx.get("value_usd", 0.0) or 0.0)
            incoming  = bool(tx.get("is_incoming", False))
        else:
            symbol    = getattr(tx, "token_symbol", "ETH")
            value_usd = float(getattr(tx, "value_usd", 0.0) or 0.0)
            incoming  = bool(getattr(tx, "is_incoming", False))

        if incoming:
            inflows[symbol] = inflows.get(symbol, 0.0) + value_usd

    positions = token_exposure.get("positions", [])
    pos_map   = {p["symbol"]: p for p in positions} if positions else {}

    result: list[dict] = []
    for symbol, total_cost in inflows.items():
        pos         = pos_map.get(symbol, {})
        current_val = float(pos.get("value_usd", 0.0))
        pnl         = round(current_val - total_cost, 2)
        result.append({
            "token":               symbol,
            "total_inflow_usd":    round(total_cost,  2),
            "current_value_usd":   round(current_val, 2),
            "unrealized_pnl_usd":  pnl,
            "pnl_pct":             round(pnl / total_cost * 100, 1) if total_cost > 0 else 0.0,
        })

    result.sort(key=lambda x: x["total_inflow_usd"], reverse=True)
    return result


# ---------------------------------------------------------------------------
# Helper: run data agents with tier-based gating
# ---------------------------------------------------------------------------

async def _run_data_agents(state: dict) -> dict:
    """
    Fan-out gated by report_tier:
      basic      → history_agent only, then behavior_agent
      deep       → history + counterparty + token in parallel, then behavior_agent
      compliance → same as deep + _compute_flow_summary + _compute_cost_basis
    """
    wallet = state["wallet_address"]
    tier   = state.get("report_tier", "basic")
    logger.info("[graph] starting data agents for %s (tier=%s)", wallet, tier)

    merged: dict[str, Any] = {}

    if tier == "basic":
        # Only history — no counterparty table or token pie
        try:
            merged.update(await history_agent(state))
        except Exception as exc:
            logger.error("[graph] history_agent failed: %s", exc)

        # behavior_agent needs tx_history
        try:
            merged.update(await behavior_agent({**state, **merged}))
        except Exception as exc:
            logger.error("[graph] behavior_agent failed: %s", exc)
            merged["anomaly_score"] = 0.0

    else:
        # deep + compliance: all three data agents in parallel
        results = await asyncio.gather(
            history_agent(state),
            counterparty_agent(state),
            token_agent(state),
            return_exceptions=True,
        )
        for name, result in zip(["history_agent", "counterparty_agent", "token_agent"], results):
            if isinstance(result, Exception):
                logger.error("[graph] %s failed: %s", name, result)
            else:
                merged.update(result)

        # behavior_agent runs after history completes
        try:
            merged.update(await behavior_agent({**state, **merged}))
        except Exception as exc:
            logger.error("[graph] behavior_agent failed: %s", exc)
            merged["anomaly_score"] = 0.0

        # Compliance-only extras
        if tier == "compliance":
            tx_hist = merged.get("tx_history", [])
            tok_exp = merged.get("token_exposure", {})
            merged["flow_summary"] = _compute_flow_summary(wallet, tx_hist)
            merged["cost_basis"]   = _compute_cost_basis(tx_hist, tok_exp)
            logger.info("[graph] compliance extras computed")

    logger.info("[graph] data agents complete (tier=%s)", tier)
    return merged


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------

async def init_node(state: dict) -> dict:
    """Assign a job ID and normalise inputs."""
    return {
        **state,
        "job_id":           state.get("job_id") or str(uuid.uuid4())[:8],
        "wallet_address":   state["wallet_address"].lower(),
        "payment_verified": state.get("payment_verified", False),
    }


async def data_collection_node(state: dict) -> dict:
    """Run data agents (gated by tier) and merge results into state."""
    partial = await _run_data_agents(state)
    return {**state, **partial}


async def score_node(state: dict) -> dict:
    """Compute the composite risk score from all collected signals."""
    score, level, red_flags = calculate_risk_score(
        anomaly_score  = state.get("anomaly_score", 0.0),
        counterparties = state.get("counterparties", []),
        token_exposure = state.get("token_exposure", {}),
        tx_history     = state.get("tx_history", []),
        report_tier    = state.get("report_tier", "basic"),
    )
    logger.info("[graph] score_node: score=%d level=%s flags=%d", score, level, len(red_flags))
    return {
        **state,
        "risk_score": score,
        "risk_level": level,
        "red_flags":  red_flags,
    }


# ---------------------------------------------------------------------------
# Build the StateGraph
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    """Construct and compile the ChainSight LangGraph pipeline."""
    builder = StateGraph(dict)

    builder.add_node("init",            init_node)
    builder.add_node("data_collection", data_collection_node)
    builder.add_node("score",           score_node)
    builder.add_node("synthesis",       synthesis_agent)

    builder.add_edge(START,             "init")
    builder.add_edge("init",            "data_collection")
    builder.add_edge("data_collection", "score")
    builder.add_edge("score",           "synthesis")
    builder.add_edge("synthesis",        END)

    return builder.compile()


# Compiled graph singleton — imported by main.py
graph = build_graph()


# ---------------------------------------------------------------------------
# Convenience wrapper used by the FastAPI endpoints
# ---------------------------------------------------------------------------

async def run_pipeline(
    wallet_address:   str,
    report_tier:      str  = "basic",
    payment_verified: bool = False,
    job_id:           str  = "",
) -> dict[str, Any]:
    """
    Run the full ChainSight pipeline for a wallet.
    Returns the final state dict (risk_score, report, flow_summary, etc.).
    """
    initial_state: dict[str, Any] = {
        "wallet_address":   wallet_address,
        "report_tier":      report_tier,
        "payment_verified": payment_verified,
        "job_id":           job_id or str(uuid.uuid4())[:8],
        # Initialise all expected keys so downstream nodes never KeyError
        "tx_history":       [],
        "counterparties":   [],
        "anomaly_score":    0.0,
        "token_exposure":   {},
        "flow_summary":     {},
        "cost_basis":       [],
        "risk_score":       0,
        "risk_level":       "LOW",
        "red_flags":        [],
        "report":           "",
        "error":            None,
    }
    logger.info("[graph] run_pipeline wallet=%s tier=%s", wallet_address, report_tier)
    result = await graph.ainvoke(initial_state)
    return result
