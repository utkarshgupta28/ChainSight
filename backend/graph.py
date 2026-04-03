"""
LangGraph pipeline for ChainSight.

Topology:
           ┌──────────────────┐
           │    START node    │  (validates input, sets job metadata)
           └────────┬─────────┘
                    │ fan-out (parallel)
       ┌────────────┼────────────┬──────────────┐
       ▼            ▼            ▼              ▼
 history_agent  counterparty  behavior_agent  token_agent
       │              │            │              │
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

The four data-gathering agents (1-4) run in parallel via LangGraph's
Send API.  Results are merged into the shared state before scoring.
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
# Helper: run four agents concurrently and merge their outputs
# ---------------------------------------------------------------------------

async def _run_parallel_agents(state: dict) -> dict:
    """
    Fan-out: run history, counterparty, behavior, and token agents concurrently.
    Merges all returned partial-state dicts back into a single dict.
    """
    wallet = state["wallet_address"]
    logger.info("[graph] starting parallel agents for %s", wallet)

    results = await asyncio.gather(
        history_agent(state),
        counterparty_agent(state),
        token_agent(state),
        return_exceptions=True,
    )

    merged: dict[str, Any] = {}
    names  = ["history_agent", "counterparty_agent", "token_agent"]
    for name, result in zip(names, results):
        if isinstance(result, Exception):
            logger.error("[graph] %s failed: %s", name, result)
        else:
            merged.update(result)

    # behavior_agent needs tx_history — run after history completes
    state_with_history = {**state, **merged}
    try:
        behavior_result = await behavior_agent(state_with_history)
        merged.update(behavior_result)
    except Exception as exc:
        logger.error("[graph] behavior_agent failed: %s", exc)
        merged["anomaly_score"] = 0.0

    logger.info("[graph] parallel agents complete")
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
    """Run all four data agents in parallel and merge results."""
    partial = await _run_parallel_agents(state)
    # Merge agent outputs INTO the full state so downstream nodes see everything
    return {**state, **partial}


async def score_node(state: dict) -> dict:
    """Compute the composite risk score from all collected signals."""
    score, level, red_flags = calculate_risk_score(
        anomaly_score  = state.get("anomaly_score", 0.0),
        counterparties = state.get("counterparties", []),
        token_exposure = state.get("token_exposure", {}),
        tx_history     = state.get("tx_history", []),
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
    """
    Construct and compile the ChainSight LangGraph pipeline.

    Returns a compiled graph ready for ainvoke().
    """
    # Use dict as state type (compatible with both LangGraph v0.1 and v0.2)
    builder = StateGraph(dict)

    # Register nodes
    builder.add_node("init",            init_node)
    builder.add_node("data_collection", data_collection_node)
    builder.add_node("score",           score_node)
    builder.add_node("synthesis",       synthesis_agent)

    # Wire edges
    builder.add_edge(START,            "init")
    builder.add_edge("init",           "data_collection")
    builder.add_edge("data_collection","score")
    builder.add_edge("score",          "synthesis")
    builder.add_edge("synthesis",       END)

    return builder.compile()


# Compiled graph singleton — imported by main.py
graph = build_graph()


# ---------------------------------------------------------------------------
# Convenience wrapper used by the FastAPI endpoints
# ---------------------------------------------------------------------------

async def run_pipeline(
    wallet_address: str,
    report_tier:    str = "basic",
    payment_verified: bool = False,
    job_id: str = "",
) -> dict[str, Any]:
    """
    Run the full ChainSight pipeline for a wallet.

    Returns the final state dict which includes risk_score, report, etc.
    """
    initial_state = {
        "wallet_address":   wallet_address,
        "report_tier":      report_tier,
        "payment_verified": payment_verified,
        "job_id":           job_id or str(uuid.uuid4())[:8],
        # Initialise all expected keys so LangGraph doesn't complain
        "tx_history":       [],
        "counterparties":   [],
        "anomaly_score":    0.0,
        "token_exposure":   {},
        "risk_score":       0,
        "risk_level":       "LOW",
        "red_flags":        [],
        "report":           "",
        "error":            None,
    }
    logger.info("[graph] run_pipeline wallet=%s tier=%s", wallet_address, report_tier)
    result = await graph.ainvoke(initial_state)
    return result
