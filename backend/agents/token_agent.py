"""
Token Agent — token exposure and concentration risk.

Fetches current token balances via Allium, enriches with live prices,
then computes portfolio concentration metrics.
"""

from __future__ import annotations

import logging
import sys
import os
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from allium import allium
from models import TokenPosition

logger = logging.getLogger(__name__)

# Concentration risk thresholds
HIGH_CONCENTRATION_PCT  = 70.0
EXTREME_CONCENTRATION_PCT = 90.0


_TOKEN_SAFE_DEFAULT: dict = {
    "token_exposure": {
        "positions":           [],
        "total_portfolio_usd": 0.0,
        "top_token_pct":       0.0,
        "top_token_symbol":    "N/A",
        "concentration_risk":  "LOW",
        "num_tokens":          0,
    }
}


async def token_agent(state: dict) -> dict:
    """
    LangGraph node: fetch token balances and compute concentration risk.

    Reads  : state["wallet_address"]
    Writes : state["token_exposure"]  (dict with portfolio breakdown)

    token_exposure shape:
    {
        "positions":          list[TokenPosition],
        "total_portfolio_usd": float,
        "top_token_pct":       float,    # dominant token as % of portfolio
        "top_token_symbol":    str,
        "concentration_risk":  str,      # "LOW" | "MEDIUM" | "HIGH" | "EXTREME"
        "num_tokens":          int,
    }
    """
    # --- Input validation ---
    wallet = state.get("wallet_address")
    if not wallet or not isinstance(wallet, str) or not wallet.strip():
        logger.warning("[token_agent] missing or invalid wallet_address; returning safe default")
        return _TOKEN_SAFE_DEFAULT

    logger.info("[token_agent] wallet=%s", wallet)

    try:
        raw_balances = await allium.get_token_balances(wallet)

        # Collect all token symbols to fetch prices
        symbols  = list({b.get("symbol", "ETH") for b in raw_balances})
        prices   = await allium.get_token_prices(symbols)

        # Build TokenPosition list with enriched USD values
        positions: list[TokenPosition] = []
        for row in raw_balances:
            symbol  = row.get("symbol", "UNKNOWN")
            balance = float(row.get("balance", 0) or 0)

            # Use Allium's pre-computed value_usd if available, else calculate from price
            value_usd = float(row.get("value_usd", 0) or 0)
            if value_usd == 0:
                price     = prices.get(symbol.upper(), prices.get(symbol, 1.0))
                value_usd = balance * price

            positions.append(TokenPosition(
                symbol           = symbol,
                contract_address = row.get("contract_address", ""),
                balance          = balance,
                value_usd        = round(value_usd, 2),
                pct_of_portfolio = 0.0,   # filled in below
            ))

        # Calculate total portfolio value and per-token percentages
        total_usd = sum(p.value_usd for p in positions)
        if total_usd > 0:
            for p in positions:
                p.pct_of_portfolio = round(p.value_usd / total_usd * 100, 2)

        # Sort by value descending
        positions.sort(key=lambda p: p.value_usd, reverse=True)

        # Concentration metrics
        top_token_pct    = positions[0].pct_of_portfolio if positions else 0.0
        top_token_symbol = positions[0].symbol           if positions else "N/A"

        if top_token_pct >= EXTREME_CONCENTRATION_PCT:
            concentration_risk = "EXTREME"
        elif top_token_pct >= HIGH_CONCENTRATION_PCT:
            concentration_risk = "HIGH"
        elif top_token_pct >= 50:
            concentration_risk = "MEDIUM"
        else:
            concentration_risk = "LOW"

        token_exposure = {
            "positions":           [p.model_dump() for p in positions],
            "total_portfolio_usd": round(total_usd, 2),
            "top_token_pct":       top_token_pct,
            "top_token_symbol":    top_token_symbol,
            "concentration_risk":  concentration_risk,
            "num_tokens":          len(positions),
        }

        logger.info("[token_agent] top_token_pct=%.1f", top_token_pct)
        return {"token_exposure": token_exposure}

    except Exception as exc:
        logger.error("[token_agent] wallet=%s failed: %s", wallet, exc, exc_info=True)
        return _TOKEN_SAFE_DEFAULT
