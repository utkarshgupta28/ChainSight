"""
History Agent — pulls 90-day transaction history from Allium.

Converts raw Allium rows into normalised Transaction models and writes
them into the pipeline state.
"""

from __future__ import annotations

import logging
import sys
import os

# Allow relative import when run directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from allium   import allium
from models   import Transaction

logger = logging.getLogger(__name__)


async def history_agent(state: dict) -> dict:
    """
    LangGraph node: fetch transaction history for the target wallet.

    Reads  : state["wallet_address"]
    Writes : state["tx_history"]  (list[Transaction])
    """
    # --- Input validation ---
    wallet = state.get("wallet_address")
    if not wallet or not isinstance(wallet, str) or not wallet.strip():
        logger.warning("[history_agent] missing or invalid wallet_address; returning safe default")
        return {"tx_history": []}

    logger.info("[history_agent] wallet=%s", wallet)

    try:
        raw_txs = await allium.get_transaction_history(wallet, days=90)

        transactions: list[Transaction] = []
        for row in raw_txs:
            tx = Transaction(
                hash            = row.get("hash", ""),
                block_timestamp = row.get("block_timestamp", ""),
                from_address    = row.get("from_address", "").lower(),
                to_address      = row.get("to_address",   "").lower(),
                value_usd       = float(row.get("value_usd", 0) or 0),
                token_symbol    = row.get("token_symbol", "ETH"),
                is_incoming     = row.get("to_address", "").lower() == wallet.lower(),
            )
            transactions.append(tx)

        logger.info("[history_agent] tx_count=%d", len(transactions))
        return {"tx_history": transactions}

    except Exception as exc:
        logger.error("[history_agent] wallet=%s failed: %s", wallet, exc, exc_info=True)
        return {"tx_history": []}
