"""
Counterparty Agent — maps wallet interactions and flags bad actors.

Queries Allium for the top-50 counterparties by volume over 90 days,
then checks each address against our flagged-address set.
"""

from __future__ import annotations

import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from allium import allium, FLAGGED_ADDRESSES
from models import Counterparty

logger = logging.getLogger(__name__)

# Human-readable reasons for known flagged addresses
FLAG_REASONS: dict[str, str] = {
    "0x7f268357a8c2552623316e2562d90e642bb538e5": "Tornado Cash router (OFAC sanctioned)",
    "0xd90e2f925da726b50c4ed8d0fb90ad053324f31b": "OFAC sanctioned address",
    "0x8589427373d6d84e98730d7795d8f6f8731fda16": "Tornado Cash proxy (OFAC sanctioned)",
    "0x722122df12d4e14e13ac3b6895a86e84145b6967": "Tornado Cash v2 (OFAC sanctioned)",
    "0xdd4c48c0b24039969fc16d1cdf626eab821d3384": "Tornado Cash v3 (OFAC sanctioned)",
    "0xba214c1c1928a32bffe790263e38b4af9bfcd659": "Known cryptocurrency mixer",
}


async def counterparty_agent(state: dict) -> dict:
    """
    LangGraph node: build counterparty graph and flag bad actors.

    Reads  : state["wallet_address"]
    Writes : state["counterparties"]  (list[Counterparty])
    """
    # --- Input validation ---
    wallet = state.get("wallet_address")
    if not wallet or not isinstance(wallet, str) or not wallet.strip():
        logger.warning("[counterparty_agent] missing or invalid wallet_address; returning safe default")
        return {"counterparties": []}

    logger.info("[counterparty_agent] wallet=%s", wallet)

    try:
        raw_rows = await allium.get_counterparty_graph(wallet)

        counterparties: list[Counterparty] = []
        for row in raw_rows:
            addr = row.get("counterparty", "").lower()
            is_flagged = addr in FLAGGED_ADDRESSES

            cp = Counterparty(
                address          = addr,
                tx_count         = int(row.get("tx_count", 0) or 0),
                total_volume_usd = float(row.get("total_volume_usd", 0) or 0),
                last_seen        = row.get("last_seen", ""),
                is_flagged       = is_flagged,
                flag_reason      = FLAG_REASONS.get(addr) if is_flagged else None,
            )
            counterparties.append(cp)

        # Sort: flagged first, then by volume descending
        counterparties.sort(
            key=lambda x: (not x.is_flagged, -x.total_volume_usd)
        )

        flagged_count = sum(1 for cp in counterparties if cp.is_flagged)
        logger.info("[counterparty_agent] flagged=%d/%d", flagged_count, len(counterparties))
        return {"counterparties": counterparties}

    except Exception as exc:
        logger.error("[counterparty_agent] wallet=%s failed: %s", wallet, exc, exc_info=True)
        return {"counterparties": []}
