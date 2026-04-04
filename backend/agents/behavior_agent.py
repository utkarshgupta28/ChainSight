"""
Behavior Agent — Isolation Forest anomaly detection on transaction patterns.

Features extracted per wallet:
  1. avg_tx_value_usd         — mean transaction USD value
  2. std_tx_value_usd         — standard deviation of tx values
  3. tx_frequency_per_day     — transactions per day over the window
  4. unique_counterparties    — number of distinct addresses interacted with
  5. max_single_tx_usd        — largest single transaction
  6. night_tx_ratio           — fraction of txns between midnight–06:00 UTC
  7. round_number_ratio       — fraction with round USD amounts (100, 500, 1000…)
  8. self_transfer_ratio      — fraction where from == to (same wallet)

The Isolation Forest is fit on a small synthetic population of "normal" wallets
so that even a single wallet submission produces a meaningful score.
"""

from __future__ import annotations

import logging
import math
import random
import sys
import os
from datetime import datetime, timezone
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger(__name__)

# Round-number thresholds (USD amounts that are suspiciously round)
ROUND_AMOUNTS = {10, 50, 100, 250, 500, 1_000, 2_500, 5_000, 10_000}

# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def extract_features(wallet: str, tx_history: list[Any]) -> np.ndarray:
    """
    Extract an 8-dimensional feature vector from a wallet's tx history.

    Accepts both Transaction model instances and raw dicts.
    """
    if not tx_history:
        # Return a neutral mid-range feature vector
        return np.array([100, 50, 2, 10, 500, 0.2, 0.1, 0.05], dtype=float)

    def val(tx):
        return float(tx.value_usd if hasattr(tx, "value_usd") else tx.get("value_usd", 0) or 0)

    def ts(tx):
        return tx.block_timestamp if hasattr(tx, "block_timestamp") else tx.get("block_timestamp", "")

    def frm(tx):
        return (tx.from_address if hasattr(tx, "from_address") else tx.get("from_address", "")).lower()

    def to(tx):
        return (tx.to_address if hasattr(tx, "to_address") else tx.get("to_address", "")).lower()

    values     = [val(t) for t in tx_history]
    timestamps = [ts(t)  for t in tx_history]

    avg_val = float(np.mean(values))  if values else 0.0
    std_val = float(np.std(values))   if len(values) > 1 else 0.0
    max_val = float(max(values))      if values else 0.0

    # tx_frequency_per_day
    parsed_ts = []
    for t in timestamps:
        if t:
            try:
                parsed_ts.append(datetime.fromisoformat(t.replace("Z", "+00:00")))
            except ValueError:
                pass
    if len(parsed_ts) >= 2:
        window_days = max((max(parsed_ts) - min(parsed_ts)).total_seconds() / 86_400, 1.0)
        freq = len(tx_history) / window_days
    else:
        freq = 1.0

    # unique counterparties
    addresses = set()
    for t in tx_history:
        addresses.add(frm(t))
        addresses.add(to(t))
    addresses.discard(wallet.lower())
    unique_cp = len(addresses)

    # night_tx_ratio (midnight–06:00 UTC)
    night_count = 0
    for t_dt in parsed_ts:
        if 0 <= t_dt.hour < 6:
            night_count += 1
    night_ratio = night_count / len(parsed_ts) if parsed_ts else 0.0

    # round_number_ratio
    round_count = sum(1 for v in values if any(abs(v - r) < r * 0.01 for r in ROUND_AMOUNTS))
    round_ratio = round_count / len(values) if values else 0.0

    # self_transfer_ratio (from == to)
    self_count = sum(1 for t in tx_history if frm(t) == to(t))
    self_ratio = self_count / len(tx_history)

    return np.array([
        avg_val,
        std_val,
        freq,
        unique_cp,
        max_val,
        night_ratio,
        round_ratio,
        self_ratio,
    ], dtype=float)


def _generate_synthetic_population(n: int = 200, seed: int = 42) -> np.ndarray:
    """
    Build a synthetic population of 'normal' wallet feature vectors to train
    the Isolation Forest on.  Without real training data this gives the model
    a meaningful reference distribution.
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        rows.append([
            np_rng.lognormal(mean=4.5, sigma=1.5),   # avg_val    ~ log-normal USD
            np_rng.lognormal(mean=4.0, sigma=1.2),   # std_val
            np_rng.uniform(0.2, 8.0),                 # tx/day
            int(np_rng.uniform(2, 40)),               # unique counterparties
            np_rng.lognormal(mean=6.0, sigma=2.0),   # max_val
            np_rng.uniform(0.0, 0.35),                # night ratio
            np_rng.uniform(0.0, 0.20),                # round ratio
            np_rng.uniform(0.0, 0.05),                # self-transfer ratio
        ])
    return np.array(rows, dtype=float)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

async def behavior_agent(state: dict) -> dict:
    """
    LangGraph node: run Isolation Forest on the wallet's transaction patterns.

    Reads  : state["wallet_address"], state["tx_history"]
    Writes : state["anomaly_score"]  (float 0.0-1.0)
    """
    from sklearn.ensemble import IsolationForest  # lazy import to keep startup fast

    # --- Input validation ---
    wallet = state.get("wallet_address")
    if not wallet or not isinstance(wallet, str) or not wallet.strip():
        logger.warning("[behavior_agent] missing or invalid wallet_address; returning safe default")
        return {"anomaly_score": 0.0}

    tx_history = state.get("tx_history", [])
    logger.info("[behavior_agent] wallet=%s", wallet)

    try:
        # Train on the synthetic population ONLY — never include the target.
        # Including the target biases the forest to partially accommodate it,
        # deflating anomaly scores for extreme wallets.
        population = _generate_synthetic_population(n=300)
        target_vec = extract_features(wallet, tx_history).reshape(1, -1)

        # Fit Isolation Forest (contamination=0.1 means 10% expected outliers)
        iso_forest = IsolationForest(
            n_estimators  = 100,
            contamination = 0.1,
            random_state  = 42,
        )
        iso_forest.fit(population)

        # score_samples returns negative scores; more negative = more anomalous.
        # Normalise using the population's own score distribution so the target
        # is measured against the "normal" baseline, not against itself.
        pop_scores = iso_forest.score_samples(population)
        target_raw = float(iso_forest.score_samples(target_vec)[0])

        min_score = pop_scores.min()
        max_score = pop_scores.max()
        if max_score != min_score:
            # Clamp target into [min, max] before normalising so extreme outliers
            # beyond the population range still map cleanly to 0.0 or 1.0.
            clamped       = max(min_score, min(target_raw, max_score))
            anomaly_score = float((clamped - min_score) / (max_score - min_score))
            # Invert: lower raw score (more anomalous) → closer to 1.0
            anomaly_score = 1.0 - anomaly_score
        else:
            anomaly_score = 0.0

        anomaly_score = round(max(0.0, min(1.0, anomaly_score)), 4)
        logger.info("[behavior_agent] anomaly_score=%.4f", anomaly_score)
        return {"anomaly_score": anomaly_score}

    except Exception as exc:
        logger.error("[behavior_agent] wallet=%s failed: %s", wallet, exc, exc_info=True)
        return {"anomaly_score": 0.0}
