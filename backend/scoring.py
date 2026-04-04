"""
Risk scoring engine for ChainSight.

Combines signals from all four data agents into a single 0-100 risk score
and maps it to a human-readable risk level.

Score composition:
  anomaly_score           * 30   — Isolation Forest behavioural anomaly
  counterparty_risk_pct   * 25   — % of counterparties that are flagged
  token_concentration_pct * 20   — top single token as % of portfolio
  tx_velocity_score       * 15   — tx/day vs chain baseline
  wallet_age_score        * 10   — newer wallet = higher risk

Risk levels:
   0–25  → LOW      #22c55e
  26–50  → MEDIUM   #eab308
  51–75  → HIGH     #f97316
  76–100 → CRITICAL #ef4444
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)

# Ethereum mainnet baseline: ~5 txns/day across avg active wallet
CHAIN_TX_BASELINE = 5.0   # txns/day that we consider "normal"
# Cap velocity score at 20 tx/day (4× baseline); 50 was too generous
TX_VELOCITY_CAP   = CHAIN_TX_BASELINE * 4   # 20 tx/day → score 1.0

# Colour palette for UI
RISK_COLOURS = {
    "LOW":      "#22c55e",
    "MEDIUM":   "#eab308",
    "HIGH":     "#f97316",
    "CRITICAL": "#ef4444",
}


def _get_field(obj: Any, field: str, default: Any = "") -> Any:
    """Get a field from either a Pydantic model or a dict."""
    if hasattr(obj, field):
        return getattr(obj, field) or default
    return obj.get(field, default) if isinstance(obj, dict) else default


def _tx_velocity_score(tx_history: list[Any]) -> float:
    """
    Return 0.0-1.0 where 1.0 means extremely high transaction velocity.

    We compute tx/day over the window and normalise against the chain baseline.
    Capped at 1.0 (a wallet doing 10× baseline still scores 1.0).
    """
    if not tx_history:
        return 0.0
    try:
        timestamps = [_get_field(t, "block_timestamp") for t in tx_history
                      if _get_field(t, "block_timestamp")]
        if len(timestamps) < 2:
            return 0.1
        parsed = sorted(
            datetime.fromisoformat(ts.replace("Z", "+00:00")) for ts in timestamps
        )
        window_days = max((parsed[-1] - parsed[0]).total_seconds() / 86_400, 1.0)
        tx_per_day = len(tx_history) / window_days
        return min(tx_per_day / TX_VELOCITY_CAP, 1.0)
    except Exception as exc:
        logger.warning("tx_velocity_score error: %s", exc)
        return 0.0


def _wallet_age_score(tx_history: list[Any]) -> float:
    """
    Return 0.0-1.0 where 1.0 means the wallet was created in the last 7 days.

    We infer wallet age from the oldest transaction in our window.
    """
    if not tx_history:
        return 0.5   # unknown = medium risk
    try:
        timestamps = [_get_field(t, "block_timestamp") for t in tx_history
                      if _get_field(t, "block_timestamp")]
        if not timestamps:
            return 0.5
        oldest = min(
            datetime.fromisoformat(ts.replace("Z", "+00:00")) for ts in timestamps
        )
        now = datetime.now(timezone.utc)
        age_days = (now - oldest).days
        if age_days <= 7:
            return 1.0
        if age_days <= 30:
            return 0.8
        if age_days <= 90:
            # Oldest tx near the edge of our 90-day window means the wallet
            # was active well before the window — treat as established wallet.
            if age_days >= 85:
                return 0.1
            return 0.5
        return 0.1       # > 90 days old — low age risk
    except Exception as exc:
        logger.warning("wallet_age_score error: %s", exc)
        return 0.5


def _counterparty_risk_pct(counterparties: list[Any]) -> float:
    """
    Return 0.0-1.0: fraction of counterparties that are flagged.

    Accepts both Counterparty model instances and raw dicts.
    """
    if not counterparties:
        return 0.0
    try:
        flagged = sum(
            1 for cp in counterparties
            if (cp.is_flagged if hasattr(cp, "is_flagged") else cp.get("is_flagged", False))
        )
        return min(flagged / len(counterparties), 1.0)
    except Exception as exc:
        logger.warning("counterparty_risk_pct error: %s", exc)
        return 0.0


def _token_concentration_pct(token_exposure: dict[str, Any]) -> float:
    """
    Return 0.0-1.0: concentration of the top single token in the portfolio.

    High concentration (>80 %) → score ≈ 1.0 (all eggs in one basket).
    """
    try:
        top_pct = token_exposure.get("top_token_pct", 0.0)
        # Normalise: 100% concentration → score 1.0, 20% → score 0.0
        return max(0.0, min((top_pct - 20.0) / 80.0, 1.0))
    except Exception as exc:
        logger.warning("token_concentration_pct error: %s", exc)
        return 0.0


def calculate_risk_score(
    anomaly_score: float,
    counterparties: list[Any],
    token_exposure: dict[str, Any],
    tx_history: list[Any],
    report_tier: str = "basic",
) -> tuple[int, str, list[str]]:
    """
    Compute the final 0-100 risk score plus risk level and list of red flags.

    Parameters
    ----------
    anomaly_score   : float   — 0.0-1.0 from Isolation Forest
    counterparties  : list    — Counterparty objects or dicts
    token_exposure  : dict    — output of token_agent
    tx_history      : list    — Transaction objects or dicts
    report_tier     : str     — "basic" | "deep" | "compliance"

    Returns
    -------
    (risk_score: int, risk_level: str, red_flags: list[str])

    Tier normalisation
    ------------------
    Basic tier only runs history + behavior agents, so cp_risk and tok_conc
    are always 0.  If we scored against a fixed 100-point scale the maximum
    reachable score would be 55 (30+15+10) — a CRITICAL wallet would never
    break MEDIUM.  Instead we normalise by the total weight of the *active*
    signals for the tier so the full 0-100 range is always usable.
    """
    # --- Component sub-scores (all 0.0-1.0) ---
    cp_risk     = _counterparty_risk_pct(counterparties)
    tok_conc    = _token_concentration_pct(token_exposure)
    tx_velocity = _tx_velocity_score(tx_history)
    age_risk    = _wallet_age_score(tx_history)

    # Full weighted sum (all tiers use the same 100-point scale)
    raw = (
        anomaly_score * 30.0
        + cp_risk     * 25.0
        + tok_conc    * 20.0
        + tx_velocity * 15.0
        + age_risk    * 10.0
    )

    if report_tier == "basic":
        # Basic tier omits counterparty (25 pts) and token (20 pts) agents,
        # so the behavioral ceiling is 55.  We scale that ceiling to 85 so a
        # genuinely CRITICAL wallet still registers as CRITICAL (>76), but
        # basic can never outscore deep/compliance on the same wallet.
        # Formula: score = raw / 55 * 85, capped at 85.
        active_max = 55.0
        score = int(min(max(round(raw / active_max * 85), 0), 85))
    else:
        score = int(min(max(round(raw), 0), 100))

    # --- Risk level ---
    if score <= 25:
        level = "LOW"
    elif score <= 50:
        level = "MEDIUM"
    elif score <= 75:
        level = "HIGH"
    else:
        level = "CRITICAL"

    # --- Red flags (human-readable explanations) ---
    red_flags: list[str] = []

    if anomaly_score > 0.7:
        red_flags.append(
            f"Highly anomalous transaction behaviour detected "
            f"(Isolation Forest score: {anomaly_score:.2f})"
        )
    elif anomaly_score > 0.4:
        red_flags.append(f"Moderate behavioural anomaly (score: {anomaly_score:.2f})")

    top_token_pct = token_exposure.get("top_token_pct", 0.0)
    if top_token_pct > 90:
        red_flags.append(
            f"Extreme token concentration: {top_token_pct:.0f}% of portfolio "
            f"in a single asset — high liquidation risk"
        )
    elif top_token_pct > 70:
        red_flags.append(
            f"High token concentration: {top_token_pct:.0f}% of portfolio in one asset"
        )

    if tx_velocity > 0.6:
        red_flags.append(
            "Unusually high transaction velocity — possible wash trading or bot activity"
        )

    if age_risk >= 0.8:
        red_flags.append("Very new wallet (< 30 days old) — limited on-chain history")

    # Surface individual flagged counterparties (capped at 5 to avoid report overflow)
    flagged_cps = [
        cp for cp in counterparties
        if (cp.is_flagged if hasattr(cp, "is_flagged") else cp.get("is_flagged", False))
    ]
    for cp in flagged_cps[:5]:
        reason  = cp.flag_reason if hasattr(cp, "flag_reason") else cp.get("flag_reason")
        address = cp.address if hasattr(cp, "address") else cp.get("counterparty", "unknown")
        label   = reason or "flagged address"
        red_flags.append(f"Counterparty {address[:10]}… — {label}")
    if len(flagged_cps) > 5:
        red_flags.append(
            f"…and {len(flagged_cps) - 5} more flagged counterpart"
            f"{'y' if len(flagged_cps) - 5 == 1 else 'ies'}"
        )

    logger.info(
        "Risk score=%d level=%s (anomaly=%.2f cp=%.2f conc=%.2f vel=%.2f age=%.2f)",
        score, level, anomaly_score, cp_risk, tok_conc, tx_velocity, age_risk,
    )
    return score, level, red_flags


def get_risk_colour(risk_level: str) -> str:
    """Return the hex colour for a risk level label."""
    return RISK_COLOURS.get(risk_level, "#6b7280")
