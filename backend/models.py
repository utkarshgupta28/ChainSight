"""
Pydantic models for ChainSight report structures.
All data flowing through the LangGraph pipeline uses these schemas.
"""

from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Shared primitives
# ---------------------------------------------------------------------------

class Transaction(BaseModel):
    """Normalised on-chain transaction record."""
    hash: str = ""
    block_timestamp: str = ""
    from_address: str = ""
    to_address: str = ""
    value_usd: float = 0.0
    token_symbol: str = "ETH"
    is_incoming: bool = False


class Counterparty(BaseModel):
    """A wallet that has interacted with the target wallet."""
    address: str
    tx_count: int = 0
    total_volume_usd: float = 0.0
    last_seen: str = ""
    is_flagged: bool = False          # known bad actor / sanctioned
    flag_reason: Optional[str] = None


class TokenPosition(BaseModel):
    """Single token holding."""
    symbol: str
    contract_address: str = ""
    balance: float = 0.0
    value_usd: float = 0.0
    pct_of_portfolio: float = 0.0    # 0-100


# ---------------------------------------------------------------------------
# LangGraph state — the single dict flowing through the pipeline
# ---------------------------------------------------------------------------

class ChainSightState(BaseModel):
    """Full pipeline state. Every agent reads/writes a subset of these fields."""

    # ---- inputs ----
    wallet_address: str
    report_tier: str = "basic"       # "basic" | "deep" | "compliance"

    # ---- agent outputs ----
    tx_history: list[Transaction] = Field(default_factory=list)
    counterparties: list[Counterparty] = Field(default_factory=list)
    anomaly_score: float = 0.0       # 0.0-1.0 (Isolation Forest)
    token_exposure: dict[str, Any] = Field(default_factory=dict)
    # token_exposure shape:
    #   { positions: [TokenPosition], total_portfolio_usd: float,
    #     top_token_pct: float, concentration_risk: str }

    # ---- scoring ----
    risk_score: int = 0              # 0-100
    risk_level: str = "LOW"          # LOW | MEDIUM | HIGH | CRITICAL
    red_flags: list[str] = Field(default_factory=list)

    # ---- final report ----
    report: str = ""

    # ---- payment ----
    payment_verified: bool = False

    # ---- metadata ----
    job_id: str = ""
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# API request / response models
# ---------------------------------------------------------------------------

class ReportRequest(BaseModel):
    """Incoming POST body for all /report/* endpoints."""
    wallet_address: str = Field(
        ...,
        min_length=42,
        max_length=42,
        description="EVM wallet address (0x...)",
        examples=["0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045"],
    )


class ReportResponse(BaseModel):
    """Final response returned after report generation."""
    job_id: str
    wallet_address: str
    report_tier: str
    risk_score: int
    risk_level: str
    red_flags: list[str]
    counterparties: list[Counterparty]
    token_exposure: dict[str, Any]
    anomaly_score: float
    report: str
    tx_count: int
    payment_verified: bool
    # Compliance-tier extras (empty/null for basic and deep)
    flow_summary: dict[str, Any] = Field(default_factory=dict)
    cost_basis: list[dict[str, Any]] = Field(default_factory=list)


class JobStatus(BaseModel):
    """Polling response for /status/{job_id}."""
    job_id: str
    status: str          # "queued" | "running" | "done" | "error"
    progress: int        # 0-100
    current_agent: str   # which node is running
    result: Optional[ReportResponse] = None
    error: Optional[str] = None


class HealthResponse(BaseModel):
    """GET /health response."""
    status: str
    ows_wallet_address: str
    x402_facilitator: str
    allium_status: str
    version: str = "1.0.0"
