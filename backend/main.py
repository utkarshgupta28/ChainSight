"""
ChainSight FastAPI backend.

Routes:
  GET  /health                  — service health check
  POST /report/basic            — $0.10 USDC  — 90-day history + risk score
  POST /report/deep             — $0.50 USDC  — 2-hop graph + full behavioural analysis
  POST /report/compliance       — $1.00 USDC  — inflows/outflows + JSON download
  GET  /status/{job_id}         — poll job progress (used by Streamlit SSE)
  GET  /onramp                  — MoonPay signed checkout URL (fiat → USDC)

All /report/* endpoints are protected by x402 payment middleware.
Payments are settled in USDC on Base Sepolia and received by the OWS wallet.
MoonPay provides a fiat-to-USDC onramp so users without USDC can buy before paying.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import logging
import os
import sys
import urllib.parse
import uuid
from typing import Any

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Load .env before anything else
load_dotenv()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models import (
    ReportRequest,
    ReportResponse,
    JobStatus,
    HealthResponse,
    Counterparty,
)
from graph   import run_pipeline
from allium  import allium
from scoring import get_risk_colour

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s %(name)s — %(message)s",
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

OWS_WALLET    = os.getenv("OWS_WALLET_ADDRESS",     "0x0000000000000000000000000000000000000001")
FACILITATOR   = os.getenv("X402_FACILITATOR_URL",   "https://www.x402.org/facilitator")
BACKEND_URL   = os.getenv("BACKEND_URL",             "http://localhost:8000")
# DEMO_MODE=true bypasses x402 payment checks for local development / judging.
# Set DEMO_MODE=false to enforce real USDC payments.
DEMO_MODE     = os.getenv("DEMO_MODE", "true").lower() in ("1", "true", "yes")

# USDC contract on Base Sepolia
USDC_BASE_SEPOLIA = "0x036CbD53842c5426634e7929541eC2318f3dCF7e"

# ---------------------------------------------------------------------------
# MoonPay config
# ---------------------------------------------------------------------------
# MoonPay provides a fiat-to-USDC onramp — users without USDC can buy with a
# card before submitting a report.  Uses the Buy Widget URL API:
#   https://dev.moonpay.com/docs/on-ramp-integrate-using-simple-url
#
# pk_test_* / sk_test_* → sandbox (https://buy-sandbox.moonpay.com)
# pk_live_* / sk_live_* → production (https://buy.moonpay.com)
MOONPAY_API_KEY    = os.getenv("MOONPAY_API_KEY",    "pk_test_placeholder")
MOONPAY_SECRET_KEY = os.getenv("MOONPAY_SECRET_KEY", "")
# Use the sandbox widget URL when api key starts with pk_test_
_mp_base = (
    "https://buy-sandbox.moonpay.com"
    if MOONPAY_API_KEY.startswith("pk_test_")
    else "https://buy.moonpay.com"
)
# USDC on Base — MoonPay currency code
MOONPAY_CURRENCY_CODE = "usdc_base"

# Pricing tiers
TIER_PRICES = {
    "basic":      "0.10",   # USDC
    "deep":       "0.50",
    "compliance": "1.00",
}

TIER_DESCRIPTIONS = {
    "basic":      "90-day transaction history + behavioural risk score",
    "deep":       "Full 2-hop counterparty graph + anomaly analysis",
    "compliance": "Normalized inflows/outflows + cost basis + JSON export",
}

# ---------------------------------------------------------------------------
# In-memory job store (use Redis in production)
# ---------------------------------------------------------------------------

job_store: dict[str, JobStatus] = {}


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title       = "ChainSight API",
    description = "Autonomous wallet risk intelligence — powered by Allium, settled by x402",
    version     = "1.0.0",
    docs_url    = "/docs",
    redoc_url   = "/redoc",
)

# Allow Streamlit frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)

# ---------------------------------------------------------------------------
# x402 payment middleware setup
# ---------------------------------------------------------------------------
# We attach the middleware after the app is created so we can reference TIER_PRICES.

if DEMO_MODE:
    # Demo mode: skip x402 payment enforcement so the pipeline runs without real USDC.
    # All report endpoints are accessible, payment_verified=False in every response.
    X402_ACTIVE = False
    logger.info("DEMO_MODE=true — x402 payment enforcement disabled (set DEMO_MODE=false for production)")
else:
    pass  # x402 setup below

try:
    if DEMO_MODE:
        raise RuntimeError("Demo mode — skipping x402 middleware")
    from x402.http.middleware.fastapi import payment_middleware
    from x402.http.facilitator_client import HTTPFacilitatorClient
    from x402.http.types import RouteConfig, PaymentOption
    from x402.mechanisms.evm.exact.register import register_exact_evm_server
    from x402.server import x402ResourceServer

    # 1. Build resource server and register EVM exact scheme handler
    #    (wildcard "eip155:*" covers Base Sepolia and all other EVM chains)
    facilitator   = HTTPFacilitatorClient({"url": FACILITATOR})
    x402_server   = x402ResourceServer(facilitator)
    register_exact_evm_server(x402_server)   # registers "eip155:*" exact scheme

    # 2. Define protected routes with PaymentOption (Money price + CAIP-2 network)
    #    Base Sepolia CAIP-2: "eip155:84532"
    x402_routes = {
        "/report/basic": RouteConfig(
            accepts=PaymentOption(
                scheme  = "exact",
                network = "eip155:84532",
                price   = "$0.10",
                pay_to  = OWS_WALLET,
            ),
            description = TIER_DESCRIPTIONS["basic"],
        ),
        "/report/deep": RouteConfig(
            accepts=PaymentOption(
                scheme  = "exact",
                network = "eip155:84532",
                price   = "$0.50",
                pay_to  = OWS_WALLET,
            ),
            description = TIER_DESCRIPTIONS["deep"],
        ),
        "/report/compliance": RouteConfig(
            accepts=PaymentOption(
                scheme  = "exact",
                network = "eip155:84532",
                price   = "$1.00",
                pay_to  = OWS_WALLET,
            ),
            description = TIER_DESCRIPTIONS["compliance"],
        ),
    }

    # 3. Attach middleware — uses payment_middleware (not _from_config) so we pass
    #    our pre-configured server directly
    _x402_mw = payment_middleware(
        routes                    = x402_routes,
        server                    = x402_server,
        sync_facilitator_on_start = True,
    )
    app.middleware("http")(_x402_mw)
    X402_ACTIVE = True
    logger.info("x402 payment middleware active — wallet=%s", OWS_WALLET)

except Exception as exc:
    # x402 not fully configured (missing wallet, facilitator unreachable, etc.)
    # Routes will still work — payment verification is noted in the response.
    X402_ACTIVE = False
    logger.warning("x402 middleware not active (%s) — routes unprotected for demo", exc)


# ---------------------------------------------------------------------------
# Background job runner
# ---------------------------------------------------------------------------

async def _run_report_job(job_id: str, wallet: str, tier: str, payment_verified: bool) -> None:
    """Run the full LangGraph pipeline in the background and update job_store."""
    job_store[job_id] = JobStatus(
        job_id        = job_id,
        status        = "running",
        progress      = 5,
        current_agent = "init",
    )

    try:
        # Progress updates while pipeline runs
        async def _tick(agent: str, pct: int) -> None:
            if job_id in job_store:
                job_store[job_id].current_agent = agent
                job_store[job_id].progress      = pct

        await _tick("history + counterparty + behavior + token agents", 15)

        result = await run_pipeline(
            wallet_address   = wallet,
            report_tier      = tier,
            payment_verified = payment_verified,
            job_id           = job_id,
        )

        await _tick("synthesis_agent", 90)

        # Serialise counterparties (may be Pydantic objects)
        raw_cps = result.get("counterparties", [])
        cps = []
        for cp in raw_cps:
            if hasattr(cp, "model_dump"):
                cps.append(Counterparty(**cp.model_dump()))
            elif isinstance(cp, dict):
                cps.append(Counterparty(**cp))
            else:
                cps.append(cp)

        response = ReportResponse(
            job_id           = job_id,
            wallet_address   = wallet,
            report_tier      = tier,
            risk_score       = result.get("risk_score", 0),
            risk_level       = result.get("risk_level", "UNKNOWN"),
            red_flags        = result.get("red_flags", []),
            counterparties   = cps[:10],   # top 10 for response payload
            token_exposure   = result.get("token_exposure", {}),
            anomaly_score    = result.get("anomaly_score", 0.0),
            report           = result.get("report", ""),
            tx_count         = len(result.get("tx_history", [])),
            payment_verified = payment_verified,
            flow_summary     = result.get("flow_summary", {}),
            cost_basis       = result.get("cost_basis", []),
        )

        job_store[job_id] = JobStatus(
            job_id        = job_id,
            status        = "done",
            progress      = 100,
            current_agent = "complete",
            result        = response,
        )
        logger.info("[job:%s] complete — score=%d %s", job_id, response.risk_score, response.risk_level)

    except Exception as exc:
        logger.exception("[job:%s] pipeline error", job_id)
        job_store[job_id] = JobStatus(
            job_id        = job_id,
            status        = "error",
            progress      = 0,
            current_agent = "error",
            error         = str(exc),
        )


# ---------------------------------------------------------------------------
# MoonPay onramp helper
# ---------------------------------------------------------------------------

def mp_onramp_url(amount: float, wallet_address: str = "") -> str:
    """
    Build a signed MoonPay Buy Widget URL for purchasing USDC on Base.

    The URL is signed with HMAC-SHA256 so MoonPay trusts the pre-filled
    wallet address.  If no secret key is configured, an unsigned URL is
    returned (still valid for sandbox testing without walletAddress pre-fill).

    Signing spec: https://dev.moonpay.com/docs/on-ramp-enhance-security-using-signed-urls
      1. Build query string (URL-encoded parameter values, NOT keys)
      2. HMAC-SHA256(key=secret_key, message=query_string)
      3. Base64-encode the digest
      4. Append as &signature=<base64url>

    Parameters
    ----------
    amount         : float  — fiat USD amount to pre-fill (e.g. 0.10, 0.50, 1.00)
    wallet_address : str    — destination EVM wallet address

    Returns
    -------
    str — complete signed (or unsigned) MoonPay checkout URL
    """
    params: dict[str, str] = {
        "apiKey":             MOONPAY_API_KEY,
        "currencyCode":       MOONPAY_CURRENCY_CODE,
        "baseCurrencyCode":   "usd",
        "baseCurrencyAmount": str(amount),
        "colorCode":          "%23a855f7",   # ChainSight purple (#a855f7 URL-encoded)
    }
    if wallet_address:
        params["walletAddress"] = wallet_address

    query_string = urllib.parse.urlencode(params)
    base_url     = f"{_mp_base}?{query_string}"

    # Sign the URL if a secret key is configured
    if MOONPAY_SECRET_KEY and MOONPAY_SECRET_KEY not in ("", "sk_test_placeholder"):
        raw_sig = hmac.new(
            key       = MOONPAY_SECRET_KEY.encode("utf-8"),
            msg       = f"?{query_string}".encode("utf-8"),
            digestmod = hashlib.sha256,
        ).digest()
        signature = base64.b64encode(raw_sig).decode("utf-8")
        return f"{base_url}&signature={urllib.parse.quote(signature)}"

    return base_url


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["meta"])
async def health() -> HealthResponse:
    """Service health check — returns wallet address and dependency status."""
    allium_ok = await allium.health_check()
    return HealthResponse(
        status              = "ok",
        ows_wallet_address  = OWS_WALLET,
        x402_facilitator    = FACILITATOR,
        allium_status       = "connected" if allium_ok else "mock (unavailable)",
    )


@app.post("/report/basic", tags=["reports"])
async def report_basic(
    req: ReportRequest,
    background_tasks: BackgroundTasks,
) -> dict:
    """
    Basic scan — 90-day transaction history + behavioural risk score.
    Price: $0.10 USDC (x402, Base Sepolia).
    """
    return await _enqueue_report(req, "basic", background_tasks)


@app.post("/report/deep", tags=["reports"])
async def report_deep(
    req: ReportRequest,
    background_tasks: BackgroundTasks,
) -> dict:
    """
    Deep scan — 2-hop counterparty graph + full behavioural analysis.
    Price: $0.50 USDC (x402, Base Sepolia).
    """
    return await _enqueue_report(req, "deep", background_tasks)


@app.post("/report/compliance", tags=["reports"])
async def report_compliance(
    req: ReportRequest,
    background_tasks: BackgroundTasks,
) -> dict:
    """
    Compliance scan — normalised inflows/outflows + cost basis + JSON export.
    Price: $1.00 USDC (x402, Base Sepolia).
    """
    return await _enqueue_report(req, "compliance", background_tasks)


async def _enqueue_report(
    req: ReportRequest,
    tier: str,
    background_tasks: BackgroundTasks,
) -> dict:
    """Common handler: create a job and start background pipeline."""
    # Validate address looks like 0x...
    if not req.wallet_address.startswith("0x") or len(req.wallet_address) != 42:
        raise HTTPException(status_code=422, detail="Invalid Ethereum address")

    job_id = str(uuid.uuid4())[:8]

    # Payment is verified by x402 middleware before this handler runs.
    # If middleware is inactive (demo mode), we note that in the response.
    payment_verified = X402_ACTIVE

    job_store[job_id] = JobStatus(
        job_id        = job_id,
        status        = "queued",
        progress      = 0,
        current_agent = "queued",
    )

    background_tasks.add_task(
        _run_report_job, job_id, req.wallet_address, tier, payment_verified
    )

    return {
        "job_id":   job_id,
        "tier":     tier,
        "price":    f"${TIER_PRICES[tier]} USDC",
        "status":   "queued",
        "poll_url": f"/status/{job_id}",
    }


@app.get("/status/{job_id}", response_model=JobStatus, tags=["jobs"])
async def get_status(job_id: str) -> JobStatus:
    """Poll the status of a running report job."""
    if job_id not in job_store:
        raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found")
    return job_store[job_id]


@app.get("/onramp", tags=["onramp"])
async def onramp(
    amount: float = 0.10,
    wallet_address: str = "",
) -> dict:
    """
    Generate a MoonPay signed checkout URL so users can buy USDC with a card
    before paying for a ChainSight report.

    Query params:
      amount          — USD amount to buy (matches report tier price)
      wallet_address  — destination wallet (pre-fills MoonPay checkout)

    Returns:
      { url: str, currency: str, amount: float, sandbox: bool }
    """
    url = mp_onramp_url(amount=amount, wallet_address=wallet_address or OWS_WALLET)
    return {
        "url":      url,
        "currency": MOONPAY_CURRENCY_CODE,
        "amount":   amount,
        "sandbox":  MOONPAY_API_KEY.startswith("pk_test_"),
    }


@app.get("/demo/wallets", tags=["demo"])
async def demo_wallets() -> list[dict]:
    """Return pre-loaded test wallets for the demo."""
    return [
        {
            "label":    "LOW risk — Vitalik.eth",
            "address":  "0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045",
            "expected": "LOW",
            "note":     "Long history, diversified portfolio, no flagged counterparties",
        },
        {
            "label":    "HIGH risk — Flagged Wallet",
            "address":  "0x8589427373D6D84E98730D7795D8f6f8731FDA16",
            "expected": "HIGH",
            "note":     "Tornado Cash interactions, 95% TORN concentration",
        },
        {
            "label":    "CRITICAL risk — OFAC Sanctioned",
            "address":  "0x098B716B8Aaf21512996dC57EB0615e2383E2f96",
            "expected": "CRITICAL",
            "note":     "6 sanctioned counterparties, extreme velocity, 99% USDT",
        },
    ]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host    = "0.0.0.0",
        port    = 8000,
        reload  = True,
        log_level = "info",
    )
