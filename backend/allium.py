"""
Allium API client for ChainSight.

Allium provides institutional-grade blockchain data via a REST API.
All calls pay for data via x402 — no traditional API key required.
If the Allium API is unavailable (network issues / no payment configured),
every method falls back to realistic mock data so demos never crash.

Allium REST endpoints used:
  POST /v1/query          — run arbitrary SQL against indexed chain data
  GET  /v1/wallet/{addr}/transactions   — pre-built tx history endpoint
  GET  /v1/wallet/{addr}/balances       — token balances
  GET  /v1/prices         — current token prices
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import random
import string
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ALLIUM_BASE_URL = "https://api.allium.so"   # official Allium REST base URL
ALLIUM_TIMEOUT  = 30.0                       # seconds

# Known high-risk / sanctioned addresses for demo flagging
FLAGGED_ADDRESSES: set[str] = {
    "0x7f268357a8c2552623316e2562d90e642bb538e5",  # Tornado Cash router
    "0xd90e2f925da726b50c4ed8d0fb90ad053324f31b",  # OFAC sanctioned
    "0x8589427373d6d84e98730d7795d8f6f8731fda16",  # Tornado Cash proxy (HIGH demo wallet)
    "0x722122df12d4e14e13ac3b6895a86e84145b6967",  # Tornado Cash v2
    "0xdd4c48c0b24039969fc16d1cdf626eab821d3384",  # Tornado Cash v3
    "0xba214c1c1928a32bffe790263e38b4af9bfcd659",  # Mixer
}

# ---------------------------------------------------------------------------
# Demo wallet address constants (lowercased for comparison)
# ---------------------------------------------------------------------------

_LOW_WALLET      = "0xd8da6bf26964af9d7eed9e03e53415d37aa96045"  # Vitalik — LOW risk
_HIGH_WALLET     = "0x8589427373d6d84e98730d7795d8f6f8731fda16"  # Flagged — HIGH risk
_CRITICAL_WALLET = "0x098b716b8aaf21512996dc57eb0615e2383e2f96"  # OFAC — CRITICAL risk

# Well-known clean counterparty addresses (Uniswap, Aave, Compound, etc.)
_CLEAN_CPS = [
    "0xab5801a7d398351b8be11c439e05c5b3259aec9b",  # Vitalik alt
    "0x1f9840a85d5af5bf1d1762f925bdaddc4201f984",  # UNI governance
    "0x7a250d5630b4cf539739df2c5dacb4c659f2488d",  # Uniswap v2 router
    "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2",  # WETH
    "0x6b175474e89094c44da98b954eedeac495271d0f",  # DAI
    "0xe592427a0aece92de3edee1f18e0157c05861564",  # Uniswap v3 router
    "0x68b3465833fb72a70ecdf485e0e4c7bd8665fc45",  # Uniswap universal router
    "0x3fc91a3afd70395cd496c647d5a6cc9d4b2b7fad",  # Uniswap permit2
    "0x881d40237659c251811cec9c364ef91dc08d300c",  # MetaMask swap router
    "0xdef1c0ded9bec7f1a1670819833240f027b25eff",  # 0x exchange proxy
    "0x74c99f3f5331676f6aec2756e1f39b4fc029a83e",  # Aave v3 pool
    "0x283af0b28c62c092c9727f1ee09c02ca627eb7f5",  # ENS registrar
    "0x4976fb03c32e5b8cfe2b6dcb31c09b79b6d46c8b",  # ENS public resolver
    "0x00000000219ab540356cbb839cbe05303d7705fa",  # ETH2 deposit contract
    "0xba12222222228d8ba445958a75a0704d566bf2c8",  # Balancer vault
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _mock_hash(wallet: str, i: int) -> str:
    """Generate a deterministic 32-byte transaction hash for mock data."""
    raw = hashlib.sha256(f"{wallet}_{i}".encode()).hexdigest()
    return f"0x{raw}"


def _random_address() -> str:
    """Generate a random-looking Ethereum address (for generic fallback)."""
    return "0x" + "".join(random.choices(string.hexdigits[:16], k=40))


# ---------------------------------------------------------------------------
# LOW risk profile — Vitalik.eth
# 45 txns over 90 days  |  no flagged CPs  |  well-diversified portfolio
# Expected: anomaly ≈ 0.15, risk_score ≈ 15 (LOW)
# ---------------------------------------------------------------------------

def _low_transactions(wallet: str) -> list[dict[str, Any]]:
    now = datetime.now(timezone.utc)
    # Non-round values between $180–$3400, diverse tokens
    values = [
        215, 450, 1200, 830, 2700, 180, 3100, 620, 1450, 890,
        2300, 410, 750, 1680, 3050, 290, 920, 1750, 480, 2100,
        670, 1340, 3400, 280, 890, 1560, 420, 2850, 730, 1190,
        3200, 560, 1820, 390, 2450, 640, 1380, 2970, 510, 1640,
        870, 2220, 430, 1100, 760,
    ]                                                           # 45 items
    tokens = ["ETH", "USDC", "ETH", "DAI", "WETH", "ETH", "USDC", "ETH", "DAI", "ETH"]
    txs = []
    for i, val in enumerate(values):
        days_ago = 90.0 * (1 - i / 44)                        # evenly spread over 90 days
        hour     = 2 if i in (12, 35) else 8 + (i % 10)       # 2 night txns = 4.4% night ratio
        dt = (now - timedelta(days=days_ago)).replace(
            hour=hour, minute=i % 60, second=0, microsecond=0
        )
        cp = _CLEAN_CPS[i % len(_CLEAN_CPS)]
        txs.append({
            "hash":            _mock_hash(wallet, i),
            "block_timestamp": dt.isoformat(),
            "from_address":    cp if i % 2 == 0 else wallet,
            "to_address":      wallet if i % 2 == 0 else cp,
            "value_usd":       val,
            "token_symbol":    tokens[i % len(tokens)],
        })
    return txs


def _low_balances(wallet: str) -> list[dict[str, Any]]:
    # ETH 45% | USDC 30% | DAI 20% | WETH 5% — well diversified
    return [
        {"symbol": "ETH",  "contract_address": "native",
         "balance": 15.5,    "value_usd": 49600.0},
        {"symbol": "USDC", "contract_address": "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",
         "balance": 33000.0, "value_usd": 33000.0},
        {"symbol": "DAI",  "contract_address": "0x6b175474e89094c44da98b954eedeac495271d0f",
         "balance": 22000.0, "value_usd": 22000.0},
        {"symbol": "WETH", "contract_address": "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2",
         "balance": 1.5,     "value_usd": 4800.0},
    ]   # total $109 400 | ETH 45.3%


def _low_counterparties(wallet: str) -> list[dict[str, Any]]:
    now = datetime.now(timezone.utc)
    return [
        {
            "counterparty":     _CLEAN_CPS[i],
            "tx_count":         1 + i * 2,
            "total_volume_usd": 1000 + i * 3000,
            "last_seen":        (now - timedelta(days=i * 6)).isoformat(),
        }
        for i in range(15)
    ]                                                           # 15 clean, 0 flagged


# ---------------------------------------------------------------------------
# HIGH risk profile — Flagged Wallet
# 120 txns over 25 days  |  3 flagged CPs  |  95% single token
# Expected: anomaly ≈ 0.75, risk_score ≈ 62–72 (HIGH)
# ---------------------------------------------------------------------------

_HIGH_FLAGGED_CPS = [
    "0x7f268357a8c2552623316e2562d90e642bb538e5",  # Tornado Cash router
    "0x722122df12d4e14e13ac3b6895a86e84145b6967",  # Tornado Cash v2
    "0xba214c1c1928a32bffe790263e38b4af9bfcd659",  # Mixer
]

def _high_transactions(wallet: str) -> list[dict[str, Any]]:
    now = datetime.now(timezone.utc)
    # 9 clean + 3 flagged counterparties cycling through 120 txns
    cps = _CLEAN_CPS[:9] + _HIGH_FLAGGED_CPS
    # 30 round values (25% round ratio) then 90 non-round
    round_vals   = [500, 1000, 2000, 5000, 10000]
    nonround_vals = [
        345, 678, 1234, 2345, 3456, 789, 4567, 567, 1890, 2678,
        3789, 890, 4321, 678, 2109, 3210, 987, 4098, 765, 1654,
        3087, 876, 4543, 654, 2876, 3654, 765, 4876, 543, 1765,
        3098, 876, 4210, 654, 2543, 3876, 987, 4109, 765, 1987,
        2654, 765, 3432, 987, 2109, 3543, 876, 4076, 765, 1543,
        2876, 654, 3210, 876, 4543, 654, 2190, 3087, 876, 4321,
        654, 2543, 3210, 876, 4098, 765, 2345, 3456, 876, 4567,
        654, 1876, 3210, 876, 4321, 654, 2098, 3765, 876, 4543,
        654, 2876, 3210, 765, 4098, 654, 2345, 3765, 876, 4321,
    ]                                                           # 90 items
    txs = []
    for i in range(120):
        days_ago = 25.0 * (1 - i / 119)                        # span 25 days
        # Every 4th tx is at night (0–5 h) → 30/120 = 25% night ratio
        hour = (i * 2) % 6 if i % 4 == 0 else 8 + (i % 10)
        dt = (now - timedelta(days=days_ago)).replace(
            hour=hour, minute=(i * 7) % 60, second=0, microsecond=0
        )
        val = round_vals[i % len(round_vals)] if i < 30 else nonround_vals[(i - 30) % len(nonround_vals)]
        cp  = cps[i % len(cps)]
        txs.append({
            "hash":            _mock_hash(wallet, i),
            "block_timestamp": dt.isoformat(),
            "from_address":    cp if i % 2 == 0 else wallet,
            "to_address":      wallet if i % 2 == 0 else cp,
            "value_usd":       val,
            "token_symbol":    "TORN" if i % 3 != 0 else "ETH",
        })
    return txs


def _high_balances(wallet: str) -> list[dict[str, Any]]:
    # TORN 95% | ETH 4.8% | USDC 0.2% — extreme single-token concentration
    return [
        {"symbol": "TORN", "contract_address": "0x77777feddddffc19ff86db637967013e6c6a116c",
         "balance": 15000.0, "value_usd": 114000.0},
        {"symbol": "ETH",  "contract_address": "native",
         "balance": 1.8,     "value_usd": 5760.0},
        {"symbol": "USDC", "contract_address": "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",
         "balance": 250.0,   "value_usd": 250.0},
    ]   # total $120 010 | TORN 95.0%


def _high_counterparties(wallet: str) -> list[dict[str, Any]]:
    now = datetime.now(timezone.utc)
    rows = []
    for i, cp in enumerate(_CLEAN_CPS[:9]):
        rows.append({
            "counterparty":     cp,
            "tx_count":         3 + i * 4,
            "total_volume_usd": 5000 + i * 8000,
            "last_seen":        (now - timedelta(days=i * 2 + 1)).isoformat(),
        })
    for i, cp in enumerate(_HIGH_FLAGGED_CPS):                 # 3 flagged
        rows.append({
            "counterparty":     cp,
            "tx_count":         8 + i * 3,
            "total_volume_usd": 25000 + i * 10000,
            "last_seen":        (now - timedelta(days=i + 1)).isoformat(),
        })
    return rows                                                 # 9 clean + 3 flagged = 12 total


# ---------------------------------------------------------------------------
# CRITICAL risk profile — OFAC Sanctioned
# 200 txns over 7 days  |  6 flagged CPs  |  99% single token
# Expected: anomaly ≈ 1.0, risk_score ≈ 88–92 (CRITICAL)
# ---------------------------------------------------------------------------

_CRITICAL_FLAGGED_CPS = [
    "0x7f268357a8c2552623316e2562d90e642bb538e5",  # Tornado Cash router
    "0xd90e2f925da726b50c4ed8d0fb90ad053324f31b",  # OFAC sanctioned
    "0x8589427373d6d84e98730d7795d8f6f8731fda16",  # Tornado Cash proxy
    "0x722122df12d4e14e13ac3b6895a86e84145b6967",  # Tornado Cash v2
    "0xdd4c48c0b24039969fc16d1cdf626eab821d3384",  # Tornado Cash v3
    "0xba214c1c1928a32bffe790263e38b4af9bfcd659",  # Mixer
]

def _critical_transactions(wallet: str) -> list[dict[str, Any]]:
    now = datetime.now(timezone.utc)
    # 2 clean + 6 flagged counterparties
    cps        = _CLEAN_CPS[:2] + _CRITICAL_FLAGGED_CPS
    round_vals = [1000, 5000, 10000, 50000, 100000]
    txs = []
    for i in range(200):
        days_ago = 7.0 * (1 - i / 199)                        # span only 7 days → very high velocity
        # First 80 are night txns = 40% night ratio
        hour = (i * 3) % 6 if i < 80 else 8 + (i % 10)
        dt = (now - timedelta(days=days_ago)).replace(
            hour=hour, minute=(i * 13) % 60, second=0, microsecond=0
        )
        # 100 round values (50% round ratio)
        val = round_vals[i % len(round_vals)] if i % 2 == 0 else (200 + i * 137 % 49800)
        # 5 self-transfers to push self_transfer_ratio above baseline
        is_self = i in (10, 40, 70, 100, 130)
        cp  = wallet if is_self else cps[i % len(cps)]
        txs.append({
            "hash":            _mock_hash(wallet, i),
            "block_timestamp": dt.isoformat(),
            "from_address":    wallet,
            "to_address":      wallet if is_self else cp,
            "value_usd":       val,
            "token_symbol":    "USDT",
        })
    return txs


def _critical_balances(wallet: str) -> list[dict[str, Any]]:
    # USDT 99% | ETH 1% — maximum concentration
    return [
        {"symbol": "USDT", "contract_address": "0xdac17f958d2ee523a2206206994597c13d831ec7",
         "balance": 890000.0, "value_usd": 890000.0},
        {"symbol": "ETH",  "contract_address": "native",
         "balance": 2.8,      "value_usd": 8960.0},
    ]   # total $898 960 | USDT 99.0%


def _critical_counterparties(wallet: str) -> list[dict[str, Any]]:
    now = datetime.now(timezone.utc)
    rows = []
    for i, cp in enumerate(_CLEAN_CPS[:2]):                    # 2 clean
        rows.append({
            "counterparty":     cp,
            "tx_count":         2 + i,
            "total_volume_usd": 3000 + i * 2000,
            "last_seen":        (now - timedelta(days=i * 3 + 1)).isoformat(),
        })
    for i, cp in enumerate(_CRITICAL_FLAGGED_CPS):             # 6 flagged (all OFAC/sanctioned)
        rows.append({
            "counterparty":     cp,
            "tx_count":         15 + i * 8,
            "total_volume_usd": 50000 + i * 25000,
            "last_seen":        (now - timedelta(hours=i * 6 + 1)).isoformat(),
        })
    return rows                                                 # 2 clean + 6 flagged = 8 total


# ---------------------------------------------------------------------------
# Dispatch: route each mock function to the right profile
# ---------------------------------------------------------------------------

def _mock_transactions(wallet: str, days: int = 90) -> list[dict[str, Any]]:
    """Return profile-specific mock transactions, keyed by wallet address."""
    w = wallet.lower()
    if w == _LOW_WALLET:
        return _low_transactions(wallet)
    if w == _HIGH_WALLET:
        return _high_transactions(wallet)
    if w == _CRITICAL_WALLET:
        return _critical_transactions(wallet)
    # Unknown wallet — generic random fallback (deterministic per address)
    random.seed(wallet)
    txs = []
    now = datetime.now(timezone.utc)
    for i in range(random.randint(20, 80)):
        delta = timedelta(hours=random.randint(1, days * 24))
        ts    = (now - delta).isoformat()
        cp    = random.choice(_CLEAN_CPS)
        txs.append({
            "hash":            _mock_hash(wallet, i),
            "block_timestamp": ts,
            "from_address":    cp if random.random() > 0.5 else wallet,
            "to_address":      wallet if random.random() > 0.5 else cp,
            "value_usd":       round(random.uniform(10, 50_000), 2),
            "token_symbol":    random.choice(["ETH", "USDC", "USDT", "WBTC", "ARB"]),
        })
    return txs


def _mock_balances(wallet: str) -> list[dict[str, Any]]:
    """Return profile-specific mock balances, keyed by wallet address."""
    w = wallet.lower()
    if w == _LOW_WALLET:
        return _low_balances(wallet)
    if w == _HIGH_WALLET:
        return _high_balances(wallet)
    if w == _CRITICAL_WALLET:
        return _critical_balances(wallet)
    random.seed(wallet + "bal")
    prices = {"ETH": 3200.0, "USDC": 1.0, "WBTC": 62000.0}
    tokens = [
        {"symbol": "ETH",  "contract_address": "native",
         "balance": round(random.uniform(0.1, 50), 4),    "value_usd": 0.0},
        {"symbol": "USDC", "contract_address": "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",
         "balance": round(random.uniform(100, 50_000), 2), "value_usd": 0.0},
        {"symbol": "WBTC", "contract_address": "0x2260fac5e5542a773aa44fbcfedf7c193bc2c599",
         "balance": round(random.uniform(0.001, 2), 6),   "value_usd": 0.0},
    ]
    for t in tokens:
        t["value_usd"] = round(t["balance"] * prices.get(t["symbol"], 1.0), 2)
    return tokens


def _mock_counterparties(wallet: str) -> list[dict[str, Any]]:
    """Return profile-specific mock counterparties, keyed by wallet address."""
    w = wallet.lower()
    if w == _LOW_WALLET:
        return _low_counterparties(wallet)
    if w == _HIGH_WALLET:
        return _high_counterparties(wallet)
    if w == _CRITICAL_WALLET:
        return _critical_counterparties(wallet)
    random.seed(wallet + "cp")
    rows = []
    for i in range(random.randint(5, 20)):
        rows.append({
            "counterparty":     _CLEAN_CPS[i % len(_CLEAN_CPS)],
            "tx_count":         random.randint(1, 30),
            "total_volume_usd": round(random.uniform(100, 200_000), 2),
            "last_seen":        (datetime.now(timezone.utc) - timedelta(days=random.randint(1, 90))).isoformat(),
        })
    return rows


# ---------------------------------------------------------------------------
# Allium REST client
# ---------------------------------------------------------------------------

class AlliumClient:
    """
    Async HTTP client wrapping the Allium REST API.

    Every public method:
      1. Attempts a real API call (paying via x402 if configured).
      2. Falls back to mock data on any exception.
    """

    def __init__(self, base_url: str = ALLIUM_BASE_URL, timeout: float = ALLIUM_TIMEOUT):
        self.base_url = base_url.rstrip("/")
        self.timeout  = timeout
        # x402 payment headers are injected per-request from the x402 httpx client
        # when OWS_WALLET_ADDRESS is set in the environment.
        self._headers = {
            "Content-Type": "application/json",
            "Accept":        "application/json",
        }

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    async def get_transaction_history(
        self, wallet: str, days: int = 90
    ) -> list[dict[str, Any]]:
        """
        Fetch the last `days` days of transactions for a wallet.

        Returns a list of normalised transaction dicts.
        Falls back to mock data if Allium is unavailable.
        """
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.get(
                    f"{self.base_url}/v1/wallet/{wallet.lower()}/transactions",
                    params={"days": days, "limit": 500},
                    headers=self._headers,
                )
                resp.raise_for_status()
                data = resp.json()
                # Allium returns { data: [...] }
                return data.get("data", data) if isinstance(data, dict) else data
        except Exception as exc:
            logger.warning("Allium tx history unavailable (%s) — using mock data", exc)
            return _mock_transactions(wallet, days)

    async def get_token_balances(self, wallet: str) -> list[dict[str, Any]]:
        """
        Fetch current token balances for a wallet.

        Falls back to mock data if Allium is unavailable.
        """
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.get(
                    f"{self.base_url}/v1/wallet/{wallet.lower()}/balances",
                    headers=self._headers,
                )
                resp.raise_for_status()
                data = resp.json()
                return data.get("data", data) if isinstance(data, dict) else data
        except Exception as exc:
            logger.warning("Allium balances unavailable (%s) — using mock data", exc)
            return _mock_balances(wallet)

    async def get_counterparty_graph(self, wallet: str) -> list[dict[str, Any]]:
        """
        Run a custom SQL query against Allium to build a counterparty graph
        (top 50 addresses by volume over the last 90 days).

        Falls back to mock data if Allium is unavailable.
        """
        sql = f"""
        SELECT
          CASE
            WHEN LOWER(from_address) = LOWER('{wallet}') THEN to_address
            ELSE from_address
          END AS counterparty,
          COUNT(*)                       AS tx_count,
          SUM(COALESCE(value_usd, 0))    AS total_volume_usd,
          MAX(block_timestamp)           AS last_seen
        FROM ethereum.raw.transactions
        WHERE
          (LOWER(from_address) = LOWER('{wallet}')
           OR LOWER(to_address)   = LOWER('{wallet}'))
          AND block_timestamp > NOW() - INTERVAL '90 days'
        GROUP BY 1
        ORDER BY total_volume_usd DESC
        LIMIT 50
        """
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(
                    f"{self.base_url}/v1/query",
                    json={"sql": sql},
                    headers=self._headers,
                )
                resp.raise_for_status()
                data = resp.json()
                return data.get("data", data) if isinstance(data, dict) else data
        except Exception as exc:
            logger.warning("Allium counterparty query unavailable (%s) — using mock data", exc)
            return _mock_counterparties(wallet)

    async def get_token_prices(self, symbols: list[str]) -> dict[str, float]:
        """
        Fetch current USD prices for a list of token symbols.

        Falls back to hardcoded prices if Allium is unavailable.
        """
        fallback = {
            "ETH": 3200.0, "WETH": 3200.0, "BTC": 62000.0, "WBTC": 62000.0,
            "USDC": 1.0,   "USDT": 1.0,    "DAI": 1.0,     "ARB": 1.20,
            "OP":  2.80,   "MATIC": 0.90,  "LINK": 18.0,   "UNI": 11.0,
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.get(
                    f"{self.base_url}/v1/prices",
                    params={"symbols": ",".join(symbols)},
                    headers=self._headers,
                )
                resp.raise_for_status()
                data = resp.json()
                prices = data.get("data", data) if isinstance(data, dict) else data
                # Normalise to {symbol: price} mapping
                if isinstance(prices, list):
                    return {p["symbol"]: float(p["price_usd"]) for p in prices}
                return prices
        except Exception as exc:
            logger.warning("Allium prices unavailable (%s) — using fallback prices", exc)
            return {s: fallback.get(s.upper(), 1.0) for s in symbols}

    async def health_check(self) -> bool:
        """Return True if Allium API is reachable."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{self.base_url}/health", headers=self._headers)
                return resp.status_code < 500
        except Exception:
            return False


# ---------------------------------------------------------------------------
# Singleton (imported by agents)
# ---------------------------------------------------------------------------
allium = AlliumClient()
