# ⛓ ChainSight — Autonomous Wallet Risk Intelligence

> **x402 all the way down.** ChainSight takes any blockchain wallet address,
> charges USDC via x402, fans out across the wallet's on-chain history via Allium,
> and returns a full AI-generated risk report — no API keys, no subscriptions,
> no humans in the loop.

Built for **OWS Hackathon Track 05: The Observatory**.

---

## The Payment Story

```
User (no USDC?) ──(card / Apple Pay)──► MoonPay ──► USDC on Base ──► User wallet
                                                                           │
User wallet ──────(pays $0.10–$1.00 USDC via x402)──► ChainSight API ◄──┘
                                                               │
                                  ┌────────────────────────────┘
                                  ▼
                      ChainSight agents ──(pay Allium per data call via x402)──► Allium
                                  │
                                  ▼
                      OWS wallet receives ALL payments
                        (from users AND Allium settlements)
```

**No USDC? No problem.** MoonPay onramps fiat to USDC in seconds before your report is generated.
Click "Buy USDC with card" in the UI, complete the MoonPay checkout, then come back and run your report.

The full payment stack:
- **MoonPay** — fiat → USDC onramp (card, Apple Pay, bank transfer)
- **x402** — HTTP 402 payment protocol; users pay per report in USDC on Base Sepolia
- **ChainSight agents** pay Allium per data API call through the same x402 channel
- **OWS wallet** (`chainsight-vault`) receives and manages all inbound USDC
- Zero traditional API keys, zero subscriptions, zero humans in the loop

---

## Architecture

```
frontend/app.py          ← Streamlit dashboard (dark theme, purple accent)
        │
        │ HTTP (REST polling)
        ▼
backend/main.py          ← FastAPI + x402 middleware
        │
        ▼
backend/graph.py         ← LangGraph StateGraph
        │
        ├── history_agent.py      ← 90-day tx history via Allium
        ├── counterparty_agent.py ← 2-hop graph, flags bad actors
        ├── behavior_agent.py     ← Isolation Forest anomaly detection
        ├── token_agent.py        ← token balances + concentration risk
        │          (all 4 run in parallel)
        └── synthesis_agent.py   ← OpenRouter LLM → final report

backend/allium.py        ← Allium REST client (x402-authenticated)
backend/scoring.py       ← composite 0-100 risk score
backend/models.py        ← Pydantic state/request/response schemas
```

---

## Pricing Tiers

| Tier        | Price    | What you get |
|-------------|----------|-------------|
| Basic Scan  | $0.10 USDC | 90-day history · behavioural score · token snapshot |
| Deep Scan   | $0.50 USDC | 2-hop counterparty graph · Isolation Forest · flagged addresses |
| Compliance  | $1.00 USDC | Normalised inflows/outflows · cost basis · downloadable JSON |

All payments settled in **USDC on Base Sepolia** via x402.

---

## Risk Score Formula

```
risk_score (0-100) =
  anomaly_score           × 30   # Isolation Forest behavioural anomaly
  counterparty_risk_pct   × 25   # % flagged counterparties
  token_concentration_pct × 20   # top token as % of portfolio
  tx_velocity_score       × 15   # tx/day vs chain baseline
  wallet_age_score        × 10   # newer wallet = higher risk
```

| Score  | Level    | Colour   |
|--------|----------|----------|
| 0–25   | LOW      | 🟢 #22c55e |
| 26–50  | MEDIUM   | 🟡 #eab308 |
| 51–75  | HIGH     | 🟠 #f97316 |
| 76–100 | CRITICAL | 🔴 #ef4444 |

---

## Setup

### Prerequisites
- Python 3.10+
- Node.js 18+ (for OWS CLI)
- Git

### 1. Clone & create virtual environment
```bash
git clone https://github.com/your-repo/chainsight
cd chainsight
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows
```

### 2. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 3. Install OWS CLI and create wallet
```bash
npm install -g @open-wallet-standard/core
ows wallet create --name chainsight-vault
# Copy the wallet address from the output
```

### 4. Install Allium skill for Claude Code
```bash
npx skills add https://github.com/allium-labs/skills --yes
# Read the installed SKILL.md carefully — allium.py is built from it
```

### 5. Install MoonPay CLI and skill (optional — required for production onramp)
```bash
npm install -g @moonpay/cli
npx skills add https://github.com/moonpay/skills --yes
# Read the installed SKILL.md before writing any MoonPay code
```

### 6. Configure environment
```bash
cp .env.example .env
# Edit .env and fill in:
#   OWS_WALLET_ADDRESS  — from step 3
#   OPENROUTER_API_KEY  — from https://openrouter.ai (free tier works)
#   MOONPAY_API_KEY     — from https://dashboard.moonpay.com (pk_test_* for sandbox)
#   MOONPAY_SECRET_KEY  — from MoonPay dashboard (sk_test_* for sandbox)
```

---

## Running

Open two terminals:

**Terminal 1 — FastAPI backend**
```bash
cd backend
source ../venv/bin/activate
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

**Terminal 2 — Streamlit frontend**
```bash
source venv/bin/activate
streamlit run frontend/app.py --server.port 8501
```

Then open [http://localhost:8501](http://localhost:8501).

API docs at [http://localhost:8000/docs](http://localhost:8000/docs).

---

## 60-Second Demo Script (for judges)

1. **Show OWS wallet** — open terminal, run `ows wallet list`, show `chainsight-vault` address and current USDC balance.

2. **Open ChainSight** — navigate to `http://localhost:8501`.

3. **Paste HIGH risk test wallet:**
   ```
   0xA7efAE728D2936e78BDA97dc267687568dD593f3
   ```
   *(Or click "HIGH — Tornado Cash user" in the sidebar)*

4. **Select Deep Scan ($0.50)** in the tier selector.

5. **Click "Analyze Wallet →"** — watch the four agents run in parallel in real time:
   - ✓ Fetching 90-day transaction history from Allium…
   - ✓ Mapping counterparty graph and flagging bad actors…
   - ✓ Running Isolation Forest anomaly detection…
   - ✓ Analysing token balances and concentration risk…
   - ✓ Generating AI risk report…

6. **Show results:**
   - Large red `HIGH` / `CRITICAL` risk score badge
   - Red flag cards (Tornado Cash interactions, anomalous behaviour)
   - Token pie chart + counterparty table
   - Full AI-generated compliance report

7. **Show x402 receipt** — open `http://localhost:8000/health`, show `ows_wallet_address`. On Base Sepolia Etherscan, show the USDC transfer settling the $0.50 payment to the vault.

---

## Pre-loaded Test Wallets

| Wallet | Expected | Notes |
|--------|----------|-------|
| `0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045` | LOW | Vitalik's public wallet — long history, no red flags |
| `0xA7efAE728D2936e78BDA97dc267687568dD593f3` | HIGH | Known Tornado Cash interactions |
| `0x3f5CE5FBFe3E9af3971dD833D26bA9b5C936f0bE` | CRITICAL | Binance hot wallet w/ mixer interactions |

---

## API Reference

```
GET  /health                      — service status + OWS wallet address
POST /report/basic                — $0.10 USDC — basic scan
POST /report/deep                 — $0.50 USDC — deep scan
POST /report/compliance           — $1.00 USDC — compliance report
GET  /status/{job_id}             — poll job progress
GET  /onramp?amount=0.50&wallet_address=0x...  — MoonPay signed checkout URL
GET  /demo/wallets                — pre-loaded test wallets
```

All `/report/*` endpoints accept `{ "wallet_address": "0x..." }` and return a `{ "job_id": "...", "poll_url": "..." }` envelope. Poll `/status/{job_id}` until `status == "done"`.

---

## Stack

| Layer | Tech |
|-------|------|
| Data  | [Allium](https://allium.so) — institutional blockchain data via REST + x402 |
| Onramp | [MoonPay](https://moonpay.com) — fiat → USDC (card, Apple Pay, bank transfer) |
| Payments | [x402](https://x402.org) — HTTP 402 payment protocol in USDC on Base Sepolia |
| Wallet | [OWS](https://github.com/open-wallet-standard) — receives all payments |
| AI pipeline | [LangGraph](https://langchain-ai.github.io/langgraph/) — parallel agent orchestration |
| LLM | [OpenRouter](https://openrouter.ai) — Llama 3.1 8B (free tier) |
| ML | [scikit-learn](https://scikit-learn.org) — Isolation Forest |
| Backend | [FastAPI](https://fastapi.tiangolo.com) + [uvicorn](https://www.uvicorn.org) |
| Frontend | [Streamlit](https://streamlit.io) + [Plotly](https://plotly.com) |

---

*ChainSight — Autonomous Wallet Risk Intelligence*
*Powered by Allium · Settled by x402 · Keys by OWS*
