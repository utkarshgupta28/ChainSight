"""
Synthesis Agent — LLM combines all signals into a human-readable risk report.

Report content is gated by report_tier:

  basic      ($0.10) — risk score + red flags only; no counterparty table,
                        no token pie, no anomaly score
  deep       ($0.50) — basic + counterparty table + token exposure +
                        Isolation Forest anomaly score
  compliance ($1.00) — deep + inflows/outflows breakdown + cost basis
                        estimation + note about downloadable JSON report

Falls back to a rule-based template report if the LLM call fails.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from typing import Any

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scoring import calculate_risk_score, get_risk_colour

logger = logging.getLogger(__name__)

OPENROUTER_BASE = "https://openrouter.ai/api/v1"
DEFAULT_MODEL   = "meta-llama/llama-3.1-8b-instruct:free"


# ---------------------------------------------------------------------------
# System prompt — the constraint document that prevents hallucination
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are ChainSight, a blockchain compliance report generator.

YOUR ONLY JOB: Convert the structured wallet data provided into a formatted report.
You are a translator, not an analyst. Do not reason independently about the wallet.

HARD RULES — NEVER VIOLATE:
1. ONLY reference facts present in the structured data. Never invent transactions,
   dates, amounts, addresses, or interactions not explicitly listed in the input.
2. The risk_score and risk_level are FINAL and AUTHORITATIVE. They come from a
   deterministic scoring engine. Do not soften, reinterpret, or contradict them.
   If the data says CRITICAL, the report says CRITICAL. If it says LOW, say LOW.
3. If a data field is empty or missing, write "Insufficient data" for that section.
   Never fill gaps with assumptions, generalisations, or plausible-sounding details.
4. Do not cite laws, regulations, or guidance documents (FATF, FinCEN, AML, BSA,
   OFAC guidance, etc.) unless they are explicitly present in the input data.
5. Flagged counterparties listed in the data are confirmed flags from a known
   sanctions/watchlist database. State them as confirmed facts, not possibilities.
6. Do not use hedging language ("may indicate", "could suggest", "appears to",
   "potentially", "possibly") about facts that are present in the data. Hedging
   is only appropriate when drawing inferences explicitly beyond the provided data,
   and only if you label them as inferences.
7. Follow the REQUIRED SECTIONS exactly as listed in the user message.
   Do not add, rename, or reorder sections.
8. Do not mention blockchain concepts, DeFi protocols, or risk patterns that are
   not reflected in the structured data provided.

TONE: Professional, direct, compliance-report style. No marketing language.
      No em-dashes for stylistic effect. No filler phrases like "It is worth noting"."""


# ---------------------------------------------------------------------------
# Template fallback report — gated by tier
# ---------------------------------------------------------------------------

def _build_template_report(
    wallet: str,
    risk_score: int,
    risk_level: str,
    red_flags: list[str],
    tx_count: int,
    counterparties_count: int,
    flagged_count: int,
    total_portfolio_usd: float,
    top_token_symbol: str,
    top_token_pct: float,
    anomaly_score: float,
    report_tier: str,
    flow_summary: dict | None = None,
    cost_basis: list | None = None,
) -> str:
    flags_text = (
        "\n".join(f"  • {f}" for f in red_flags)
        if red_flags else "  • No significant red flags identified"
    )

    # ── Header (all tiers) ─────────────────────────────────────────────────
    sections: list[str] = [f"""# ChainSight Risk Assessment Report

**Wallet:** `{wallet}`
**Risk Score:** {risk_score}/100 — **{risk_level}**
**Report Tier:** {report_tier.upper()}

---

## Executive Summary

This wallet received a **{risk_level}** risk rating of **{risk_score}/100**.
{'The following concerns were identified:' if red_flags else 'No significant risk factors were identified.'}

{flags_text}"""]

    # ── Transaction Behaviour (all tiers) ──────────────────────────────────
    tx_section = f"""---

## Transaction Behaviour

- **Transactions analysed (90 days):** {tx_count}"""

    if report_tier in ("deep", "compliance"):
        tx_section += f"""
- **Unique counterparties:** {counterparties_count}
- **Flagged counterparties:** {flagged_count}
- **Behavioural anomaly score (Isolation Forest):** {anomaly_score:.2f} / 1.00

The Isolation Forest model {'detected unusual patterns' if anomaly_score > 0.4 else 'found no significant anomalies'} relative to the baseline population."""
    else:
        tx_section += "\n\n*Counterparty detail and anomaly scoring available in Deep and Compliance tiers.*"

    sections.append(tx_section)

    # ── Counterparty Risk (deep + compliance only) ─────────────────────────
    if report_tier in ("deep", "compliance"):
        cp_body = (
            f"⚠️  This wallet has interacted with **{flagged_count}** flagged address(es), "
            "including known OFAC-sanctioned contracts. This is a significant compliance risk."
            if flagged_count > 0
            else "✓  No interactions with known sanctioned or flagged addresses detected."
        )
        sections.append(f"""---

## Counterparty Risk

- **Unique counterparties:** {counterparties_count}
- **Flagged counterparties:** {flagged_count}

{cp_body}""")

    # ── Token Exposure (deep + compliance only) ────────────────────────────
    if report_tier in ("deep", "compliance"):
        conc_label = "HIGH — consider diversification" if top_token_pct > 70 else "ACCEPTABLE"
        sections.append(f"""---

## Token Exposure

- **Portfolio value (est.):** ${total_portfolio_usd:,.2f}
- **Dominant token:** {top_token_symbol} ({top_token_pct:.1f}% of portfolio)
- **Concentration risk:** {conc_label}

*Full token pie chart available in the dashboard.*""")

    # ── Inflows vs Outflows (compliance only) ─────────────────────────────
    if report_tier == "compliance" and flow_summary:
        by_tok = flow_summary.get("by_token", [])
        rows = "\n".join(
            f"  | {r['token']:<8} | ${r['inflow_usd']:>12,.2f} | ${r['outflow_usd']:>12,.2f} | ${r['net_usd']:>+12,.2f} |"
            for r in by_tok[:8]
        )
        sections.append(f"""---

## Inflows vs Outflows (90-day)

| Token    |    Inflow (USD) |   Outflow (USD) |      Net (USD) |
|----------|-----------------|-----------------|----------------|
{rows}

- **Total inflow:** ${flow_summary.get('total_inflow', 0):,.2f}
- **Total outflow:** ${flow_summary.get('total_outflow', 0):,.2f}
- **Net flow:** ${flow_summary.get('net_flow', 0):+,.2f}""")

    # ── Cost Basis (compliance only) ───────────────────────────────────────
    if report_tier == "compliance" and cost_basis:
        rows = "\n".join(
            f"  | {r['token']:<8} | ${r['total_inflow_usd']:>12,.2f} | ${r['current_value_usd']:>12,.2f} | ${r['unrealized_pnl_usd']:>+12,.2f} | {r['pnl_pct']:>+7.1f}% |"
            for r in cost_basis[:8]
        )
        sections.append(f"""---

## Cost Basis Estimation

| Token    |    Cost Basis   |  Current Value  |  Unrealised P&L |   P&L % |
|----------|-----------------|-----------------|-----------------|---------|
{rows}

*Estimated from on-chain inflow history. Does not account for off-chain transfers.*""")

    # ── Recommendations (all tiers) ───────────────────────────────────────
    recs: list[str] = []
    if flagged_count > 0 and report_tier in ("deep", "compliance"):
        recs.append("**Immediately review** interactions with flagged addresses before engaging.")
    elif report_tier == "basic":
        recs.append("Upgrade to **Deep** tier for full counterparty screening.")

    if report_tier in ("deep", "compliance") and anomaly_score > 0.5:
        recs.append("**Request explanation** for anomalous transaction patterns before proceeding.")
    else:
        recs.append("Monitor for future anomalous activity.")

    if report_tier in ("deep", "compliance") and top_token_pct > 70:
        recs.append(f"**Note token concentration risk** — {top_token_pct:.0f}% in {top_token_symbol}.")
    else:
        recs.append("Continue standard due diligence procedures.")

    if report_tier == "compliance":
        recs.append("Download the full JSON report below for audit trail documentation.")

    rec_text = "\n".join(f"{i+1}. {r}" for i, r in enumerate(recs))
    sections.append(f"""---

## Recommendations

{rec_text}

---

*Report generated by ChainSight — Autonomous Wallet Risk Intelligence*
*Powered by Allium · Settled by x402 · Keys by OWS*""")

    return "\n\n".join(sections).strip()


# ---------------------------------------------------------------------------
# LLM-powered report — prompt gated by tier
# ---------------------------------------------------------------------------

async def _call_openrouter(prompt: str, api_key: str) -> str:
    """Call OpenRouter API and return the model's text response."""
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            f"{OPENROUTER_BASE}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "HTTP-Referer":  "https://chainsight.demo",
                "X-Title":       "ChainSight Risk Intelligence",
                "Content-Type":  "application/json",
            },
            json={
                "model": DEFAULT_MODEL,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": prompt},
                ],
                "max_tokens":  1200,
                "temperature": 0.1,   # Low temperature = less creative = less hallucination
            },
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


def _build_llm_prompt(state: dict) -> str:
    """Build the LLM prompt — content gated by report_tier."""
    wallet     = state["wallet_address"]
    risk_score = state.get("risk_score", 0)
    risk_level = state.get("risk_level", "UNKNOWN")
    red_flags  = state.get("red_flags", [])
    anomaly    = state.get("anomaly_score", 0.0)
    tx_history = state.get("tx_history", [])
    cps        = state.get("counterparties", [])
    token_exp  = state.get("token_exposure", {})
    tier       = state.get("report_tier", "basic")
    flow_sum   = state.get("flow_summary", {})
    cost_bas   = state.get("cost_basis", [])

    tx_count  = len(tx_history)
    flagged   = sum(
        1 for cp in cps
        if (cp.is_flagged if hasattr(cp, "is_flagged") else cp.get("is_flagged", False))
    )
    flags_text = "\n".join(f"  - {f}" for f in red_flags) if red_flags else "  (none)"

    # Core block — always included
    prompt = f"""Write a professional blockchain risk assessment report for the wallet below.
Use markdown. Report only what the structured data explicitly states — do not add information.
Only include the sections listed under REQUIRED SECTIONS.

=== STRUCTURED WALLET DATA ===
Wallet: {wallet}
Report Tier: {tier.upper()}
Risk Score: {risk_score}/100
Risk Level: {risk_level} (this is final — do not contradict it)
Transactions analysed (90-day window): {tx_count}
Red Flags (confirmed by scoring engine):
{flags_text}
"""

    # Deep + Compliance: add counterparty + token + anomaly data
    if tier in ("deep", "compliance"):
        top_5_cps = []
        for cp in cps[:5]:
            addr = cp.address          if hasattr(cp, "address")          else cp.get("counterparty", "?")
            vol  = cp.total_volume_usd if hasattr(cp, "total_volume_usd") else cp.get("total_volume_usd", 0)
            cnt  = cp.tx_count         if hasattr(cp, "tx_count")         else cp.get("tx_count", 0)
            flag = cp.is_flagged       if hasattr(cp, "is_flagged")       else cp.get("is_flagged", False)
            top_5_cps.append(
                f"  - {addr[:14]}… ${vol:,.0f} vol | {cnt} txns"
                f"{' | STATUS: FLAGGED (confirmed sanctions match)' if flag else ''}\n"
            )

        positions   = token_exp.get("positions", [])
        tok_summary = ", ".join(
            f"{p['symbol']} {p.get('pct_of_portfolio', 0):.1f}%"
            for p in positions[:5]
        ) if positions else "Insufficient data"

        prompt += f"""
Counterparties: {len(cps)} unique, {flagged} flagged (confirmed sanctions matches)
Top counterparties (by volume):
{"".join(top_5_cps) or "  (none)"}
Behavioural anomaly score (Isolation Forest, 0.0=normal 1.0=extreme): {anomaly:.3f}

Token portfolio breakdown: {tok_summary}
Total portfolio value: ${token_exp.get('total_portfolio_usd', 0):,.2f}
Concentration risk rating: {token_exp.get('concentration_risk', 'Insufficient data')}
"""

    # Compliance: add flow + cost basis data
    if tier == "compliance" and flow_sum:
        flow_rows = "\n".join(
            f"  {r['token']}: in=${r['inflow_usd']:,.0f} out=${r['outflow_usd']:,.0f} net=${r['net_usd']:+,.0f}"
            for r in flow_sum.get("by_token", [])[:6]
        )
        prompt += f"""
Inflows vs Outflows (90-day):
  Total inflow:  ${flow_sum.get('total_inflow', 0):,.2f}
  Total outflow: ${flow_sum.get('total_outflow', 0):,.2f}
  Net flow:      ${flow_sum.get('net_flow', 0):+,.2f}
  By token:
{flow_rows}
"""

    if tier == "compliance" and cost_bas:
        cb_rows = "\n".join(
            f"  {r['token']}: cost=${r['total_inflow_usd']:,.0f} "
            f"current=${r['current_value_usd']:,.0f} PnL={r['pnl_pct']:+.1f}%"
            for r in cost_bas[:6]
        )
        prompt += f"""
Cost Basis Estimates (from on-chain inflow history):
{cb_rows}
"""

    # Required sections by tier
    if tier == "basic":
        sections = (
            "1. Executive Summary (2-3 sentences; lead with risk level and score)\n"
            "2. Transaction Behaviour Analysis\n"
            "3. Recommendations (3 actionable bullet points)\n"
            "Do NOT include counterparty, token exposure, or anomaly score sections."
        )
    elif tier == "deep":
        sections = (
            "1. Executive Summary\n"
            "2. Transaction Behaviour (include anomaly score)\n"
            "3. Counterparty Risk Assessment\n"
            "4. Token Exposure & Concentration Risk\n"
            "5. Compliance Considerations\n"
            "6. Recommendations (3-5 bullet points)"
        )
    else:  # compliance
        sections = (
            "1. Executive Summary\n"
            "2. Transaction Behaviour (include anomaly score)\n"
            "3. Counterparty Risk Assessment\n"
            "4. Token Exposure & Concentration Risk\n"
            "5. Inflows vs Outflows Analysis\n"
            "6. Cost Basis & P&L Summary\n"
            "7. Compliance Considerations\n"
            "8. Recommendations (5 bullet points)\n"
            "9. Note that a full JSON report is available for download."
        )

    prompt += f"\n=== REQUIRED SECTIONS ===\n{sections}"
    prompt += "\n\nIMPORTANT: Report only what the structured data above explicitly states. Do not add information."
    prompt += "\n\nEnd with: \"Report generated by ChainSight | x402-settled | Allium data\""
    return prompt.strip()


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

async def synthesis_agent(state: dict) -> dict:
    """
    LangGraph node: generate the final risk report, gated by report_tier.

    Reads  : all upstream outputs + risk_score / risk_level / red_flags /
             flow_summary / cost_basis
    Writes : state["report"]
    """
    wallet = state["wallet_address"]
    tier   = state.get("report_tier", "basic")
    logger.info("[synthesis_agent] generating %s report for %s", tier, wallet)

    risk_score  = state.get("risk_score", 0)
    risk_level  = state.get("risk_level", "LOW")
    red_flags   = state.get("red_flags", [])
    tx_history  = state.get("tx_history", [])
    cps         = state.get("counterparties", [])
    token_exp   = state.get("token_exposure", {})
    anomaly     = state.get("anomaly_score", 0.0)
    flow_sum    = state.get("flow_summary", {})
    cost_bas    = state.get("cost_basis", [])

    tx_count      = len(tx_history)
    flagged_count = sum(
        1 for cp in cps
        if (cp.is_flagged if hasattr(cp, "is_flagged") else cp.get("is_flagged", False))
    )
    total_portfolio = token_exp.get("total_portfolio_usd", 0.0)
    top_token_sym   = token_exp.get("top_token_symbol", "N/A")
    top_token_pct   = token_exp.get("top_token_pct", 0.0)

    # Try LLM first
    api_key = os.getenv("OPENROUTER_API_KEY", "")
    report  = ""

    if api_key and api_key != "sk-or-v1-placeholder" and len(api_key) > 20:
        try:
            prompt = _build_llm_prompt(state)
            report = await _call_openrouter(prompt, api_key)
            logger.info("[synthesis_agent] LLM report generated (%d chars)", len(report))
        except Exception as exc:
            logger.warning("[synthesis_agent] LLM call failed (%s) — using template", exc)

    if not report:
        report = _build_template_report(
            wallet               = wallet,
            risk_score           = risk_score,
            risk_level           = risk_level,
            red_flags            = red_flags,
            tx_count             = tx_count,
            counterparties_count = len(cps),
            flagged_count        = flagged_count,
            total_portfolio_usd  = total_portfolio,
            top_token_symbol     = top_token_sym,
            top_token_pct        = top_token_pct,
            anomaly_score        = anomaly,
            report_tier          = tier,
            flow_summary         = flow_sum,
            cost_basis           = cost_bas,
        )
        logger.info("[synthesis_agent] template report generated (%d chars)", len(report))

    return {**state, "report": report}