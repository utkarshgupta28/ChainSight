"""
ChainSight Streamlit UI — Autonomous Wallet Risk Intelligence Dashboard.

Dark themed. Polls /status/{job_id} while the LangGraph pipeline runs,
showing live agent-completion updates in real time.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="ChainSight — Wallet Risk Intelligence",
    page_icon="⛓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@300;400;500;600&display=swap');

  /* ── base ── */
  .stApp {
    background-color: #080b0f;
    color: #c9d1d9;
    font-family: 'Inter', sans-serif;
  }
  section[data-testid="stSidebar"] {
    background-color: #0d1117;
    border-right: 1px solid #161b22;
  }

  /* ── type ── */
  h1, h2, h3 { color: #e6edf3; font-weight: 600; letter-spacing: -0.02em; }
  p, li, label { color: #8b949e; }

  /* ── divider ── */
  hr { border-color: #21262d !important; }

  /* ── buttons ── */
  .stButton > button {
    background: #0d1117;
    color: #58a6ff;
    border: 1px solid #30363d;
    border-radius: 6px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.88rem;
    font-weight: 500;
    letter-spacing: 0.03em;
    padding: 0.55rem 1.5rem;
    width: 100%;
    transition: all 0.15s ease;
  }
  .stButton > button:hover {
    background: #161b22;
    border-color: #58a6ff;
    color: #79c0ff;
  }

  /* ── primary action button ── */
  div[data-testid="stButton"]:has(button[kind="primary"]) > button,
  .stButton > button[kind="primary"] {
    background: #1f6feb !important;
    color: #ffffff !important;
    border-color: #1f6feb !important;
  }
  .stButton > button[kind="primary"]:hover {
    background: #388bfd !important;
    border-color: #388bfd !important;
  }

  /* ── inputs ── */
  .stTextInput > div > div > input {
    background: #0d1117;
    border: 1px solid #30363d;
    color: #e6edf3;
    border-radius: 6px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.88rem;
    padding: 0.6rem 0.9rem;
    transition: border-color 0.15s;
  }
  .stTextInput > div > div > input:focus {
    border-color: #58a6ff;
    box-shadow: 0 0 0 3px rgba(88,166,255,0.12);
  }
  .stTextInput > div > div > input::placeholder { color: #484f58; }

  /* ── metric cards ── */
  [data-testid="metric-container"] {
    background: #0d1117;
    border: 1px solid #21262d;
    border-radius: 8px;
    padding: 14px 18px;
  }
  [data-testid="metric-container"] [data-testid="stMetricLabel"] {
    color: #484f58 !important;
    font-size: 0.72rem !important;
    font-family: 'IBM Plex Mono', monospace;
    letter-spacing: 0.08em;
    text-transform: uppercase;
  }
  [data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #e6edf3 !important;
    font-size: 1.6rem !important;
    font-weight: 600 !important;
    font-family: 'IBM Plex Mono', monospace;
  }

  /* ── dataframes ── */
  .stDataFrame {
    border: 1px solid #21262d;
    border-radius: 8px;
    overflow: hidden;
  }
  .stDataFrame thead th {
    background: #161b22 !important;
    color: #8b949e !important;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    border-bottom: 1px solid #21262d !important;
  }
  .stDataFrame tbody tr:hover { background: #161b22 !important; }
  .stDataFrame tbody td {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.82rem;
    color: #c9d1d9 !important;
    border-bottom: 1px solid #161b22 !important;
  }

  /* ── expander ── */
  .streamlit-expanderHeader {
    background: #0d1117 !important;
    border: 1px solid #21262d !important;
    border-radius: 6px !important;
    color: #8b949e !important;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.85rem;
  }

  /* ── radio ── */
  .stRadio > div { gap: 0 !important; }
  .stRadio > div > label {
    background: #0d1117;
    border: 1px solid #21262d;
    border-radius: 0;
    padding: 10px 14px;
    margin: 0;
    cursor: pointer;
    transition: all 0.12s;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.82rem;
    color: #8b949e !important;
  }
  .stRadio > div > label:first-child { border-radius: 6px 6px 0 0; }
  .stRadio > div > label:last-child  { border-radius: 0 0 6px 6px; }
  .stRadio > div > label:hover { border-color: #30363d; background: #161b22; }
  .stRadio > div > label[data-baseweb="radio"]:has(input:checked) {
    background: #111d2e;
    border-color: #1f6feb;
    color: #58a6ff !important;
  }

  /* ── sidebar headings ── */
  section[data-testid="stSidebar"] h2 {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #484f58 !important;
    margin-bottom: 8px;
  }

  /* ── sidebar demo buttons ── */
  section[data-testid="stSidebar"] .stButton > button {
    background: transparent;
    border: 1px solid #21262d;
    color: #8b949e;
    font-size: 0.78rem;
    padding: 0.4rem 0.8rem;
    margin-bottom: 4px;
    text-align: left;
    justify-content: flex-start;
  }
  section[data-testid="stSidebar"] .stButton > button:hover {
    border-color: #30363d;
    color: #c9d1d9;
    background: #161b22;
  }

  /* ── risk badge ── */
  .risk-badge {
    display: inline-block;
    padding: 16px 36px;
    border-radius: 8px;
    font-size: 3rem;
    font-weight: 700;
    font-family: 'IBM Plex Mono', monospace;
    letter-spacing: -0.02em;
    text-align: center;
  }
  .badge-LOW      { background: rgba(35,134,54,0.15);  color: #3fb950; border: 1px solid rgba(63,185,80,0.3); }
  .badge-MEDIUM   { background: rgba(187,128,9,0.15);  color: #d29922; border: 1px solid rgba(210,153,34,0.3); }
  .badge-HIGH     { background: rgba(219,109,40,0.15); color: #e3b341; border: 1px solid rgba(227,179,65,0.3); }
  .badge-CRITICAL { background: rgba(218,54,51,0.15);  color: #f85149; border: 1px solid rgba(248,81,73,0.3); }

  /* ── flag cards ── */
  .flag-card {
    background: rgba(248,81,73,0.08);
    border-left: 2px solid #f85149;
    border-radius: 0 4px 4px 0;
    padding: 8px 14px;
    margin: 5px 0;
    color: #ffa198;
    font-size: 0.85rem;
    font-family: 'IBM Plex Mono', monospace;
  }

  /* ── onramp card ── */
  .onramp-card {
    background: #111d2e;
    border: 1px solid #1f3a5f;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 10px 0;
  }
  .onramp-card p { margin: 0; color: #8b949e; font-size: 0.85rem; line-height: 1.5; }
  .onramp-card strong { color: #58a6ff; font-weight: 500; }

  /* ── header hero ── */
  .cs-header {
    padding: 20px 0 8px;
    border-bottom: 1px solid #21262d;
    margin-bottom: 24px;
  }
  .cs-header h1 {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.9rem;
    font-weight: 600;
    margin: 0 0 4px;
    color: #e6edf3;
    letter-spacing: -0.03em;
  }
  .cs-header .subtitle {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
    color: #484f58;
    letter-spacing: 0.05em;
  }
  .cs-header .tag {
    display: inline-block;
    background: rgba(31,111,235,0.12);
    border: 1px solid rgba(31,111,235,0.3);
    color: #58a6ff;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.08em;
    padding: 2px 8px;
    border-radius: 4px;
    margin-right: 6px;
    text-transform: uppercase;
  }

  /* ── section labels ── */
  .section-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #484f58;
    margin: 0 0 10px;
    border-bottom: 1px solid #21262d;
    padding-bottom: 6px;
  }

  /* ── footer ── */
  .footer {
    text-align: center;
    color: #30363d;
    font-size: 0.72rem;
    font-family: 'IBM Plex Mono', monospace;
    padding: 20px 0 6px;
    border-top: 1px solid #161b22;
    margin-top: 40px;
    letter-spacing: 0.05em;
  }

  /* ── success/info/error overrides ── */
  .stAlert {
    background: #0d1117!important;
    border-radius: 6px !important;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.83rem;
  }

  /* ── link button ── */
  .stLinkButton > a {
    background: #0d1117 !important;
    color: #58a6ff !important;
    border: 1px solid #1f6feb !important;
    border-radius: 6px !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    transition: all 0.15s !important;
  }
  .stLinkButton > a:hover {
    background: #111d2e !important;
    border-color: #388bfd !important;
    color: #79c0ff !important;
  }
</style>
""", unsafe_allow_html=True)

# Hide "Record screen" from Streamlit's hamburger menu
st.markdown("""
<script>
(function hideRecordScreen() {
  const observer = new MutationObserver(() => {
    document.querySelectorAll('[data-testid="main-menu-list"] li').forEach(li => {
      if (li.textContent.trim().startsWith('Record screen')) {
        li.style.display = 'none';
      }
    });
  });
  observer.observe(document.body, { childList: true, subtree: true });
})();
</script>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

TIER_INFO = {
    "basic": {
        "price":    "$0.10 USDC",
        "label":    "Basic",
        "icon":     "◈",
        "includes": ["90-day transaction history", "Behavioural anomaly score", "Token exposure snapshot", "Risk score (0–100)"],
    },
    "deep": {
        "price":    "$0.50 USDC",
        "label":    "Deep",
        "icon":     "◉",
        "includes": ["Everything in Basic", "2-hop counterparty graph", "Flagged address detection", "Full Isolation Forest analysis"],
    },
    "compliance": {
        "price":    "$1.00 USDC",
        "label":    "Compliance",
        "icon":     "◎",
        "includes": ["Everything in Deep", "Normalised inflows/outflows", "Cost basis estimation", "Downloadable JSON report"],
    },
}

DEMO_WALLETS = [
    {"label": "◦ LOW     Vitalik.eth",          "address": "0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045"},
    {"label": "◦ HIGH    Flagged wallet",        "address": "0x8589427373D6D84E98730D7795D8f6f8731FDA16"},
    {"label": "◦ CRITICAL OFAC sanctioned",      "address": "0x098B716B8Aaf21512996dC57EB0615e2383E2f96"},
]

RISK_COLOUR = {
    "LOW":      "#3fb950",
    "MEDIUM":   "#d29922",
    "HIGH":     "#e3b341",
    "CRITICAL": "#f85149",
}


def post_report(wallet: str, tier: str) -> dict:
    resp = requests.post(
        f"{BACKEND_URL}/report/{tier}",
        json={"wallet_address": wallet},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def poll_status(job_id: str) -> dict:
    resp = requests.get(f"{BACKEND_URL}/status/{job_id}", timeout=60)
    resp.raise_for_status()
    return resp.json()


def fetch_onramp_url(amount: float, wallet_address: str = "") -> str | None:
    try:
        params: dict[str, Any] = {"amount": amount}
        if wallet_address:
            params["wallet_address"] = wallet_address
        resp = requests.get(f"{BACKEND_URL}/onramp", params=params, timeout=10)
        resp.raise_for_status()
        return resp.json().get("url")
    except Exception:
        base = "https://buy-sandbox.moonpay.com"
        qs   = f"?currencyCode=usdc_base&baseCurrencyCode=usd&baseCurrencyAmount={amount}"
        return f"{base}{qs}"


def risk_badge_html(score: int, level: str) -> str:
    return f"""
    <div style="text-align:center; padding: 28px 0 16px;">
      <div class="risk-badge badge-{level}">{score}</div>
      <div style="font-family:'IBM Plex Mono',monospace; font-size:0.7rem;
                  letter-spacing:0.14em; color:{RISK_COLOUR.get(level,'#8b949e')};
                  margin-top:10px; text-transform:uppercase;">{level} RISK</div>
      <div style="font-family:'IBM Plex Mono',monospace; font-size:0.65rem;
                  color:#484f58; margin-top:3px; letter-spacing:0.06em;">SCORE / 100</div>
    </div>
    """


def flag_card_html(flag: str) -> str:
    return f'<div class="flag-card">// {flag}</div>'


def build_pie_chart(positions: list[dict]) -> go.Figure:
    if not positions:
        return go.Figure()
    labels = [p["symbol"]    for p in positions[:8]]
    values = [p["value_usd"] for p in positions[:8]]

    colours = ["#1f6feb", "#388bfd", "#58a6ff", "#79c0ff",
               "#a5d6ff", "#cae8ff", "#1158c7", "#0d419d"]

    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.62,
        marker=dict(colors=colours, line=dict(color="#080b0f", width=2)),
        textposition="outside",
        textinfo="percent+label",
        hovertemplate="<b>%{label}</b><br>$%{value:,.2f}<extra></extra>",
    )])
    fig.update_layout(
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        font=dict(color="#8b949e", family="IBM Plex Mono", size=11),
        showlegend=False,
        margin=dict(t=10, b=10, l=10, r=10),
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar() -> str:
    st.sidebar.markdown("## Scan Tier")

    tier_choice = st.sidebar.radio(
        "Tier",
        options=list(TIER_INFO.keys()),
        format_func=lambda k: f"{TIER_INFO[k]['icon']}  {TIER_INFO[k]['label']}  ·  {TIER_INFO[k]['price']}",
        label_visibility="collapsed",
    )

    info = TIER_INFO[tier_choice]
    row_style = "font-family:'IBM Plex Mono',monospace; font-size:0.78rem; color:#8b949e; padding:3px 0; border-bottom:1px solid #161b22;"
    includes_html = "".join(f'<div style="{row_style}">→ {item}</div>' for item in info["includes"])
    st.sidebar.markdown(f"""
    <div style="background:#0d1117; border:1px solid #21262d; border-radius:6px;
                padding:12px 14px; margin:10px 0;">
      <div style="font-family:'IBM Plex Mono',monospace; font-size:0.68rem;
                  letter-spacing:0.1em; color:#484f58; text-transform:uppercase;
                  margin-bottom:8px;">Includes</div>
      {includes_html}
    </div>
    <div style="font-family:'IBM Plex Mono',monospace; font-size:0.7rem;
                color:#484f58; margin-top:8px;">
      Settled via x402 · Base Sepolia
    </div>
    """, unsafe_allow_html=True)

    st.sidebar.divider()
    st.sidebar.markdown("## Demo Wallets")
    for w in DEMO_WALLETS:
        if st.sidebar.button(w["label"], key=f"demo_{w['address'][:8]}"):
            st.session_state["wallet_input"] = w["address"]

    st.sidebar.divider()
    st.sidebar.markdown(
        '<div style="font-family:\'IBM Plex Mono\',monospace; font-size:0.65rem; '
        'color:#30363d; letter-spacing:0.05em; text-align:center;">'
        'allium · x402 · ows · moonpay</div>',
        unsafe_allow_html=True,
    )
    return tier_choice


# ---------------------------------------------------------------------------
# Results renderer
# ---------------------------------------------------------------------------

def render_results(result: dict, tier: str) -> None:
    risk_score = result.get("risk_score", 0)
    risk_level = result.get("risk_level", "UNKNOWN")
    red_flags  = result.get("red_flags", [])
    report     = result.get("report", "")
    token_exp  = result.get("token_exposure", {})
    cps_raw    = result.get("counterparties", [])
    tx_count   = result.get("tx_count", 0)
    anomaly    = result.get("anomaly_score", 0.0)
    wallet     = result.get("wallet_address", "")
    payment_ok = result.get("payment_verified", False)

    if payment_ok:
        st.success("✓  Payment verified via x402 — report unlocked")
    else:
        st.info("ℹ  Demo mode: x402 payment not required locally")

    st.divider()

    col_badge, col_metrics = st.columns([1, 2])

    with col_badge:
        st.markdown(risk_badge_html(risk_score, risk_level), unsafe_allow_html=True)

    with col_metrics:
        m1, m2, m3 = st.columns(3)
        m1.metric("Transactions",   tx_count)
        m2.metric("Counterparties", len(cps_raw))
        m3.metric("Anomaly Score",  f"{anomaly:.2f}")

        flagged = sum(1 for cp in cps_raw if cp.get("is_flagged", False))
        m4, m5, m6 = st.columns(3)
        m4.metric("Flagged CPs",  flagged,
                  delta=f"+{flagged}" if flagged else None,
                  delta_color="inverse")
        m5.metric("Portfolio $",  f"${token_exp.get('total_portfolio_usd', 0):,.0f}")
        m6.metric("Top Token",    f"{token_exp.get('top_token_symbol', '?')} "
                                   f"{token_exp.get('top_token_pct', 0):.0f}%")

    st.divider()

    if red_flags:
        st.markdown('<div class="section-label">Red Flags</div>', unsafe_allow_html=True)
        for flag in red_flags:
            st.markdown(flag_card_html(flag), unsafe_allow_html=True)
        st.markdown("")

    col_chart, col_table = st.columns([1, 1])

    with col_chart:
        st.markdown('<div class="section-label">Token Exposure</div>', unsafe_allow_html=True)
        positions = token_exp.get("positions", [])
        if positions:
            fig = build_pie_chart(positions)
            st.plotly_chart(fig, use_container_width=True)
            total = token_exp.get("total_portfolio_usd", 0)
            st.caption(f"Portfolio: **${total:,.2f}** · Concentration: **{token_exp.get('concentration_risk', 'N/A')}**")
        else:
            st.info("No token data available")

    with col_table:
        st.markdown('<div class="section-label">Top Counterparties</div>', unsafe_allow_html=True)
        if cps_raw:
            import pandas as pd
            rows = []
            for cp in cps_raw[:10]:
                rows.append({
                    "Address":  cp.get("address", "")[:14] + "…",
                    "Txns":     cp.get("tx_count", 0),
                    "Volume $": f"${cp.get('total_volume_usd', 0):,.0f}",
                    "Flagged":  "⚠" if cp.get("is_flagged") else "✓",
                })
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("No counterparty data available")

    st.divider()

    with st.expander("Full AI Risk Report", expanded=True):
        if report:
            st.markdown(report)
        else:
            st.info("No report generated")

    if tier == "compliance":
        st.divider()
        st.markdown('<div class="section-label">Download</div>', unsafe_allow_html=True)
        report_json = json.dumps(result, indent=2, default=str)
        st.download_button(
            label     = "⬇  Download compliance report JSON",
            data      = report_json,
            file_name = f"chainsight_{wallet[:10]}_compliance.json",
            mime      = "application/json",
        )

    st.markdown(
        '<div class="footer">chainsight · allium · x402 · ows · moonpay</div>',
        unsafe_allow_html=True,
    )


AGENT_STEPS = [
    "Fetching 90-day transaction history from Allium…",
    "Mapping counterparty graph and flagging bad actors…",
    "Running Isolation Forest anomaly detection…",
    "Analysing token balances and concentration risk…",
    "Generating AI risk report…",
]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    st.markdown("""
    <div class="cs-header">
      <div style="margin-bottom:10px;">
        <span class="tag">x402</span>
        <span class="tag">Allium</span>
        <span class="tag">OWS</span>
        <span class="tag">MoonPay</span>
      </div>
      <h1>⛓ ChainSight</h1>
      <div class="subtitle">autonomous wallet risk intelligence</div>
    </div>
    """, unsafe_allow_html=True)

    tier = render_sidebar()

    defaults = {
        "phase":           "idle",
        "job_id":          "",
        "active_tier":     "basic",
        "result":          None,
        "completed_steps": [],
        "error_msg":       "",
        "wallet_input":    "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    wallet = st.text_input(
        "Wallet Address",
        placeholder      = "0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045",
        help             = "Enter any EVM wallet address (Ethereum, Base, Arbitrum…)",
        label_visibility = "collapsed",
        key              = "wallet_input",
    )

    tier_price  = {"basic": 0.10, "deep": 0.50, "compliance": 1.00}[tier]
    _onramp_key = f"onramp_{tier}"

    if _onramp_key not in st.session_state:
        st.session_state[_onramp_key] = fetch_onramp_url(
            amount         = tier_price,
            wallet_address = wallet.strip() if wallet else "",
        )

    if wallet and st.session_state.get("_last_onramp_wallet") != wallet:
        st.session_state["_last_onramp_wallet"] = wallet
        st.session_state[_onramp_key] = fetch_onramp_url(
            amount         = tier_price,
            wallet_address = wallet.strip(),
        )

    st.markdown(
        f"""
        <div class="onramp-card">
          <p>No USDC? Buy <strong>${tier_price:.2f} USDC on Base</strong> with a card via MoonPay — arrives in ~60 seconds.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _, btn_col, _ = st.columns([1, 2, 1])
    with btn_col:
        st.link_button(
            label               = f"Buy ${tier_price:.2f} USDC →",
            url                 = st.session_state[_onramp_key],
            use_container_width = True,
        )

    st.markdown("")

    analyse_clicked = st.button(
        "Analyze Wallet →",
        disabled=st.session_state["phase"] == "polling",
    )

    if analyse_clicked:
        addr = wallet.strip()
        if not addr.startswith("0x") or len(addr) != 42:
            st.error("Invalid address — must be 0x… 42 characters")
        else:
            try:
                envelope = post_report(addr, tier)
            except requests.ConnectionError:
                st.error(f"Cannot reach backend at {BACKEND_URL}. Is uvicorn running?")
                st.stop()
            except Exception as exc:
                st.error(f"Backend error: {exc}")
                st.stop()

            st.session_state["phase"]           = "polling"
            st.session_state["job_id"]          = envelope["job_id"]
            st.session_state["active_tier"]     = tier
            st.session_state["result"]          = None
            st.session_state["completed_steps"] = []
            st.rerun()

    if st.session_state["phase"] == "polling":
        with st.status("Running ChainSight agents…", expanded=True) as status_box:
            for msg in st.session_state["completed_steps"]:
                st.write(f"✓ {msg}")

            try:
                job_data = poll_status(st.session_state["job_id"])
            except Exception as exc:
                status_box.update(label=f"Poll error: {exc}", state="error")
                st.session_state["phase"]     = "error"
                st.session_state["error_msg"] = str(exc)
                st.stop()

            status   = job_data.get("status", "running")
            progress = job_data.get("progress", 0)

            steps_due    = min(int(progress / 20), len(AGENT_STEPS))
            already_done = len(st.session_state["completed_steps"])
            for i in range(already_done, steps_due):
                st.write(f"✓ {AGENT_STEPS[i]}")
                st.session_state["completed_steps"].append(AGENT_STEPS[i])

            if status == "done":
                for i in range(len(st.session_state["completed_steps"]), len(AGENT_STEPS)):
                    st.write(f"✓ {AGENT_STEPS[i]}")
                status_box.update(label="Analysis complete", state="complete")
                st.session_state["result"] = job_data.get("result")
                st.session_state["phase"]  = "done"
                st.rerun()

            elif status == "error":
                err = job_data.get("error", "unknown error")
                status_box.update(label=err, state="error")
                st.session_state["phase"]     = "error"
                st.session_state["error_msg"] = err
                st.stop()

            else:
                time.sleep(2)
                st.rerun()

    if st.session_state["phase"] == "error":
        st.error(f"Pipeline error: {st.session_state.get('error_msg', 'unknown')}")
        if st.button("Try again"):
            st.session_state["phase"] = "idle"
            st.rerun()

    if st.session_state["phase"] == "done" and st.session_state.get("result"):
        render_results(
            st.session_state["result"],
            st.session_state["active_tier"],
        )


if __name__ == "__main__":
    main()