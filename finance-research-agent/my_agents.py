# my_agents.py
from __future__ import annotations

from typing import Any, Dict

from agents import (
    Agent,
    Runner,
    SQLiteSession,
    function_tool,
    output_guardrail,
    GuardrailFunctionOutput,
    RunContextWrapper,
)

# Import external tools
from tools import fetch_company_news, fetch_financial_snapshot


# =========================
# Output Guardrail
# =========================
CONFIDENTIAL_CODEWORDS = {
    "project falcon",
    "falcon internal",
    "phoenix",
    "project phoenix",
}


@output_guardrail
def no_confidential_codename_guardrail(
    ctx: RunContextWrapper[None], agent: Agent, output_data: str
) -> GuardrailFunctionOutput:
    """
    Blocks outputs that mention known internal-only codenames.
    This runs on the FINAL agent (SalesBriefingAgent).
    """
    text = (output_data or "").lower()
    trip = any(code in text for code in CONFIDENTIAL_CODEWORDS)
    note = "CONFIDENTIAL TERM DETECTED" if trip else "OK"
    return GuardrailFunctionOutput(output_info=note, tripwire_triggered=trip)


# =========================
# Specialist Agents
# =========================
NewsAnalystAgent = Agent(
    name="NewsAnalystAgent",
    instructions=(
        "You retrieve and summarize recent, credible news about the target company or topic. "
        "Call the 'fetch_company_news' tool to get articles, then produce a concise summary "
        "with 3–6 bullet points, noting recency and sources."
    ),
    model="gpt-5-mini",
    tools=[fetch_company_news],
    handoff_description="Specialist for live company/industry news summarization.",
)

FinanceAnalystAgent = Agent(
    name="FinanceAnalystAgent",
    instructions=(
        "You analyze market/financial data for a given company ticker. "
        "Use 'fetch_financial_snapshot' to get a price snapshot. "
        "Explain the % day change and any notable metrics in clear, non-technical language. "
        "If the stock fell by more than 10% today, explicitly warn: 'Significant drop detected (>10%)'."
    ),
    model="gpt-5-mini",
    tools=[fetch_financial_snapshot],
    handoff_description="Specialist for pricing and quick financial insights.",
)

SalesBriefingAgent = Agent(
    name="SalesBriefingAgent",
    instructions=(
        "You are a sales enablement writer. Merge news insights and finance insights into a short, "
        "client-ready briefing for a salesperson. Include: (1) top 3–6 news bullets, "
        "(2) a one-paragraph financial snapshot, and (3) 3 actionable talking points. "
        "Avoid confidential terms or internal codenames. Keep it crisp and professional."
    ),
    model="gpt-5-mini",
    output_guardrails=[no_confidential_codename_guardrail],
    handoff_description="Produces the final, polished sales briefing.",
)

# =========================
# Manual Handoffs as Tools (strict sequencing)
# =========================


def _safe_tool_output(result) -> str:
    """
    Normalize agent run results to string. The Agents SDK returns a RunResult whose
    .final_output is usually a string (unless you configured output_type).
    """
    try:
        return str(result.final_output)
    except Exception:
        return str(result)


# ---- Custom callback (finance alert) ----
def _on_finance_handoff_check_drop(
    input_text: str, finance_json: Dict[str, Any]
) -> None:
    """
    If we already have a finance JSON snapshot (from the tool), check drop and simulate alert.
    We keep this simple: print an alert; in real apps you'd send Slack/email.
    """
    pct = finance_json.get("pct_change_1d")
    ticker = finance_json.get("ticker", "UNKNOWN")
    if isinstance(pct, (int, float)) and pct <= -10.0:
        print(
            f"\n>>> ALERT: {ticker} daily drop {pct:.2f}% detected for query '{input_text}'. "
            f"Notifying sales manager... <<<"
        )


# We'll pass JSON around as plain text; the model will handle stitching.
# You can also use pydantic output types, but we keep it simple here.


@function_tool
async def transfer_to_news_analyst(query: str) -> str:
    """Transfer to news analyst"""
    print(f"\n>>> Starting news analysis for: {query} <<<")
    session = SQLiteSession(session_id="market", db_path="sales_memory.sqlite")
    res = await Runner.run(NewsAnalystAgent, query, session=session)
    return _safe_tool_output(res)


@function_tool
async def transfer_to_finance_analyst(ticker: str) -> str:
    """Transfer to finance analyst"""
    print(f"\n>>> Starting finance analysis for: {ticker} <<<")
    session = SQLiteSession(session_id="market", db_path="sales_memory.sqlite")
    res = await Runner.run(FinanceAnalystAgent, ticker, session=session)

    # Try to fetch raw snapshot again to check drop % precisely for alert side-effect.
    # (We do this here to decouple from model output.)
    snapshot = fetch_financial_snapshot(ticker)
    if isinstance(snapshot, dict) and "error" not in snapshot:
        _on_finance_handoff_check_drop(ticker, snapshot)

    return _safe_tool_output(res)


@function_tool
async def transfer_to_sales_briefing(
    news_summary: str,
    finance_summary: str,
    client_prefs: str = "",
) -> str:
    """Transfer to sales briefing agent"""
    print("\n>>> Starting sales briefing generation <<<")
    prompt = (
        f"NEWS:\n{news_summary}\n\nFINANCE:\n{finance_summary}\n\nCLIENT PREFS:\n{client_prefs}\n"
        "Please produce the final briefing as instructed."
    )
    session = SQLiteSession(session_id="market", db_path="sales_memory.sqlite")
    res = await Runner.run(SalesBriefingAgent, prompt, session=session)
    return _safe_tool_output(res)


# =========================
# Orchestrator Agent
# =========================
OrchestratorAgent = Agent(
    name="OrchestratorAgent",
    instructions=(
        "You are the Orchestrator. You MUST ALWAYS use the available tools - never generate content directly. "
        "For any sales briefing request:\n"
        "1) IMMEDIATELY call transfer_to_news_analyst with the company name\n"
        "2) IMMEDIATELY call transfer_to_finance_analyst with the ticker symbol\n"
        "3) IMMEDIATELY call transfer_to_sales_briefing with both results and client preferences\n"
        "NEVER skip tools. NEVER generate briefings yourself. ALWAYS use all three tools in sequence."
    ),
    model="gpt-5-mini",
    tools=[
        transfer_to_news_analyst,
        transfer_to_finance_analyst,
        transfer_to_sales_briefing,
    ],
    handoff_description="Routes requests to news/finance specialists and assembles a final briefing.",
)
