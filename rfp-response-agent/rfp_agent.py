"""
Automated RFP Response Assistant (single-file demo)

Requirements (install):
    pip install openai agents numpy python-dotenv

Environment:
    - Set OPENAI_API_KEY in your environment or a .env file.

What this script shows:
  1) A mini semantic-search tool built on text-embedding-3-small.
  2) Four specialized agents (orchestrator + 3 specialists).
  3) A deterministic, multi-step pipeline implemented as a single tool
     that the orchestrator MUST call (no "intelligent shortcuts").
  4) Persistent session via SQLiteSession.
  5) A custom "on_handoff-like" callback that fires right before the
     Compliance step begins (prints an alert).
  6) An output guardrail on the final agent to block confidential terms.
"""

import os
import asyncio
from typing import List, Dict, Any, Optional

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

# OpenAI Agents SDK
from agents import (
    Agent,
    Runner,
    SQLiteSession,
    RunContextWrapper,
    function_tool,
    input_guardrail,
    output_guardrail,
    GuardrailFunctionOutput,
)

# ---------------------------------------------------------------------
# 0) Environment & global client
# ---------------------------------------------------------------------

load_dotenv()

if not os.environ.get("OPENAI_API_KEY"):
    raise ValueError(
        "OPENAI_API_KEY is missing. Set it in your environment or a .env file."
    )

client = OpenAI()

# Models
GENERATION_MODEL = "gpt-5-mini"  # Use a reasoning/chat-capable model you have access to
EMBEDDING_MODEL = "text-embedding-3-small"

# ---------------------------------------------------------------------
# 1) Sample knowledge base (RFP_KB) and mini semantic search utilities
# ---------------------------------------------------------------------

# Simple in-memory KB; we will lazily add embeddings in-place
RFP_KB: List[Dict[str, Any]] = [
    {
        "text": "We are ISO 27001 certified and complete annual SOC 2 Type II audits.",
        "embedding": None,
    },
    {
        "text": "Our platform supports SSO via SAML 2.0 and SCIM 2.0 for automated user provisioning.",
        "embedding": None,
    },
    {
        "text": "We offer 99.95% monthly uptime SLA with financially-backed service credits.",
        "embedding": None,
    },
    {
        "text": "Data is encrypted at rest with AES-256 and in transit with TLS 1.2+.",
        "embedding": None,
    },
    {
        "text": "We provide 24/7 enterprise support with a one-hour response time for P1 incidents.",
        "embedding": None,
    },
]


def _embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Embed a list of texts using the embeddings API.
    """
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [d.embedding for d in resp.data]


def _ensure_kb_embeddings():
    """
    Lazily embed all KB rows that do not yet have an embedding.
    """
    missing_indices = [i for i, row in enumerate(RFP_KB) if row["embedding"] is None]
    if not missing_indices:
        return
    to_embed = [RFP_KB[i]["text"] for i in missing_indices]
    embs = _embed_texts(to_embed)
    for idx, emb in zip(missing_indices, embs):
        RFP_KB[idx]["embedding"] = np.array(emb, dtype=np.float32)


def _embed_query(query: str) -> np.ndarray:
    """
    Embed a single query string.
    """
    arr = _embed_texts([query])[0]
    return np.array(arr, dtype=np.float32)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def _top_k_snippets(query: str, k: int = 3) -> List[Dict[str, Any]]:
    """
    Return the top-k most relevant KB rows for a query.
    """
    _ensure_kb_embeddings()
    q = _embed_query(query)
    scored = []
    for row in RFP_KB:
        emb = row["embedding"]
        if emb is None:
            continue
        score = _cosine_sim(q, emb)
        scored.append((score, row))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [row for _, row in scored[:k]]


# ---------------------------------------------------------------------
# 2) Mini semantic search tool (callable by agents)
# ---------------------------------------------------------------------


@function_tool
def search_rfp_kb(query: str, top_k: int = 3) -> str:
    """
    Semantic search over the in-memory RFP knowledge base.

    Args:
        query: The information need (e.g., a section of an RFP to answer).
        top_k: How many top snippets to return (default 3).

    Returns:
        A newline-separated list of the most relevant snippets from the KB.
        Agents should use these snippets as evidence/context in their drafts.
    """
    results = _top_k_snippets(query, k=top_k)
    if not results:
        return "No relevant snippets found."
    # Return a simple text block (LLMs handle this well as context)
    lines = [f"- {r['text']}" for r in results]
    return "Relevant KB snippets:\n" + "\n".join(lines)


# ---------------------------------------------------------------------
# 3) Callback used as a custom 'handoff-like' alert before Compliance
# ---------------------------------------------------------------------


def notify_bid_manager(ctx: RunContextWrapper[SQLiteSession]):
    """
    Called right before the ComplianceCheckerAgent runs.
    In real life, this could send an email/Slack alert or log a metric.
    """
    print(
        "\n>>> ALERT: Compliance review starting (possible gap). Notifying bid manager... <<<\n"
    )


# ---------------------------------------------------------------------
# 4) Guardrail: block confidential terms in final output
# ---------------------------------------------------------------------

BANNED_KEYWORDS = {"project phoenix", "internal-only", "do-not-share"}


@output_guardrail
def confidentiality_guardrail(
    ctx: RunContextWrapper[SQLiteSession], agent: Agent, output_data: str
) -> GuardrailFunctionOutput:
    """
    Output guardrail that blocks specific confidential terms from being returned.
    - If triggered, the agent's turn will be retried by the SDK unless you
      change behavior. Here we simply report which term was found.
    """
    lower = (output_data or "").lower()
    for term in BANNED_KEYWORDS:
        if term in lower:
            return GuardrailFunctionOutput(
                output_info=f"Blocked confidential term: '{term}'",
                tripwire_triggered=True,
            )
    return GuardrailFunctionOutput(output_info="OK", tripwire_triggered=False)


# ---------------------------------------------------------------------
# 5) Define the four Agents
# ---------------------------------------------------------------------

# Technical Writer uses the KB search tool to build a draft
technical_writer_agent = Agent(
    name="TechnicalWriterAgent",
    instructions=(
        "You are a technical proposal writer. Given an RFP section, "
        "you MUST call the `search_rfp_kb` tool first to retrieve relevant evidence, "
        "then produce a concise, well-structured draft that cites the retrieved snippets. "
        "Avoid inventing facts beyond the KB unless they are generic best practices."
    ),
    model=GENERATION_MODEL,
    tools=[search_rfp_kb],
)

# Compliance Checker validates against mandatory requirements
compliance_checker_agent = Agent(
    name="ComplianceCheckerAgent",
    instructions=(
        "You are a compliance reviewer. You will receive:\n"
        "1) The original RFP text (with mandatory requirements), and\n"
        "2) The draft answer from the Technical Writer.\n\n"
        "Your job: produce a 'Compliance Report' with PASS/FAIL per requirement, "
        "list any GAPS with concrete fixes, and output a 'Revised Draft' that addresses all gaps. "
        "If anything is unclear, propose a short clarification question for the client."
    ),
    model=GENERATION_MODEL,
)

# Tone & Branding polishes and ensures voice consistency; guardrail attached
tone_branding_agent = Agent(
    name="ToneBrandingAgent",
    instructions=(
        "You are a communications specialist. Polish the 'Revised Draft' into a final, "
        "client-facing answer. Keep it empathetic, clear, and on-brand. "
        "Do NOT add new promises or claims; only improve clarity and tone."
    ),
    model=GENERATION_MODEL,
    output_guardrails=[confidentiality_guardrail],
)

# Orchestrator will call one pipeline tool that handles all steps deterministically
# We configure tool_use_behavior to STOP after it calls the pipeline tool.
# This prevents the orchestrator from 'simulating' the rest of the steps.
# (See Agents SDK: StopAtTools behavior)
# NOTE: the tool itself is defined next; we reference it by name in the behavior.
STOP_AT_TOOL_NAME = "run_rfp_pipeline"  # must match the tool's actual name

rfp_orchestrator_agent = Agent(
    name="RFPOrchestratorAgent",
    instructions=(
        "You are the RFP Intake Orchestrator.\n"
        "You MUST call the tool `run_rfp_pipeline` with the user's full RFP request. "
        "Do NOT answer directly."
    ),
    model=GENERATION_MODEL,
    # The tools list will be set after we define the tool function below.
    # We also configure tool_use_behavior to stop right after calling the pipeline tool.
    tool_use_behavior={"stop_at_tool_names": [STOP_AT_TOOL_NAME]},
)

# ---------------------------------------------------------------------
# 6) A deterministic multi-step pipeline as a single tool
#    Orchestrator -> TechnicalWriter -> ComplianceChecker -> ToneBranding
# ---------------------------------------------------------------------


@function_tool
async def run_rfp_pipeline(
    ctx: RunContextWrapper[SQLiteSession],
    rfp_request: str,
    client_prefs: Optional[str] = None,
) -> str:
    """
    Execute the full RFP pipeline deterministically:

    1) TechnicalWriterAgent drafts an answer (using semantic search).
    2) (Custom callback) Notify bid manager that compliance review is starting.
    3) ComplianceCheckerAgent validates the draft and produces a revised version.
    4) ToneBrandingAgent polishes the final response.

    Args:
        rfp_request: The full RFP question/section provided by the client.
        client_prefs: Optional preferences (e.g., emphasize certifications).
    Returns:
        Final polished response (string) suitable for client delivery.
    """

    # 1) Technical Writing (uses search_rfp_kb)
    tw_prompt = (
        "RFP SECTION / QUESTION:\n"
        f"{rfp_request}\n\n"
        "Tasks:\n"
        "- First, call the `search_rfp_kb` tool to gather relevant snippets.\n"
        "- Then write a concise, well-structured draft that uses those snippets as evidence."
    )
    tw_result = await Runner.run(
        technical_writer_agent,
        tw_prompt,
        session=ctx.context,  # persist conversation in this SQLite session
    )
    draft_text = tw_result.final_output

    # 2) Custom 'handoff-like' callback before Compliance
    notify_bid_manager(ctx)

    # 3) Compliance Checking
    cc_prompt = (
        "ORIGINAL RFP (including mandatory requirements):\n"
        f"{rfp_request}\n\n"
        "DRAFT ANSWER (from technical writer):\n"
        f"{draft_text}\n\n"
        "Please produce:\n"
        "- 'Compliance Report' with PASS/FAIL per requirement\n"
        "- 'GAPS' section with fixes\n"
        "- 'Revised Draft' that addresses all gaps\n"
    )
    cc_result = await Runner.run(
        compliance_checker_agent,
        cc_prompt,
        session=ctx.context,
    )
    cc_text = cc_result.final_output

    # 4) Tone & Branding polish (final step with guardrail)
    tb_prompt = (
        "Company Voice Guidelines:\n"
        "- Clear, concise, empathetic, and confident.\n"
        "- No new claims; only clarify and polish.\n\n"
        "INPUT (Compliance-Reviewed Draft):\n"
        f"{cc_text}\n\n"
        f"Client Preferences (if any): {client_prefs or 'None'}\n\n"
        "Output ONLY the final, polished client-facing answer."
    )
    tb_result = await Runner.run(
        tone_branding_agent,
        tb_prompt,
        session=ctx.context,
    )
    final_text = tb_result.final_output
    return final_text


# Now that the tool exists, attach it to the orchestrator
rfp_orchestrator_agent.tools = [run_rfp_pipeline]

# ---------------------------------------------------------------------
# 7) Main execution: run an end-to-end demo
# ---------------------------------------------------------------------


async def main():
    # Persisted memory: stores client preferences, historical gaps, etc.
    session = SQLiteSession("rfp_demo", "rfp_history.sqlite")

    # Example client RFP request (include a 'must-have' to exercise Compliance)
    sample_rfp_text = (
        "Client RFP excerpt:\n"
        "- Must have SSO support (SAML preferred) with automated provisioning (SCIM).\n"
        "- Must maintain at least 99.9% uptime SLA.\n"
        "- Please describe your security posture (encryption, compliance).\n"
        "Question: Describe how your platform meets these requirements."
    )

    # Optional client preferences remembered across runs (you could store/retrieve
    # these in the session via tool calls or separate metadata; keeping it simple)
    client_preferences = "Emphasize ISO 27001 and SOC 2 Type II certifications."

    # Run the orchestrator once. Because of StopAtTools behavior and instructions,
    # it will call run_rfp_pipeline (which executes the full chain deterministically).
    result = await Runner.run(
        rfp_orchestrator_agent,
        sample_rfp_text,
        session=session,
    )

    print("\n=== FINAL POLISHED RFP RESPONSE ===\n")
    print(result.final_output)
    print("\n===================================\n")

    # Tip: Rerun with different RFP text to see persistent session effects


if __name__ == "__main__":
    asyncio.run(main())
