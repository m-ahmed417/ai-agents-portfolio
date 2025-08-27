# main.py
import os
import asyncio
from dotenv import load_dotenv

from my_agents import OrchestratorAgent, Runner, SQLiteSession

load_dotenv()


def _require_env(name: str) -> str:
    val = os.getenv(name)
    if not val:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return val


async def main():
    # --- Validate keys ---
    _require_env("OPENAI_API_KEY")  # used implicitly by Agents SDK
    _require_env("NEWSAPI_API_KEY")  # used by the news tool

    # --- Persistent session (stores preferences/history) ---
    # Use a stable session_id per team/user to accumulate memory.
    session = SQLiteSession(session_id="sales_team_acme", db_path="sales_memory.sqlite")

    # --- Sample query ---
    # Provide both a company name and a ticker. You can change these to real ones, e.g., "Microsoft" / "MSFT"
    company_name = "APPLE"
    company_ticker = "AAPL"

    user_query = (
        f"Create a sales briefing for {company_name} (ticker: {company_ticker}). "
        "Client preferences: always include one competitor comparison and keep the tone upbeat."
    )

    print(f"Starting analysis for {company_name} ({company_ticker})...")

    # --- Run orchestrator (async) ---
    result = await Runner.run(OrchestratorAgent, user_query, session=session)

    print("\n" + "=" * 80)
    print("FINAL SALES BRIEFING")
    print("=" * 80)
    if result.final_output:
        print(result.final_output)
    else:
        print("No final output received")
        print("Result object:", result)
    print("=" * 80 + "\n")

    # Optional: show token usage accumulation
    try:
        usage = result.context_wrapper.usage
        print(f"Tokens used (prompt+completion total): {usage.total_tokens}")
    except Exception:
        pass


if __name__ == "__main__":
    asyncio.run(main())
