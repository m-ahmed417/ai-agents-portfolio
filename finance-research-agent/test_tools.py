#!/usr/bin/env python3
"""
Simple test to verify individual agents and tools work correctly
"""

import asyncio
from my_agents import NewsAnalystAgent, FinanceAnalystAgent, Runner, SQLiteSession


async def test_individual_agents():
    session = SQLiteSession(session_id="test", db_path="test.sqlite")

    print("Testing NewsAnalystAgent...")
    try:
        news_result = await Runner.run(NewsAnalystAgent, "Apple", session=session)
        print("News Result:", news_result.final_output[:200] + "...")
    except Exception as e:
        print("News Error:", e)

    print("\nTesting FinanceAnalystAgent...")
    try:
        finance_result = await Runner.run(FinanceAnalystAgent, "AAPL", session=session)
        print("Finance Result:", finance_result.final_output[:200] + "...")
    except Exception as e:
        print("Finance Error:", e)


if __name__ == "__main__":
    asyncio.run(test_individual_agents())
