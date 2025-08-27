# tools.py
import os
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv
from newsapi import NewsApiClient
import yfinance as yf

from agents import function_tool

load_dotenv()

# ------------ Utilities ------------


def _safe_get_env(name: str, required: bool = True) -> Optional[str]:
    val = os.getenv(name)
    if required and not val:
        raise RuntimeError(f"Environment variable {name} is not set.")
    return val


# ------------ NEWS API TOOL ------------


@function_tool
def fetch_company_news(
    company: str, days: int = 7, max_results: int = 6
) -> List[Dict[str, Any]]:
    """
    Simple wrapper for News API (newsapi.org).
    """
    api_key = _safe_get_env("NEWSAPI_API_KEY")
    client = NewsApiClient(api_key=api_key)

    # date window
    to_dt = datetime.utcnow()
    from_dt = to_dt - timedelta(days=max(1, days))

    try:
        res = client.get_everything(
            q=company,
            language="en",
            sort_by="publishedAt",
            from_param=from_dt.strftime("%Y-%m-%d"),
            to=to_dt.strftime("%Y-%m-%d"),
            page_size=max_results,
        )
    except Exception as e:
        return [{"error": f"News API error: {e}"}]

    if res.get("status") != "ok":
        return [{"error": f"News API returned non-ok status: {res}"}]

    items = res.get("articles", [])[:max_results]
    out = []
    for a in items:
        out.append(
            {
                "title": a.get("title"),
                "url": a.get("url"),
                "source": (a.get("source") or {}).get("name"),
                "publishedAt": a.get("publishedAt"),
                "description": a.get("description"),
            }
        )
    if not out:
        out.append(
            {"info": f"No recent articles found for '{company}' in last {days} days."}
        )
    return out


# ------------ FINANCE TOOL (Yahoo Finance via yfinance) ------------


@function_tool
def fetch_financial_snapshot(ticker: str) -> Dict[str, Any]:
    """
    Returns a minimal snapshot and a derived % change.
    """
    try:
        tk = yf.Ticker(ticker)
        info = tk.info or {}

        price = info.get("currentPrice") or info.get("regularMarketPrice")
        prev_close = info.get("previousClose") or info.get("regularMarketPreviousClose")
        pct_change = None
        if price is not None and prev_close:
            try:
                pct_change = (
                    (float(price) - float(prev_close)) / float(prev_close) * 100.0
                )
            except Exception:
                pct_change = None

        return {
            "ticker": ticker.upper(),
            "price": price,
            "previous_close": prev_close,
            "pct_change_1d": pct_change,
            "market_cap": info.get("marketCap"),
            "beta": info.get("beta"),
            "pe_ratio": info.get("trailingPE") or info.get("forwardPE"),
            "currency": info.get("currency"),
            "longName": info.get("longName"),
        }
    except Exception as e:
        return {"error": f"yfinance error for {ticker}: {e}"}
