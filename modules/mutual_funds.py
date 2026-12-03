"""Mutual fund scheme search and historical NAV loading via MFapi.in."""

import pandas as pd
import requests

API_BASE_URL = "https://api.mfapi.in"
REQUEST_HEADERS = {"User-Agent": "MarketPulseAI/1.0"}


def search_mutual_funds(query, limit=30):
    """Search Indian mutual fund schemes and return scheme codes and names."""
    query = str(query).strip()
    if len(query) < 2:
        raise ValueError("Enter at least two characters to search.")

    response = requests.get(
        f"{API_BASE_URL}/mf/search",
        params={"q": query},
        headers=REQUEST_HEADERS,
        timeout=20,
    )
    response.raise_for_status()
    payload = response.json()

    if not isinstance(payload, list):
        raise ValueError("The mutual fund API returned an unexpected response.")

    rows = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        code = item.get("schemeCode")
        name = item.get("schemeName")
        if code is not None and name:
            rows.append({"schemeCode": str(code), "schemeName": str(name)})

    result = pd.DataFrame(rows, columns=["schemeCode", "schemeName"])
    if not result.empty:
        result = (
            result.drop_duplicates(subset=["schemeCode"])
            .head(max(1, int(limit)))
            .reset_index(drop=True)
        )
    return result


def load_mutual_fund_nav(scheme_code):
    """Download a scheme's full available NAV history as Date and NAV columns."""
    code = str(scheme_code).strip()
    if not code.isdigit():
        raise ValueError("The mutual fund scheme code must contain digits only.")

    response = requests.get(
        f"{API_BASE_URL}/mf/{code}",
        headers=REQUEST_HEADERS,
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()

    records = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(records, list) or not records:
        raise ValueError(f"No historical NAV data was returned for scheme {code}.")

    nav = pd.DataFrame(records)
    if not {"date", "nav"}.issubset(nav.columns):
        raise ValueError("The NAV response is missing date or nav fields.")

    nav = nav.rename(columns={"date": "Date", "nav": "NAV"})
    nav["Date"] = pd.to_datetime(nav["Date"], format="%d-%m-%Y", errors="coerce")
    nav["NAV"] = pd.to_numeric(nav["NAV"], errors="coerce")
    nav = nav.dropna(subset=["Date", "NAV"])
    nav = nav[nav["NAV"] > 0]
    nav = nav.drop_duplicates(subset=["Date"]).sort_values("Date")
    nav = nav.reset_index(drop=True)

    if len(nav) < 60:
        raise ValueError(
            f"Scheme {code} has only {len(nav)} valid NAV observations; "
            "at least 60 are required for this comparison."
        )
    return nav
