"""Search Indian mutual fund schemes using the public MFapi.in API."""

import requests
import pandas as pd

API_BASE_URL = "https://api.mfapi.in"


def search_mutual_funds(query, limit=30):
    """Return matching scheme codes and names for a search query."""
    query = str(query).strip()
    if len(query) < 2:
        raise ValueError("Enter at least two characters to search.")

    response = requests.get(
        f"{API_BASE_URL}/mf/search",
        params={"q": query},
        headers={"User-Agent": "MarketPulseAI/1.0"},
        timeout=20
    )
    response.raise_for_status()

    payload = response.json()
    if not isinstance(payload, list):
        raise ValueError("The mutual fund API returned an unexpected response.")

    rows = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        scheme_code = item.get("schemeCode")
        scheme_name = item.get("schemeName")
        if scheme_code is None or not scheme_name:
            continue
        rows.append({
            "schemeCode": str(scheme_code),
            "schemeName": str(scheme_name)
        })

    result = pd.DataFrame(rows, columns=["schemeCode", "schemeName"])
    if not result.empty:
        result = result.drop_duplicates(subset=["schemeCode"])
        result = result.head(max(1, int(limit))).reset_index(drop=True)
    return result
