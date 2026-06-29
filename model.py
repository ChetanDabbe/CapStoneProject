"""
IPL 2025 Auction Intelligence — Analytics Model (Python port)
=============================================================
A transparent, role-relative multi-factor valuation engine. This is a faithful
port of the JavaScript engine used in the original dashboard, so every number
the Streamlit app shows matches the browser version.

Pipeline
--------
1. Role-relative percentiles — each metric ranked WITHIN the player's role group
   (a bowler's economy is judged against bowlers, not batters).
2. Performance Impact Score (PIS, 0-100) — a weighted blend of those percentiles,
   the blend itself depending on role.
3. Predicted (fair-market) value — PIS mapped through a calibrated convex price
   curve, then adjusted for an age/longevity factor and a market-heat multiplier.
4. Value Verdict — actual price vs predicted: Bargain / Fair / Premium.
5. Value-for-Money (Moneyball) Index — impact delivered per Rs crore.

Every weight in DEFAULT_SETTINGS is exposed to the user in the UI, so the same
engine can be re-tuned live for different scouting philosophies.
"""

from __future__ import annotations
import pandas as pd

DEFAULT_SETTINGS = {
    "rateVsVolume": 0.60,     # 0 = reward raw volume, 1 = reward rate (avg/SR/econ)
    "arBatVsBowl": 0.50,      # all-rounder mix: 0 = bowl-leaning, 1 = bat-leaning
    "experienceWeight": 0.20, # how much career longevity (matches) feeds PIS
    "youthPremium": 0.50,     # 0 = age-neutral, 1 = strong upside premium for youth
    "marketHeat": 1.00,       # global price multiplier (calibrates market level)
}

CURVE = {"base": 0.35, "k": 33.75, "gamma": 2.15}


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def percentile_rank(arr, v):
    """Share of values <= v expressed 0..100 (midpoint rule for ties)."""
    n = len(arr)
    if n == 0:
        return 50.0
    below = sum(1 for x in arr if x < v)
    equal = sum(1 for x in arr if x == v)
    return ((below + 0.5 * equal) / n) * 100.0


def build_pools(players):
    """Pre-compute percentile reference pools once per dataset."""
    batters = [p for p in players if p["runs"] > 0]
    bowlers = [p for p in players if p["wkts"] > 0]
    return {
        "runs": [p["runs"] for p in batters],
        "batAvg": [p["batAvg"] for p in batters],
        "batSR": [p["batSR"] for p in batters],
        "wkts": [p["wkts"] for p in bowlers],
        "econ": [p["econ"] for p in bowlers],
        "bowlSR": [p["bowlSR"] for p in bowlers],
        "mat": [p["mat"] for p in players],
    }


def batting_score(p, pools, s):
    if p["runs"] <= 0:
        return 0.0
    vol = percentile_rank(pools["runs"], p["runs"])
    avg = percentile_rank(pools["batAvg"], p["batAvg"])
    sr = percentile_rank(pools["batSR"], p["batSR"])
    rate = 0.5 * avg + 0.5 * sr
    return s["rateVsVolume"] * rate + (1 - s["rateVsVolume"]) * vol


def bowling_score(p, pools, s):
    if p["wkts"] <= 0:
        return 0.0
    vol = percentile_rank(pools["wkts"], p["wkts"])
    econ = 100 - percentile_rank(pools["econ"], p["econ"])     # lower better
    bsr = 100 - percentile_rank(pools["bowlSR"], p["bowlSR"])  # lower better
    rate = 0.5 * econ + 0.5 * bsr
    return s["rateVsVolume"] * rate + (1 - s["rateVsVolume"]) * vol


def compute_pis(p, pools, s):
    bat = batting_score(p, pools, s)
    bowl = bowling_score(p, pools, s)
    role = p["role"]
    if role == "BAT":
        core = bat
    elif role == "BOWL":
        core = bowl
    elif role == "WK":
        core = 0.92 * bat + 8           # keeping/utility floor
    elif role == "AR":
        core = s["arBatVsBowl"] * bat + (1 - s["arBatVsBowl"]) * bowl
    else:
        core = bat
    core = clamp(core, 0, 100)
    exp = percentile_rank(pools["mat"], p["mat"])
    return clamp((1 - s["experienceWeight"]) * core + s["experienceWeight"] * exp, 0, 100)


def youth_multiplier(age, s):
    if age <= 21:
        base = 1.18
    elif age <= 25:
        base = 1.10
    elif age <= 29:
        base = 1.00
    elif age <= 33:
        base = 0.92
    elif age <= 36:
        base = 0.84
    else:
        base = 0.74
    return 1 + (base - 1) * s["youthPremium"] * 2


def predict_value(p, pis, s):
    raw = CURVE["base"] + CURVE["k"] * ((pis / 100) ** CURVE["gamma"])
    return max(0.3, raw * youth_multiplier(p["age"], s) * s["marketHeat"])


def verdict(actual, predicted):
    ratio = actual / predicted if predicted > 0 else 1.0
    delta_pct = (actual - predicted) / predicted * 100 if predicted > 0 else 0.0
    if ratio < 0.8:
        label, tier = "Bargain", "good"
    elif ratio <= 1.25:
        label, tier = "Fair", "fair"
    else:
        label, tier = "Premium", "over"
    return ratio, delta_pct, label, tier


def analyze(players, settings=None):
    """Return a list of enriched player dicts under the given settings."""
    s = dict(DEFAULT_SETTINGS)
    if settings:
        s.update(settings)
    pools = build_pools(players)
    out = []
    for p in players:
        pis = compute_pis(p, pools, s)
        predicted = predict_value(p, pis, s)
        ratio, delta_pct, label, tier = verdict(p["price"], predicted)
        vfm = pis / p["price"] if p["price"] > 0 else 0.0
        row = dict(p)
        row.update({
            "pis": round(pis, 1),
            "predicted": round(predicted, 2),
            "vfm": round(vfm, 2),
            "verdict": label,
            "tier": tier,
            "deltaPct": round(delta_pct),
            "ratio": round(ratio, 2),
        })
        out.append(row)
    return out


def analyze_df(df: pd.DataFrame, settings=None) -> pd.DataFrame:
    """Convenience wrapper: enrich a players DataFrame and return a DataFrame."""
    players = df.to_dict("records")
    return pd.DataFrame(analyze(players, settings))
