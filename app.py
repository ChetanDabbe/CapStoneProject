"""
IPL Auction Intelligence Dashboard — Streamlit edition
======================================================
A decision-support tool for IPL franchise auction strategy, rebuilt in Streamlit.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

All analytics are identical to the original dashboard (see model.py). This build
adds a TEMPORAL ANALYSIS view built on a real IPL auction-history dataset
(data/ipl_auction_history.csv) and a SPATIAL Market Map.
"""

from __future__ import annotations
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from model import analyze, DEFAULT_SETTINGS, build_pools, percentile_rank

# --------------------------------------------------------------------------- #
#  CONSTANTS & METADATA                                                        #
# --------------------------------------------------------------------------- #
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

GOLD = "#FFC233"
CYAN = "#37D8FF"
GOOD = "#2FD49A"
OVER = "#FF5C7A"
INK = "#0A0E18"
PANEL = "#121A2C"
MUTED = "#94A0BC"

PURSE_CAP = 120.0       # Rs crore per franchise
SQUAD_MAX = 25
OVERSEAS_MAX = 8
IDEAL = {"BAT": 6, "BOWL": 6, "AR": 4, "WK": 2}
ROLE_NAME = {"BAT": "Batter", "BOWL": "Bowler", "AR": "All-rounder", "WK": "Keeper"}
TIER_COLOR = {"good": GOOD, "fair": GOLD, "over": OVER}
VERDICT_COLOR = {"Bargain": GOOD, "Fair": GOLD, "Premium": OVER}

# Franchise metadata: colour, remaining purse, home city, coordinates, region
TEAMS = {
    "MI":   {"name": "Mumbai Indians",              "color": "#1E6FBF", "purseLeft": 45.0,  "city": "Mumbai",    "lat": 18.94, "lon": 72.83, "region": "West"},
    "CSK":  {"name": "Chennai Super Kings",         "color": "#F9C218", "purseLeft": 55.0,  "city": "Chennai",   "lat": 13.08, "lon": 80.27, "region": "South"},
    "RCB":  {"name": "Royal Challengers Bengaluru", "color": "#D11D2E", "purseLeft": 83.0,  "city": "Bengaluru", "lat": 12.98, "lon": 77.60, "region": "South"},
    "KKR":  {"name": "Kolkata Knight Riders",       "color": "#7A3FA0", "purseLeft": 63.0,  "city": "Kolkata",   "lat": 22.57, "lon": 88.36, "region": "East"},
    "SRH":  {"name": "Sunrisers Hyderabad",         "color": "#F26522", "purseLeft": 45.0,  "city": "Hyderabad", "lat": 17.41, "lon": 78.49, "region": "South"},
    "RR":   {"name": "Rajasthan Royals",            "color": "#E0218A", "purseLeft": 41.0,  "city": "Jaipur",    "lat": 26.91, "lon": 75.79, "region": "North"},
    "DC":   {"name": "Delhi Capitals",              "color": "#2C5FCE", "purseLeft": 73.0,  "city": "Delhi",     "lat": 28.64, "lon": 77.22, "region": "North"},
    "PBKS": {"name": "Punjab Kings",                "color": "#D71920", "purseLeft": 110.5, "city": "Mohali",    "lat": 30.69, "lon": 76.74, "region": "North"},
    "GT":   {"name": "Gujarat Titans",              "color": "#2E3A59", "purseLeft": 69.0,  "city": "Ahmedabad", "lat": 23.03, "lon": 72.58, "region": "West"},
    "LSG":  {"name": "Lucknow Super Giants",        "color": "#1AA3A8", "purseLeft": 69.0,  "city": "Lucknow",   "lat": 26.85, "lon": 80.95, "region": "North"},
}
TEAM_COLOR = {k: v["color"] for k, v in TEAMS.items()}

# --------------------------------------------------------------------------- #
#  PAGE CONFIG & STYLING                                                        #
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="IPL Auction Intelligence",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(f"""
<style>
  .stApp {{ background: {INK}; }}
  section[data-testid="stSidebar"] {{ background: #0C1322; border-right: 1px solid #1c2740; }}
  h1, h2, h3, h4 {{ color: #EEF2F8; font-family: 'Segoe UI', sans-serif; }}
  .eyebrow {{ color: {GOLD}; font-weight:700; letter-spacing:.14em; text-transform:uppercase;
             font-size:.72rem; margin-bottom:.1rem; }}
  .lead {{ color:{MUTED}; font-size:.95rem; margin-bottom:1rem; }}
  .card {{ background:{PANEL}; border:1px solid #26314f; border-radius:14px;
           padding:16px 18px; margin-bottom:8px; }}
  .kpi-val {{ font-size:1.7rem; font-weight:800; color:#EEF2F8; font-family:'Consolas',monospace; }}
  .kpi-lab {{ color:{MUTED}; font-size:.74rem; text-transform:uppercase; letter-spacing:.08em; }}
  .kpi-note {{ color:{MUTED}; font-size:.78rem; margin-top:2px; }}
  .pill {{ display:inline-block; padding:2px 10px; border-radius:999px; font-size:.72rem;
           font-weight:700; }}
  [data-testid="stMetricValue"] {{ font-family:'Consolas',monospace; }}
  .stTabs [data-baseweb="tab-list"] {{ gap: 4px; }}
</style>
""", unsafe_allow_html=True)


def eyebrow(tag, title, lead):
    st.markdown(f'<div class="eyebrow">{tag}</div>', unsafe_allow_html=True)
    st.markdown(f"## {title}")
    st.markdown(f'<div class="lead">{lead}</div>', unsafe_allow_html=True)


def crp(v):
    return f"₹{v:.1f}cr"


# --------------------------------------------------------------------------- #
#  DATA LOADING                                                                #
# --------------------------------------------------------------------------- #
@st.cache_data
def load_players():
    df = pd.read_csv(os.path.join(DATA_DIR, "ipl_players_2025.csv"))
    df["overseas"] = df["overseas"].astype(str).str.lower().isin(["true", "1", "yes"])
    return df


@st.cache_data
def load_history():
    return pd.read_csv(os.path.join(DATA_DIR, "ipl_auction_history.csv"))


def get_settings():
    """Five live model controls in the sidebar (the 'Tune Model' drawer)."""
    st.sidebar.markdown("### ⚙️ Tune Model")
    st.sidebar.caption("Re-weight the valuation engine. Every number updates live.")
    if st.sidebar.button("↺ Reset to defaults"):
        for k in ["rateVsVolume", "arBatVsBowl", "experienceWeight", "youthPremium", "marketHeat"]:
            st.session_state.pop(k, None)
        st.rerun()
    s = {}
    s["rateVsVolume"] = st.sidebar.slider(
        "Rate vs Volume", 0.0, 1.0, DEFAULT_SETTINGS["rateVsVolume"], 0.05, key="rateVsVolume",
        help="Batters: 0 rewards raw run/wicket volume, 1 rewards rate (average, strike-rate).")
    s["arBatVsBowl"] = st.sidebar.slider(
        "All-rounder Bat ↔ Bowl", 0.0, 1.0, DEFAULT_SETTINGS["arBatVsBowl"], 0.05, key="arBatVsBowl",
        help="All-rounders: 0 weights bowling, 1 weights batting.")
    s["experienceWeight"] = st.sidebar.slider(
        "Experience weight", 0.0, 1.0, DEFAULT_SETTINGS["experienceWeight"], 0.05, key="experienceWeight",
        help="How much career matches lift a player's impact score.")
    s["youthPremium"] = st.sidebar.slider(
        "Youth premium", 0.0, 1.0, DEFAULT_SETTINGS["youthPremium"], 0.05, key="youthPremium",
        help="How much extra fair value younger players carry.")
    s["marketHeat"] = st.sidebar.slider(
        "Market heat", 0.6, 1.4, DEFAULT_SETTINGS["marketHeat"], 0.05, key="marketHeat",
        help="Global inflation dial on all fair-value estimates.")
    return s


# --------------------------------------------------------------------------- #
#  VIEW 1 — AUCTION PULSE                                                       #
# --------------------------------------------------------------------------- #
def view_pulse(df):
    eyebrow("Market overview", "Auction Pulse",
            "The shape of the 2025 mega-auction at a glance — who spent, where the money went, "
            "and the model's smartest buy and steepest overpay.")

    total = df["price"].sum()
    sold = len(df)
    avg = df["price"].mean()
    costliest = df.loc[df["price"].idxmax()]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total committed", crp(total))
    c2.metric("Players in dataset", f"{sold}")
    c3.metric("Average price", crp(avg))
    c4.metric("Costliest", f"{costliest['name']}", crp(costliest["price"]))

    st.write("")
    left, right = st.columns([3, 2])

    with left:
        st.markdown("##### Spend by franchise")
        spend = df.groupby("team")["price"].sum().sort_values(ascending=False).reset_index()
        fig = px.bar(spend, x="team", y="price", color="team",
                     color_discrete_map=TEAM_COLOR)
        fig.update_layout(showlegend=False, height=330, template="plotly_dark",
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          margin=dict(l=10, r=10, t=10, b=10),
                          yaxis_title="₹ crore", xaxis_title="")
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("##### Spend by role")
        rspend = df.groupby("role")["price"].sum().reset_index()
        rspend["role"] = rspend["role"].map(ROLE_NAME)
        fig = px.pie(rspend, names="role", values="price", hole=0.55,
                     color_discrete_sequence=[GOLD, CYAN, GOOD, OVER])
        fig.update_layout(height=330, template="plotly_dark",
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          margin=dict(l=10, r=10, t=10, b=10),
                          legend=dict(orientation="h", y=-0.1))
        st.plotly_chart(fig, use_container_width=True)

    st.write("")
    sv, sp = st.columns(2)
    bargains = df[df["verdict"] == "Bargain"].sort_values("vfm", ascending=False)
    premiums = df.sort_values("deltaPct", ascending=False)
    with sv:
        if len(bargains):
            b = bargains.iloc[0]
            st.markdown(f"""<div class="card">
                <div class="eyebrow" style="color:{GOOD}">Smartest value</div>
                <div style="font-size:1.2rem;font-weight:800;color:#EEF2F8">{b['name']}</div>
                <div class="kpi-note">{TEAMS[b['team']]['name']} · {ROLE_NAME[b['role']]}</div>
                <div style="margin-top:6px">Paid <b>{crp(b['price'])}</b> · fair value
                <b>{crp(b['predicted'])}</b> · impact <b>{b['pis']:.0f}</b></div>
                </div>""", unsafe_allow_html=True)
    with sp:
        if len(premiums):
            p = premiums.iloc[0]
            st.markdown(f"""<div class="card">
                <div class="eyebrow" style="color:{OVER}">Steepest premium</div>
                <div style="font-size:1.2rem;font-weight:800;color:#EEF2F8">{p['name']}</div>
                <div class="kpi-note">{TEAMS[p['team']]['name']} · {ROLE_NAME[p['role']]}</div>
                <div style="margin-top:6px">Paid <b>{crp(p['price'])}</b> · fair value
                <b>{crp(p['predicted'])}</b> · <b>+{p['deltaPct']:.0f}%</b> over model</div>
                </div>""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
#  VIEW 2 — PLAYER SCOUT                                                        #
# --------------------------------------------------------------------------- #
def view_scout(df):
    eyebrow("Find players", "Player Scout",
            "Search, filter and rank every player. Sort by value-for-money to surface the "
            "smartest signings still on the board.")

    f1, f2, f3, f4 = st.columns(4)
    q = f1.text_input("Search name", "")
    role = f2.selectbox("Role", ["All"] + list(ROLE_NAME.keys()),
                        format_func=lambda r: ROLE_NAME.get(r, r))
    verd = f3.selectbox("Verdict", ["All", "Bargain", "Fair", "Premium"])
    team = f4.selectbox("Team", ["All"] + list(TEAMS.keys()))
    os_only = st.checkbox("Overseas only", False)

    view = df.copy()
    if q:
        view = view[view["name"].str.contains(q, case=False, na=False)]
    if role != "All":
        view = view[view["role"] == role]
    if verd != "All":
        view = view[view["verdict"] == verd]
    if team != "All":
        view = view[view["team"] == team]
    if os_only:
        view = view[view["overseas"]]

    view = view.sort_values("vfm", ascending=False)
    show = view[["name", "team", "role", "country", "age", "price",
                 "predicted", "pis", "vfm", "verdict"]].copy()
    show.columns = ["Player", "Team", "Role", "Country", "Age", "Price ₹cr",
                    "Fair ₹cr", "Impact", "Value/₹", "Verdict"]
    st.caption(f"{len(show)} players")
    st.dataframe(show, use_container_width=True, hide_index=True, height=520)


# --------------------------------------------------------------------------- #
#  VIEW 3 — VALUE MAP                                                           #
# --------------------------------------------------------------------------- #
def view_valuemap(df):
    eyebrow("Signature analysis", "Value Map",
            "Every player plotted by price paid against the model's fair value. The diagonal is a "
            "perfectly fair deal — below it is a bargain, above it a premium. Bubble size = impact.")

    mx = max(df["price"].max(), df["predicted"].max()) * 1.05
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, mx], y=[0, mx], mode="lines",
                             line=dict(color=GOLD, dash="dash", width=1),
                             name="Fair price", hoverinfo="skip"))
    for tier, label in [("good", "Bargain"), ("fair", "Fair"), ("over", "Premium")]:
        sub = df[df["tier"] == tier]
        fig.add_trace(go.Scatter(
            x=sub["predicted"], y=sub["price"], mode="markers", name=label,
            marker=dict(size=4 + sub["pis"] / 100 * 18, color=TIER_COLOR[tier],
                        opacity=0.82, line=dict(width=0.5, color=INK)),
            text=sub["name"],
            customdata=sub[["price", "predicted", "pis", "verdict"]],
            hovertemplate="<b>%{text}</b><br>Paid ₹%{customdata[0]}cr<br>"
                          "Fair ₹%{customdata[1]}cr<br>Impact %{customdata[2]}<br>"
                          "%{customdata[3]}<extra></extra>"))
    fig.update_layout(height=560, template="plotly_dark",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      xaxis_title="Model fair value (₹ crore)",
                      yaxis_title="Price paid (₹ crore)",
                      margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=1.02))
    st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------------------------------- #
#  VIEW 4 — COMPARE                                                             #
# --------------------------------------------------------------------------- #
def _norm(series, value, invert=False):
    pr = percentile_rank(list(series), value)
    return 100 - pr if invert else pr


def view_compare(df):
    eyebrow("Head to head", "Compare",
            "Pick up to four players and read their profiles on seven normalised axes. "
            "A bigger footprint means a more complete player.")

    names = st.multiselect("Players (max 4)", df["name"].tolist(),
                           default=df.sort_values("pis", ascending=False)["name"].head(2).tolist(),
                           max_selections=4)
    if not names:
        st.info("Select players to compare.")
        return

    pool = df
    runs, sr, wk, mat = pool["runs"], pool["batSR"], pool["wkts"], pool["mat"]
    econ = pool[pool["econ"] > 0]["econ"]
    vfm = pool["vfm"]
    axes = ["Impact", "Batting", "Strike rate", "Wickets", "Economy", "Experience", "Value"]

    palette = [GOLD, CYAN, GOOD, OVER]
    fig = go.Figure()
    table_rows = []
    for i, nm in enumerate(names):
        p = df[df["name"] == nm].iloc[0]
        vals = [
            p["pis"],
            _norm(runs, p["runs"]),
            _norm(sr, p["batSR"]),
            _norm(wk, p["wkts"]),
            _norm(econ, p["econ"], invert=True) if p["econ"] > 0 else 0,
            _norm(mat, p["mat"]),
            _norm(vfm, p["vfm"]),
        ]
        fig.add_trace(go.Scatterpolar(
            r=vals + [vals[0]], theta=axes + [axes[0]], fill="toself", name=nm,
            line=dict(color=palette[i % 4])))
        table_rows.append({"Player": nm, "Team": p["team"], "Role": ROLE_NAME[p["role"]],
                           "Price ₹cr": p["price"], "Fair ₹cr": p["predicted"],
                           "Impact": p["pis"], "Verdict": p["verdict"]})

    fig.update_layout(height=480, template="plotly_dark",
                      paper_bgcolor="rgba(0,0,0,0)",
                      polar=dict(bgcolor="rgba(255,255,255,0.02)",
                                 radialaxis=dict(visible=True, range=[0, 100])),
                      margin=dict(l=30, r=30, t=30, b=30),
                      legend=dict(orientation="h", y=-0.08))
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)


# --------------------------------------------------------------------------- #
#  VIEW 5 — SQUAD BUILDER                                                       #
# --------------------------------------------------------------------------- #
def view_squad(df):
    eyebrow("Auction simulator", "Squad Builder",
            "Assemble a squad under the real IPL rules: a ₹120cr purse, 25 players, "
            "and 8 overseas max. Use Smart Fill to let the model close your gaps with the best value.")

    if "squad" not in st.session_state:
        st.session_state.squad = []
    if "squad_nonce" not in st.session_state:
        st.session_state.squad_nonce = 0

    cset, cact = st.columns([3, 1])
    with cset:
        seed_team = st.selectbox("Load a franchise's retained core (optional)",
                                 ["— none —"] + list(TEAMS.keys()))
    with cact:
        st.write("")
        st.write("")
        if st.button("Load core"):
            if seed_team != "— none —":
                st.session_state.squad = df[(df["team"] == seed_team) &
                    (df["status"].isin(["Retained", "RTM"]))]["name"].tolist()
                st.session_state.squad_nonce += 1
                st.rerun()

    chosen = st.multiselect("Squad", df["name"].tolist(),
                            default=st.session_state.squad,
                            key=f"squad_ms_{st.session_state.squad_nonce}")
    st.session_state.squad = chosen   # capture manual edits (plain key, safe to set)

    sq = df[df["name"].isin(chosen)]
    spent = sq["price"].sum()
    overseas = int(sq["overseas"].sum())
    size = len(sq)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Spent", crp(spent), help="of ₹120cr purse")
    m1.progress(min(spent / PURSE_CAP, 1.0))
    m2.metric("Purse left", crp(PURSE_CAP - spent))
    m3.metric("Squad size", f"{size}/{SQUAD_MAX}")
    m4.metric("Overseas", f"{overseas}/{OVERSEAS_MAX}")

    if spent > PURSE_CAP:
        st.error("Over the ₹120cr purse.")
    if overseas > OVERSEAS_MAX:
        st.error("More than 8 overseas players.")
    if size > SQUAD_MAX:
        st.error("More than 25 players.")

    # role balance
    st.markdown("##### Role balance vs ideal template")
    cnt = sq["role"].value_counts().to_dict()
    cols = st.columns(4)
    for i, (r, need) in enumerate(IDEAL.items()):
        have = cnt.get(r, 0)
        ok = have >= need
        cols[i].metric(ROLE_NAME[r], f"{have}/{need}",
                       delta=("balanced" if ok else f"need {need - have}"),
                       delta_color=("off" if ok else "inverse"))

    # smart fill
    if st.button("⚡ Smart Fill — best value to close gaps"):
        squad = list(st.session_state.squad)
        roles = {n: df[df["name"] == n].iloc[0]["role"] for n in squad}
        cur = df[df["name"].isin(squad)]
        spent_s = cur["price"].sum()
        os_s = int(cur["overseas"].sum())
        avail = df[~df["name"].isin(squad)].sort_values("vfm", ascending=False)
        for _, cand in avail.iterrows():
            if len(squad) >= 22:
                break
            r = cand["role"]
            have = sum(1 for rr in roles.values() if rr == r)
            if have >= IDEAL[r]:
                continue
            if spent_s + cand["price"] > PURSE_CAP:
                continue
            if cand["overseas"] and os_s + 1 > OVERSEAS_MAX:
                continue
            squad.append(cand["name"])
            roles[cand["name"]] = r
            spent_s += cand["price"]
            os_s += int(bool(cand["overseas"]))
        st.session_state.squad = squad
        st.session_state.squad_nonce += 1
        st.rerun()


# --------------------------------------------------------------------------- #
#  VIEW 6 — TEAM NEEDS                                                          #
# --------------------------------------------------------------------------- #
def view_needs(df):
    eyebrow("Squad planning", "Team Needs",
            "Each franchise's retained core measured against a balanced template, with remaining "
            "purse and the role they most need to reinforce — the starting point for any auction plan.")

    cols = st.columns(2)
    for i, t in enumerate(TEAMS.keys()):
        core = df[(df["team"] == t) & (df["status"].isin(["Retained", "RTM"]))]
        cnt = core["role"].value_counts().to_dict()
        gap_role, gap_size = None, -1
        for r, need in IDEAL.items():
            g = need - cnt.get(r, 0)
            if g > gap_size:
                gap_size, gap_role = g, r
        bars = ""
        for r, need in IDEAL.items():
            have = cnt.get(r, 0)
            frac = min(have / need, 1.0) * 100
            col = {"BAT": GOLD, "WK": OVER, "AR": GOOD, "BOWL": CYAN}[r]
            bars += (f'<div style="display:flex;align-items:center;gap:8px;margin:3px 0">'
                     f'<span style="width:74px;color:{MUTED};font-size:.78rem">{ROLE_NAME[r]}</span>'
                     f'<span style="flex:1;height:7px;background:#19233E;border-radius:4px;overflow:hidden">'
                     f'<i style="display:block;height:100%;width:{frac}%;background:{col}"></i></span>'
                     f'<span style="color:{MUTED};font-size:.78rem">{have}/{need}</span></div>')
        need_txt = (f'<b style="color:{OVER}">{ROLE_NAME[gap_role]} (+{gap_size})</b>'
                    if gap_size > 0 else f'<b style="color:{GOOD}">Core well balanced</b>')
        cols[i % 2].markdown(f"""<div class="card">
            <div style="display:flex;align-items:center;gap:8px">
              <span style="width:12px;height:12px;border-radius:3px;background:{TEAMS[t]['color']}"></span>
              <b style="font-size:1.05rem">{t}</b>
              <span style="margin-left:auto;color:{GOLD};font-weight:700">{crp(TEAMS[t]['purseLeft'])} left</span>
            </div>
            <div class="kpi-note">{TEAMS[t]['name']} · {len(core)} retained ·
              {int(core['overseas'].sum())} overseas</div>
            <div style="margin-top:8px">{bars}</div>
            <div style="margin-top:8px;font-size:.85rem"><span style="color:{MUTED}">Priority need:</span>
              {need_txt}</div>
            </div>""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
#  VIEW 7 — MARKET MAP (spatial)                                               #
# --------------------------------------------------------------------------- #
def view_map(df):
    eyebrow("Spatial analysis", "Market Map",
            "Where the money sits on the map. Each franchise is plotted at its home city and "
            "aggregated into India's four cricketing regions — turning the auction into geography.")

    metric = st.radio("Bubble size", ["Squad outlay", "Avg impact", "Purse remaining"],
                      horizontal=True)

    rows = []
    for t, meta in TEAMS.items():
        ps = df[df["team"] == t]
        rows.append({
            "team": t, "name": meta["name"], "city": meta["city"],
            "lat": meta["lat"], "lon": meta["lon"], "region": meta["region"],
            "spend": ps["price"].sum(), "impact": ps["pis"].mean(),
            "overseas": int(ps["overseas"].sum()), "n": len(ps),
            "purse": meta["purseLeft"],
        })
    mdf = pd.DataFrame(rows)
    key = {"Squad outlay": "spend", "Avg impact": "impact", "Purse remaining": "purse"}[metric]

    left, right = st.columns([3, 2])
    with left:
        fig = go.Figure(go.Scattergeo(
            lon=mdf["lon"], lat=mdf["lat"], text=mdf["team"],
            mode="markers+text", textposition="top center",
            textfont=dict(color="#EEF2F8", size=11),
            marker=dict(
                size=mdf[key], sizemode="area",
                sizeref=2.0 * mdf[key].max() / (38.0 ** 2), sizemin=6,
                color=[TEAM_COLOR[t] for t in mdf["team"]],
                line=dict(width=1, color=INK), opacity=0.9),
            customdata=mdf[["name", "city", "region", "spend", "impact", "overseas", "n", "purse"]],
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]} · %{customdata[2]}<br>"
                          "Squad outlay ₹%{customdata[3]:.1f}cr<br>"
                          "Avg impact %{customdata[4]:.0f}<br>"
                          "Overseas %{customdata[5]}/%{customdata[6]}<br>"
                          "Purse left ₹%{customdata[7]:.1f}cr<extra></extra>"))
        fig.update_layout(
            height=520, margin=dict(l=0, r=0, t=0, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            geo=dict(scope="asia", showcountries=True, countrycolor="#2a3550",
                     landcolor="#101728", oceancolor=INK, showocean=True,
                     bgcolor="rgba(0,0,0,0)", lataxis=dict(range=[6, 36]),
                     lonaxis=dict(range=[67, 92]), showframe=False))
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("##### Regional breakdown")
        reg = mdf.groupby("region").agg(spend=("spend", "sum"), overseas=("overseas", "sum"),
                                        teams=("team", "count")).reset_index()
        reg = reg.sort_values("spend", ascending=False)
        total = reg["spend"].sum()
        regcol = {"North": CYAN, "South": GOLD, "West": GOOD, "East": OVER}
        for _, r in reg.iterrows():
            share = r["spend"] / total * 100
            st.markdown(f"""<div style="margin-bottom:12px">
                <div style="display:flex;gap:8px;align-items:center">
                  <span style="width:10px;height:10px;border-radius:2px;background:{regcol[r['region']]}"></span>
                  <b>{r['region']}</b>
                  <span style="margin-left:auto;font-weight:800">{crp(r['spend'])}</span>
                </div>
                <div style="height:7px;background:#19233E;border-radius:4px;overflow:hidden;margin-top:4px">
                  <i style="display:block;height:100%;width:{share}%;background:{regcol[r['region']]}"></i>
                </div>
                <div style="color:{MUTED};font-size:.76rem;margin-top:3px">
                  {share:.0f}% of spend · {int(r['teams'])} teams · {int(r['overseas'])} overseas</div>
                </div>""", unsafe_allow_html=True)
        top = reg.iloc[0]
        st.caption(f"{top['region']} committed the most at {crp(top['spend'])} "
                   f"— {top['spend']/total*100:.0f}% of all money on the board.")
    st.caption("Map uses real franchise home-city coordinates on a geographic projection of India.")


# --------------------------------------------------------------------------- #
#  VIEW 8 — TEMPORAL TRENDS (new, real historical data)                        #
# --------------------------------------------------------------------------- #
def view_temporal(df, hist):
    eyebrow("Temporal analysis", "Auction Trends Over Time",
            "Eighteen seasons of the IPL auction in one place. How the record price has escalated, "
            "how the purse has grown, and how the current dataset sits at the end of that timeline. "
            "Built on a real auction-history dataset (2008–2026).")

    mega = hist[hist["auction_type"] == "Mega"]

    # --- record price over time ---
    st.markdown("##### Most expensive buy, every season (₹ crore)")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hist["year"], y=hist["costliest_price_cr"], mode="lines+markers",
        line=dict(color=CYAN, width=2),
        marker=dict(size=9, color=[GOLD if t == "Mega" else CYAN for t in hist["auction_type"]],
                    line=dict(width=1, color=INK)),
        text=hist["costliest_player"], customdata=hist[["costliest_team", "auction_type"]],
        hovertemplate="<b>%{x}</b> · %{customdata[1]} auction<br>%{text} "
                      "(%{customdata[0]})<br>₹%{y}cr<extra></extra>", name="Costliest"))
    # mark mega-auction years
    fig.add_trace(go.Scatter(
        x=mega["year"], y=mega["costliest_price_cr"], mode="markers",
        marker=dict(size=16, color="rgba(255,194,51,0.0)",
                    line=dict(width=2, color=GOLD)),
        name="Mega auction", hoverinfo="skip"))
    fig.update_layout(height=380, template="plotly_dark",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="", yaxis_title="₹ crore",
                      legend=dict(orientation="h", y=1.05))
    fig.add_annotation(x=2025, y=27, text="Pant ₹27cr", showarrow=True, arrowcolor=GOLD,
                       font=dict(color=GOLD), ax=-30, ay=-30)
    fig.add_annotation(x=2008, y=9.5, text="Dhoni ₹9.5cr", showarrow=True, arrowcolor=MUTED,
                       font=dict(color=MUTED), ax=20, ay=-30)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Gold rings mark the six mega-auctions (2008, 2011, 2014, 2018, 2022, 2025). "
               "Pre-2014 figures are INR-equivalents of USD-era bids and are approximate.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Auction purse per franchise (₹ crore)")
        ph = hist.dropna(subset=["auction_purse_cr"])
        fig2 = px.bar(ph, x="year", y="auction_purse_cr",
                      color_discrete_sequence=[GOLD])
        fig2.update_layout(height=300, template="plotly_dark",
                           paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           margin=dict(l=10, r=10, t=10, b=10),
                           xaxis_title="", yaxis_title="₹ crore")
        st.plotly_chart(fig2, use_container_width=True)
        st.caption("Purse rose from ₹90cr (2022) to a record ₹120cr for the 2025 mega-auction.")

    with c2:
        st.markdown("##### Titles won (2008–2025)")
        champs = hist.dropna(subset=["champion"])
        champs = champs[champs["champion"].astype(str).str.strip() != ""]
        tc = champs["champion"].value_counts().reset_index()
        tc.columns = ["team", "titles"]
        fig3 = px.bar(tc, x="titles", y="team", orientation="h",
                      color="team", color_discrete_map=TEAM_COLOR)
        fig3.update_layout(height=300, template="plotly_dark", showlegend=False,
                           paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           margin=dict(l=10, r=10, t=10, b=10),
                           xaxis_title="titles", yaxis_title="",
                           yaxis=dict(categoryorder="total ascending"))
        st.plotly_chart(fig3, use_container_width=True)
        st.caption("RCB won their maiden title in 2025; the 2026 champion is not yet in the dataset.")

    # --- link temporal to current dataset ---
    st.markdown("##### How 2025's headline buys sit in this dataset")
    record_names = ["Rishabh Pant", "Shreyas Iyer", "Venkatesh Iyer"]
    link = df[df["name"].isin(record_names)][["name", "team", "price", "predicted", "pis", "verdict"]]
    if len(link):
        link = link.copy()
        link.columns = ["Player", "Team", "Price ₹cr", "Fair ₹cr", "Impact", "Verdict"]
        st.dataframe(link, use_container_width=True, hide_index=True)
    st.caption("The 2025 record (Pant, ₹27cr) caps an 18-year climb. The valuation model flags how "
               "much of that top-end spend the on-field data actually supports.")

    with st.expander("View the full auction-history dataset"):
        st.dataframe(hist, use_container_width=True, hide_index=True)


# --------------------------------------------------------------------------- #
#  MAIN                                                                         #
# --------------------------------------------------------------------------- #
def main():
    players = load_players()
    hist = load_history()

    st.sidebar.title("🏏 IPL Auction Intelligence")
    st.sidebar.caption("Sports & Performance Analytics")
    page = st.sidebar.radio("View", [
        "Auction Pulse", "Player Scout", "Value Map", "Market Map",
        "Auction Trends (Temporal)", "Compare", "Squad Builder", "Team Needs",
    ])
    st.sidebar.divider()
    settings = get_settings()

    # enrich under current settings
    df = pd.DataFrame(analyze(players.to_dict("records"), settings))

    if page == "Auction Pulse":
        view_pulse(df)
    elif page == "Player Scout":
        view_scout(df)
    elif page == "Value Map":
        view_valuemap(df)
    elif page == "Market Map":
        view_map(df)
    elif page == "Auction Trends (Temporal)":
        view_temporal(df, hist)
    elif page == "Compare":
        view_compare(df)
    elif page == "Squad Builder":
        view_squad(df)
    elif page == "Team Needs":
        view_needs(df)

    st.sidebar.divider()
    st.sidebar.caption("Prices: real IPL 2025 auction. Career stats: realistic approximations. "
                       "Temporal data: real 2008–2026 auction history.")


if __name__ == "__main__":
    main()
