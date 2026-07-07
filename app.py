"""
World Cup Match Predictor — Streamlit App
==========================================
Install:
    pip install streamlit numpy scipy pandas matplotlib seaborn plotly

Run:
    streamlit run app.py

Place elo_ratings.json in the same folder as app.py.
If no JSON is found, the app falls back to built-in default ratings.
"""

import json
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from scipy.stats import poisson
from collections import defaultdict
import streamlit as st

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="World Cup Predictor",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Bebas+Neue&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp { background-color: #0a0e1a; color: #e8eaf0; }

.hero {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
}
.hero-title {
    font-family: 'Bebas Neue', sans-serif;
    font-size: clamp(2.8rem, 6vw, 5rem);
    letter-spacing: 0.06em;
    color: #ffffff;
    line-height: 1;
    margin: 0;
}
.hero-sub {
    font-size: 0.9rem;
    color: #6b7280;
    margin-top: 0.5rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.card {
    background: #131929;
    border: 1px solid #1e2d4a;
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1rem;
}

.vs-badge {
    text-align: center;
    font-family: 'Bebas Neue', sans-serif;
    font-size: 2.5rem;
    color: #2d4a7a;
    line-height: 1;
    padding-top: 2.2rem;
}

.metric-box {
    background: #0f1825;
    border: 1px solid #1e2d4a;
    border-radius: 8px;
    padding: 1rem;
    text-align: center;
}
.metric-value {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 2rem;
    color: #4a9eff;
    line-height: 1;
}
.metric-label {
    font-size: 0.72rem;
    color: #6b7280;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 0.2rem;
}

.prob-win  { color: #4a9eff; }
.prob-draw { color: #8b8fa8; }
.prob-loss { color: #ff6b4a; }

.score-chip {
    display: inline-block;
    background: #131929;
    border: 1px solid #1e2d4a;
    border-radius: 8px;
    padding: 0.5rem 0.75rem;
    text-align: center;
    margin: 0.2rem;
    font-family: 'Bebas Neue', sans-serif;
    font-size: 1.3rem;
    color: #e8eaf0;
    min-width: 64px;
}
.score-chip.top {
    border-color: #4a9eff;
    color: #4a9eff;
    background: #0d1e38;
}
.score-prob {
    font-family: 'Inter', sans-serif;
    font-size: 0.7rem;
    color: #6b7280;
    display: block;
    margin-top: 0.1rem;
}

.section-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #4a6080;
    margin-bottom: 0.5rem;
    font-weight: 600;
}
.divider {
    border: none;
    border-top: 1px solid #1e2d4a;
    margin: 1.25rem 0;
}

.trophy-row {
    display: flex;
    align-items: center;
    padding: 0.4rem 0;
    border-bottom: 1px solid #1a2540;
}
.trophy-rank { width: 2rem; color: #4a6080; font-size: 0.85rem; }
.trophy-team { flex: 1; font-size: 0.9rem; }
.trophy-bar-wrap { width: 120px; background: #1a2540; border-radius: 4px; height: 6px; margin: 0 0.75rem; }
.trophy-bar { height: 6px; border-radius: 4px; background: #4a9eff; }
.trophy-pct { width: 3.5rem; text-align: right; font-size: 0.85rem; color: #4a9eff; font-weight: 500; }

/* Override Streamlit selectbox & button styles */
div[data-baseweb="select"] > div {
    background-color: #131929 !important;
    border-color: #1e2d4a !important;
    color: #e8eaf0 !important;
}
.stButton > button {
    background: linear-gradient(135deg, #1a4a8a, #2d6acc);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    font-size: 1rem;
    padding: 0.65rem 2rem;
    width: 100%;
    letter-spacing: 0.04em;
    transition: opacity 0.15s;
}
.stButton > button:hover { opacity: 0.88; }
.stTabs [data-baseweb="tab"] { color: #6b7280; }
.stTabs [aria-selected="true"] { color: #4a9eff !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #4a9eff !important; }
</style>
""", unsafe_allow_html=True)


# ── Load Elo ratings ──────────────────────────────────────────
@st.cache_data
def load_elo_ratings():
    if os.path.exists("elo_ratings.json"):
        with open("elo_ratings.json") as f:
            return json.load(f)
    # Fallback defaults
    return {
        "Argentina":2140,"France":2085,"England":2050,"Brazil":2040,
        "Spain":2035,"Portugal":2020,"Netherlands":2005,"Germany":1990,
        "Belgium":1975,"Italy":1960,"Croatia":1945,"Uruguay":1930,
        "Colombia":1915,"Morocco":1900,"USA":1885,"Mexico":1875,
        "Senegal":1865,"Japan":1855,"Denmark":1845,"Switzerland":1835,
        "Ecuador":1820,"Australia":1810,"South Korea":1800,"Ghana":1790,
        "Cameroon":1775,"Serbia":1770,"Poland":1765,"Tunisia":1755,
        "Canada":1745,"Costa Rica":1720,"Saudi Arabia":1700,"Iran":1695,
    }

elo_ratings = load_elo_ratings()
TEAMS = sorted(elo_ratings.keys())

BASE_GOALS     = 1.15
HOME_ADV_GOALS = 0.08

def elo_to_lambda(elo_a, elo_b, home=False):
    win_prob   = 1.0 / (1.0 + 10.0 ** (-(elo_a - elo_b) / 400.0))
    home_bonus = HOME_ADV_GOALS if home else 0.0
    return max(0.30, BASE_GOALS * win_prob * 2 + home_bonus)

def simulate_match(home, away, n=10_000, neutral=True, seed=None):
    rng   = np.random.default_rng(seed)
    lam_h = elo_to_lambda(elo_ratings[home], elo_ratings[away], home=not neutral)
    lam_a = elo_to_lambda(elo_ratings[away], elo_ratings[home], home=False)
    gh    = rng.poisson(lam_h, n)
    ga    = rng.poisson(lam_a, n)

    score_counts = defaultdict(int)
    for h, a in zip(gh.tolist(), ga.tolist()):
        score_counts[(h, a)] += 1

    return {
        "lam_h":      lam_h,
        "lam_a":      lam_a,
        "home_win":   float(np.sum(gh > ga) / n),
        "draw":       float(np.sum(gh == ga) / n),
        "away_win":   float(np.sum(gh < ga) / n),
        "scorelines": sorted(score_counts.items(), key=lambda x: x[1], reverse=True)[:12],
        "n":          n,
    }


# ── Hero ──────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <p class="hero-title">⚽ World Cup Predictor</p>
  <p class="hero-sub">Elo Ratings · Poisson Model · 10,000 Monte Carlo Simulations</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🎯  Match Predictor", "🏆  Tournament Simulator", "📊  Elo Leaderboard"])


# ══════════════════════════════════════════════════════════════
# TAB 1 — MATCH PREDICTOR
# ══════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="card">', unsafe_allow_html=True)

    col1, col_vs, col2 = st.columns([5, 1, 5])
    with col1:
        st.markdown('<p class="section-label">Home / Team A</p>', unsafe_allow_html=True)
        home_team = st.selectbox("Home team", TEAMS,
                                 index=TEAMS.index("Argentina"),
                                 key="home", label_visibility="collapsed")
        st.markdown(f'<p style="color:#4a6080;font-size:0.8rem;margin-top:0.25rem">Elo {elo_ratings[home_team]:.0f}</p>', unsafe_allow_html=True)

    with col_vs:
        st.markdown('<div class="vs-badge">VS</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<p class="section-label">Away / Team B</p>', unsafe_allow_html=True)
        away_team = st.selectbox("Away team", TEAMS,
                                 index=TEAMS.index("France"),
                                 key="away", label_visibility="collapsed")
        st.markdown(f'<p style="color:#4a6080;font-size:0.8rem;margin-top:0.25rem">Elo {elo_ratings[away_team]:.0f}</p>', unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    col_opt1, col_opt2, col_opt3 = st.columns(3)
    with col_opt1:
        neutral = st.toggle("Neutral venue", value=True)
    with col_opt2:
        n_sims = st.select_slider("Simulations", options=[1_000, 5_000, 10_000, 50_000], value=10_000)
    with col_opt3:
        seed = st.number_input("Random seed (0 = random)", min_value=0, max_value=9999, value=42)

    simulate_btn = st.button("⚡  Simulate Match", key="sim_match")
    st.markdown('</div>', unsafe_allow_html=True)

    if simulate_btn or "match_result" in st.session_state:
        if simulate_btn:
            if home_team == away_team:
                st.error("Please select two different teams.")
            else:
                with st.spinner("Running simulations…"):
                    st.session_state["match_result"] = simulate_match(
                        home_team, away_team, n=n_sims,
                        neutral=neutral, seed=seed if seed > 0 else None
                    )
                    st.session_state["match_home"] = home_team
                    st.session_state["match_away"] = away_team

        if "match_result" in st.session_state:
            r     = st.session_state["match_result"]
            h_lbl = st.session_state["match_home"]
            a_lbl = st.session_state["match_away"]

            # ── xG metrics ────────────────────────────────────
            m1, m2, m3 = st.columns(3)
            with m1:
                st.markdown(f'<div class="metric-box"><div class="metric-value">{r["lam_h"]:.2f}</div><div class="metric-label">{h_lbl} xG</div></div>', unsafe_allow_html=True)
            with m2:
                st.markdown(f'<div class="metric-box"><div class="metric-value" style="color:#8b8fa8">{r["n"]:,}</div><div class="metric-label">Simulations</div></div>', unsafe_allow_html=True)
            with m3:
                st.markdown(f'<div class="metric-box"><div class="metric-value" style="color:#ff6b4a">{r["lam_a"]:.2f}</div><div class="metric-label">{a_lbl} xG</div></div>', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Win/Draw/Loss bar chart ────────────────────────
            col_chart, col_scores = st.columns([3, 2])
            with col_chart:
                st.markdown('<p class="section-label">Win / Draw / Loss Probability</p>', unsafe_allow_html=True)
                fig = go.Figure()
                labels = [f"{h_lbl} win", "Draw", f"{a_lbl} win"]
                probs  = [r["home_win"], r["draw"], r["away_win"]]
                colors = ["#4a9eff", "#8b8fa8", "#ff6b4a"]
                for lbl, prob, color in zip(labels, probs, colors):
                    fig.add_trace(go.Bar(
                        x=[prob * 100], y=[lbl], orientation="h",
                        marker_color=color, name=lbl,
                        text=[f"{prob*100:.1f}%"], textposition="outside",
                        textfont=dict(color="white", size=13),
                    ))
                fig.update_layout(
                    plot_bgcolor="#0a0e1a", paper_bgcolor="#0a0e1a",
                    font=dict(color="#e8eaf0", size=12),
                    xaxis=dict(range=[0, 105], showgrid=False, showticklabels=False, zeroline=False),
                    yaxis=dict(showgrid=False),
                    showlegend=False, margin=dict(l=0, r=60, t=10, b=10),
                    height=180, bargap=0.35,
                )
                st.plotly_chart(fig, use_container_width=True)

                # ── Scoreline heatmap ──────────────────────────
                st.markdown('<p class="section-label" style="margin-top:1rem">Scoreline Probability Heatmap</p>', unsafe_allow_html=True)
                max_g = 6
                matrix = np.zeros((max_g+1, max_g+1))
                for (h, a), cnt in r["scorelines"]:
                    if h <= max_g and a <= max_g:
                        matrix[h][a] = cnt / r["n"] * 100
                # fill remaining cells analytically
                for h in range(max_g+1):
                    for a in range(max_g+1):
                        if matrix[h][a] == 0:
                            matrix[h][a] = poisson.pmf(h, r["lam_h"]) * poisson.pmf(a, r["lam_a"]) * 100

                fig2 = px.imshow(
                    matrix,
                    labels=dict(x=f"{a_lbl} goals", y=f"{h_lbl} goals", color="%"),
                    x=list(range(max_g+1)), y=list(range(max_g+1)),
                    color_continuous_scale="Blues",
                    text_auto=".1f",
                    aspect="auto",
                )
                fig2.update_layout(
                    plot_bgcolor="#0a0e1a", paper_bgcolor="#0a0e1a",
                    font=dict(color="#e8eaf0", size=11),
                    margin=dict(l=0, r=0, t=10, b=0), height=300,
                    coloraxis_colorbar=dict(tickfont=dict(color="#e8eaf0")),
                )
                fig2.update_traces(textfont=dict(size=10))
                st.plotly_chart(fig2, use_container_width=True)

            with col_scores:
                st.markdown('<p class="section-label">Most Likely Scorelines</p>', unsafe_allow_html=True)
                chips_html = ""
                for i, ((h, a), cnt) in enumerate(r["scorelines"][:9]):
                    pct  = cnt / r["n"] * 100
                    cls  = "score-chip top" if i == 0 else "score-chip"
                    chips_html += f'<div class="{cls}">{h}–{a}<span class="score-prob">{pct:.1f}%</span></div>'
                st.markdown(chips_html, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown('<p class="section-label">Key Stats</p>', unsafe_allow_html=True)
                elo_diff = elo_ratings[h_lbl] - elo_ratings[a_lbl]
                favour   = h_lbl if elo_diff > 0 else a_lbl
                st.markdown(f"""
                <div style="font-size:0.85rem;line-height:2;color:#8b8fa8">
                  <b style="color:#e8eaf0">{h_lbl}</b> Elo: {elo_ratings[h_lbl]:.0f}<br>
                  <b style="color:#e8eaf0">{a_lbl}</b> Elo: {elo_ratings[a_lbl]:.0f}<br>
                  Elo gap: <b style="color:#4a9eff">{abs(elo_diff):.0f}</b> pts favour {favour}<br>
                  Venue: <b style="color:#4a9eff">{'Neutral' if neutral else 'Home/Away'}</b>
                </div>
                """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# TAB 2 — TOURNAMENT SIMULATOR
# ══════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("Simulate the full World Cup bracket 10,000 times and see which team lifts the trophy most often.")

    GROUPS = {
        "A": ["Argentina","France","USA","Morocco"],
        "B": ["Brazil","England","Germany","Japan"],
        "C": ["Spain","Portugal","Netherlands","South Korea"],
        "D": ["Belgium","Croatia","Uruguay","Denmark"],
        "E": ["Italy","Mexico","Senegal","Ecuador"],
        "F": ["Colombia","Switzerland","Poland","Canada"],
        "G": ["Serbia","Ghana","Tunisia","Costa Rica"],
        "H": ["Australia","Cameroon","Saudi Arabia","Iran"],
    }

    n_tourn = st.select_slider("Tournament simulations", options=[1_000,5_000,10_000], value=5_000)
    run_tourn = st.button("🏆  Run Tournament Simulation", key="run_tourn")
    st.markdown('</div>', unsafe_allow_html=True)

    if run_tourn or "tourn_result" in st.session_state:
        if run_tourn:
            def _lam(a, b, home=False):
                wp = 1/(1+10**(-(elo_ratings[a]-elo_ratings[b])/400))
                return max(0.3, BASE_GOALS*wp*2 + (HOME_ADV_GOALS if home else 0))

            def _ko(ta, tb, rng):
                ga = int(rng.poisson(_lam(ta,tb))); gb = int(rng.poisson(_lam(tb,ta)))
                if ga != gb: return ta if ga>gb else tb
                p = 1/(1+10**(-(elo_ratings[ta]-elo_ratings[tb])/400))
                return ta if rng.random()<p else tb

            def _tournament(rng):
                pts={t:0 for g in GROUPS.values() for t in g}
                gd ={t:0 for t in pts}; gf={t:0 for t in pts}
                grp_rank={}
                for g,teams in GROUPS.items():
                    for i in range(len(teams)):
                        for j in range(i+1,len(teams)):
                            h,a=teams[i],teams[j]
                            gh=int(rng.poisson(_lam(h,a))); ga=int(rng.poisson(_lam(a,h)))
                            if gh>ga: pts[h]+=3
                            elif gh<ga: pts[a]+=3
                            else: pts[h]+=1;pts[a]+=1
                            gd[h]+=gh-ga;gd[a]+=ga-gh;gf[h]+=gh;gf[a]+=ga
                    grp_rank[g]=sorted(teams,key=lambda t:(pts[t],gd[t],gf[t],elo_ratings[t]),reverse=True)

                gn=list(GROUPS.keys())
                bracket=[]
                for i in range(0,len(gn),2):
                    g1,g2=gn[i],gn[i+1]
                    bracket+=[(grp_rank[g1][0],grp_rank[g2][1]),(grp_rank[g2][0],grp_rank[g1][1])]

                while len(bracket)>1:
                    bracket=[(bracket[i][0] if isinstance(bracket[i],tuple) else bracket[i],
                               bracket[i+1][0] if isinstance(bracket[i+1],tuple) else bracket[i+1])
                              for i in range(0,len(bracket),2)]
                    bracket=[(_ko(m[0],m[1],rng) if isinstance(m,tuple) else m) for m in bracket]
                    if all(isinstance(x,str) for x in bracket):
                        bracket=[(bracket[i],bracket[i+1]) for i in range(0,len(bracket),2)]

                if isinstance(bracket[0],tuple): return _ko(bracket[0][0],bracket[0][1],rng)
                return bracket[0]

            rng_t=np.random.default_rng(2026)
            win_counts=defaultdict(int)
            progress=st.progress(0,"Simulating tournaments…")
            for i in range(n_tourn):
                win_counts[_tournament(rng_t)]+=1
                if (i+1)%500==0: progress.progress((i+1)/n_tourn,f"{i+1:,}/{n_tourn:,} done")
            progress.empty()

            st.session_state["tourn_result"]=(
                pd.DataFrame(win_counts.items(),columns=["Team","Wins"])
                .sort_values("Wins",ascending=False).reset_index(drop=True)
                .assign(Probability=lambda d: d["Wins"]/n_tourn*100)
            )
            st.session_state["tourn_n"]=n_tourn

        if "tourn_result" in st.session_state:
            df_t = st.session_state["tourn_result"]
            n_t  = st.session_state["tourn_n"]

            col_tl, col_tr = st.columns([3,2])

            with col_tl:
                st.markdown(f'<p class="section-label">Championship win probability — {n_t:,} simulations</p>', unsafe_allow_html=True)
                fig3 = go.Figure(go.Bar(
                    x=df_t["Probability"][:16],
                    y=df_t["Team"][:16],
                    orientation="h",
                    marker=dict(
                        color=df_t["Probability"][:16],
                        colorscale=[[0,"#1a3a6a"],[1,"#4a9eff"]],
                        showscale=False,
                    ),
                    text=[f"{p:.1f}%" for p in df_t["Probability"][:16]],
                    textposition="outside",
                    textfont=dict(color="white",size=11),
                ))
                fig3.update_layout(
                    plot_bgcolor="#0a0e1a",paper_bgcolor="#0a0e1a",
                    font=dict(color="#e8eaf0",size=11),
                    xaxis=dict(range=[0,df_t["Probability"].max()*1.2],showgrid=False,showticklabels=False,zeroline=False),
                    yaxis=dict(showgrid=False,autorange="reversed"),
                    showlegend=False,margin=dict(l=0,r=60,t=10,b=10),height=520,
                )
                st.plotly_chart(fig3,use_container_width=True)

            with col_tr:
                st.markdown('<p class="section-label">Full rankings</p>', unsafe_allow_html=True)
                medals=["🥇","🥈","🥉"]
                for i,row in df_t.iterrows():
                    rank  = medals[i] if i<3 else f"{i+1}."
                    width = int(row["Probability"]/df_t["Probability"].max()*100)
                    st.markdown(f"""
                    <div class="trophy-row">
                      <span class="trophy-rank">{rank}</span>
                      <span class="trophy-team">{row['Team']}</span>
                      <div class="trophy-bar-wrap"><div class="trophy-bar" style="width:{width}%"></div></div>
                      <span class="trophy-pct">{row['Probability']:.1f}%</span>
                    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# TAB 3 — ELO LEADERBOARD
# ══════════════════════════════════════════════════════════════
with tab3:
    elo_df = (pd.DataFrame(elo_ratings.items(), columns=["Team","Elo"])
              .sort_values("Elo",ascending=False).reset_index(drop=True))
    elo_df.index += 1
    elo_df["Elo"] = elo_df["Elo"].round(1)

    col_lb1, col_lb2 = st.columns([3,2])

    with col_lb1:
        st.markdown('<p class="section-label">Team Elo ratings (all teams)</p>', unsafe_allow_html=True)
        fig4 = go.Figure(go.Bar(
            x=elo_df["Elo"][:20],
            y=elo_df["Team"][:20],
            orientation="h",
            marker=dict(
                color=elo_df["Elo"][:20],
                colorscale=[[0,"#1a3a6a"],[0.5,"#2d6acc"],[1,"#4a9eff"]],
                showscale=False,
            ),
            text=elo_df["Elo"][:20].astype(int).astype(str),
            textposition="outside",
            textfont=dict(color="white",size=11),
        ))
        fig4.update_layout(
            plot_bgcolor="#0a0e1a",paper_bgcolor="#0a0e1a",
            font=dict(color="#e8eaf0",size=11),
            xaxis=dict(range=[elo_df["Elo"].min()-50,elo_df["Elo"].max()+80],showgrid=False,showticklabels=False,zeroline=False),
            yaxis=dict(showgrid=False,autorange="reversed"),
            showlegend=False,margin=dict(l=0,r=60,t=10,b=10),height=520,
        )
        st.plotly_chart(fig4,use_container_width=True)

    with col_lb2:
        st.markdown('<p class="section-label">Full table</p>', unsafe_allow_html=True)
        st.dataframe(
            elo_df.rename(columns={"Team":"Team","Elo":"Elo Rating"}),
            use_container_width=True, height=520,
            hide_index=False,
        )
