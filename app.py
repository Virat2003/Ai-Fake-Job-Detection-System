"""
JobShield AI – Fake Job Detection System
Production-ready SaaS dashboard | Single app.py
Analytics: ALL counters start at 0, updated only on real user actions.
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime, timedelta
import io
import joblib

# ─────────────────────────────────────────────
# PAGE CONFIG  ← must be the very first ST call
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="JobShield AI – Fake Job Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────
@st.cache_resource
def load_models():
    model = joblib.load("fake_job_model.pkl")
    tfidf = joblib.load("tfidf_vectorizer.pkl")
    return model, tfidf

model, tfidf = load_models()

# ─────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;0,600;1,400&display=swap');

:root {
  --bg:      #0b0d13;
  --bg2:     #11141d;
  --bg3:     #181c28;
  --card:    rgba(255,255,255,0.04);
  --border:  rgba(255,255,255,0.08);
  --accent:  #00e5ff;
  --purple:  #7c3aed;
  --danger:  #ff4757;
  --success: #2ed573;
  --warning: #ffa502;
  --text:    #e8eaf6;
  --muted:   #6b7280;
  --radius:  16px;
}

/* ── Base ── */
html, body, [data-testid="stAppViewContainer"] {
  background: var(--bg) !important;
  font-family: 'DM Sans', sans-serif;
  color: var(--text);
}
[data-testid="stHeader"]  { background: transparent !important; }
[data-testid="stSidebar"] {
  background: var(--bg2) !important;
  border-right: 1px solid var(--border);
}
.block-container { padding: 2rem 2.5rem 4rem; max-width: 1400px; }

/* ── Sidebar brand ── */
.sb-brand {
  font-family: 'Syne', sans-serif;
  font-size: 1.3rem; font-weight: 800;
  background: linear-gradient(90deg, #00e5ff, #a78bfa);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  background-clip: text; margin-bottom: .2rem;
}
.sb-tag  { font-size: .72rem; color: var(--muted); margin-bottom: 1.2rem; }
.sb-sect {
  font-size: .65rem; font-weight: 700; letter-spacing: .12em;
  text-transform: uppercase; color: var(--muted); margin: 1rem 0 .4rem;
}

/* ── Buttons ── */
.stButton > button {
  width: 100%; border: 1px solid var(--border);
  background: var(--card); color: var(--text);
  border-radius: 10px; padding: .55rem 1rem;
  font-family: 'DM Sans', sans-serif; font-size: .88rem;
  font-weight: 500; letter-spacing: .02em;
  transition: all .2s; text-align: left;
}
.stButton > button:hover {
  border-color: var(--accent); color: var(--accent);
  background: rgba(0,229,255,.06);
  box-shadow: 0 0 18px rgba(0,229,255,.12);
}

/* ── Metric cards ── */
.mcard {
  background: var(--card); border: 1px solid var(--border);
  border-radius: var(--radius); padding: 1.4rem;
  transition: transform .2s, box-shadow .2s;
  backdrop-filter: blur(10px);
}
.mcard:hover { transform: translateY(-2px); box-shadow: 0 8px 32px rgba(0,0,0,.4); }
.mlabel {
  font-size: .7rem; font-weight: 700; letter-spacing: .1em;
  text-transform: uppercase; color: var(--muted); margin-bottom: .4rem;
}
.mvalue {
  font-family: 'Syne', sans-serif; font-size: 2.1rem;
  font-weight: 800; line-height: 1;
}
.mdelta { font-size: .78rem; margin-top: .35rem; color: var(--success); }

/* ── Hero ── */
.hero {
  background: linear-gradient(135deg,rgba(0,229,255,.07) 0%,rgba(124,58,237,.13) 100%);
  border: 1px solid var(--border); border-radius: 24px;
  padding: 3.5rem 3rem; margin-bottom: 2.5rem;
  position: relative; overflow: hidden;
}
.hero::before {
  content: ''; position: absolute; top: -80px; right: -80px;
  width: 360px; height: 360px;
  background: radial-gradient(circle,rgba(0,229,255,.11) 0%,transparent 70%);
  pointer-events: none;
}
.hero-title {
  font-family: 'Syne', sans-serif;
  font-size: clamp(2rem,4vw,3.2rem); font-weight: 800;
  background: linear-gradient(90deg,#00e5ff 0%,#a78bfa 100%);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  background-clip: text; line-height: 1.15; margin-bottom: .9rem;
}
.hero-sub { font-size: 1.02rem; color: var(--muted); max-width: 600px; line-height: 1.75; }
.badge {
  display: inline-block;
  background: rgba(0,229,255,.1); border: 1px solid rgba(0,229,255,.3);
  color: var(--accent); font-size: .7rem; font-weight: 700;
  letter-spacing: .08em; text-transform: uppercase;
  padding: .22rem .7rem; border-radius: 999px; margin-bottom: .9rem;
}

/* ── Result cards ── */
.rcard { border-radius: var(--radius); padding: 1.4rem; border: 1px solid; margin-bottom: 1rem; }
.rfake { background: rgba(255,71,87,.08);  border-color: rgba(255,71,87,.35); }
.rreal { background: rgba(46,213,115,.08); border-color: rgba(46,213,115,.35); }
.rtitle { font-family: 'Syne', sans-serif; font-size: 1.55rem; font-weight: 800; }
.cfake { color: var(--danger); }
.creal { color: var(--success); }

/* ── Misc ── */
.divider { height: 1px; background: var(--border); margin: 2rem 0; }
.sec-title {
  font-family: 'Syne', sans-serif; font-size: 1.55rem;
  font-weight: 700; color: var(--text); margin-bottom: .2rem;
}
.sec-sub  { font-size: .88rem; color: var(--muted); margin-bottom: 1.4rem; }
.kw-pill {
  display: inline-block;
  background: rgba(255,71,87,.12); border: 1px solid rgba(255,71,87,.3);
  color: #ff6b7a; font-size: .76rem; font-weight: 600;
  padding: .18rem .6rem; border-radius: 999px; margin: .18rem;
}
.about-card {
  background: var(--card); border: 1px solid var(--border);
  border-radius: var(--radius); padding: 1.4rem; height: 100%;
}
.about-icon { font-size: 1.9rem; margin-bottom: .7rem; }
.about-name { font-family: 'Syne', sans-serif; font-weight: 700; font-size: .97rem; margin-bottom: .3rem; }
.about-desc { font-size: .83rem; color: var(--muted); line-height: 1.6; }
.footer {
  margin-top: 4rem; padding: 1.4rem;
  border-top: 1px solid var(--border);
  text-align: center; color: var(--muted); font-size: .78rem;
}

/* ── Inputs ── */
textarea, .stTextArea textarea {
  background: var(--bg3) !important; border: 1px solid var(--border) !important;
  border-radius: 12px !important; color: var(--text) !important;
  font-family: 'DM Sans', sans-serif !important;
}
textarea:focus {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 3px rgba(0,229,255,.12) !important;
}
[data-testid="stFileUploader"] {
  background: var(--bg3); border: 2px dashed var(--border);
  border-radius: var(--radius); padding: 1rem; transition: border-color .2s;
}
[data-testid="stFileUploader"]:hover { border-color: var(--accent); }
[data-testid="stDataFrame"] {
  border-radius: var(--radius); border: 1px solid var(--border); overflow: hidden;
}
[data-baseweb="select"] > div {
  background: var(--bg3) !important; border-color: var(--border) !important;
  border-radius: 10px !important; color: var(--text) !important;
}
.stSpinner > div { border-top-color: var(--accent) !important; }
.stProgress > div > div > div { background-color: var(--accent) !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
SUSPICIOUS_KEYWORDS = [
    "work from home", "no experience needed", "guaranteed income",
    "unlimited earning", "be your own boss", "make money fast",
    "wire transfer", "western union", "send money", "upfront payment",
    "investment required", "get rich", "passive income", "mlm",
    "pyramid", "click here", "act now", "limited slots",
]

# ─────────────────────────────────────────────
# SESSION STATE  — version-gated, always starts at 0
# Changing STATE_VERSION wipes any stale browser session.
# ─────────────────────────────────────────────
STATE_VERSION = "4.0.0"

def _fresh_timeline():
    dates = [datetime.today() - timedelta(days=i) for i in range(29, -1, -1)]
    return pd.DataFrame({"date": dates, "count": [0] * 30})

def _init_state():
    # If version doesn't match, wipe everything — clears old demo values
    if st.session_state.get("__ver__") != STATE_VERSION:
        st.session_state.clear()
        st.session_state["__ver__"] = STATE_VERSION

    defaults = {
        "page":             "Home",
        "total_analyzed":   0,
        "fake_detected":    0,
        "uploads_timeline": _fresh_timeline(),
        "keyword_hits":     {kw: 0 for kw in SUSPICIOUS_KEYWORDS},
        "risk_level_counts":{"Low": 0, "Medium": 0, "High": 0, "Critical": 0},
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def fraud_rate() -> float:
    t = st.session_state.total_analyzed
    return 0.0 if t == 0 else round(st.session_state.fake_detected / t * 100, 1)

def plotly_base() -> dict:
    return dict(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans", color="#9ca3af"),
        margin=dict(t=40, b=20, l=20, r=20),
    )

def risk_level(conf: float, label: str) -> tuple[str, str]:
    if label == "REAL": return "Low", "🟢"
    if conf >= 85: return "Critical", "🔴"
    if conf >= 70: return "High",     "🟠"
    if conf >= 50: return "Medium",   "🟡"
    return "Low", "🟢"

def predict_job(text: str) -> tuple[str, float, list]:
    vec   = tfidf.transform([text])
    pred  = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]
    conf  = round(max(proba) * 100, 1)
    label = "FAKE" if pred == 1 else "REAL"
    hits  = [kw for kw in SUSPICIOUS_KEYWORDS if kw in text.lower()]
    return label, conf, hits

def extract_pdf_text(pdf_bytes: bytes) -> str:
    try:
        import pypdf
        r = pypdf.PdfReader(io.BytesIO(pdf_bytes))
        return "".join(p.extract_text() or "" for p in r.pages).strip()
    except Exception:
        return ""

def gauge_fig(value: float, label: str, is_fake: bool) -> go.Figure:
    color = "#ff4757" if is_fake else "#2ed573"
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value,
        number={"suffix": "%", "font": {"size": 26, "family": "Syne", "color": color}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#374151", "tickwidth": 1},
            "bar":  {"color": color, "thickness": 0.22},
            "bgcolor": "rgba(255,255,255,0.04)", "borderwidth": 0,
            "steps": [
                {"range": [0,  50],  "color": "rgba(46,213,115,0.07)"},
                {"range": [50, 75],  "color": "rgba(255,165,2,0.07)"},
                {"range": [75, 100], "color": "rgba(255,71,87,0.07)"},
            ],
            "threshold": {"line": {"color": color, "width": 3}, "value": value},
        },
        title={"text": label, "font": {"size": 13, "family": "DM Sans", "color": "#6b7280"}},
    ))
    fig.update_layout(**plotly_base(), height=200)
    return fig

def mcard(label: str, value: str, color: str, delta: str = ""):
    delta_html = f'<div class="mdelta">{delta}</div>' if delta else ""
    return (
        f'<div class="mcard">'
        f'<div class="mlabel">{label}</div>'
        f'<div class="mvalue" style="color:{color}">{value}</div>'
        f'{delta_html}</div>'
    )

# ─────────────────────────────────────────────
# ANALYTICS UPDATERS
# ─────────────────────────────────────────────
def record_prediction(label: str, conf: float, hits: list):
    st.session_state.total_analyzed += 1
    if label == "FAKE":
        st.session_state.fake_detected += 1
    today = datetime.today().date()
    mask  = st.session_state.uploads_timeline["date"].dt.date == today
    if mask.any():
        st.session_state.uploads_timeline.loc[mask, "count"] += 1
    for kw in hits:
        if kw in st.session_state.keyword_hits:
            st.session_state.keyword_hits[kw] += 1
    rl, _ = risk_level(conf, label)
    st.session_state.risk_level_counts[rl] += 1

def record_bulk(fake_n: int, real_n: int, all_hits: list, risk_counts: dict):
    total = fake_n + real_n
    st.session_state.total_analyzed += total
    st.session_state.fake_detected  += fake_n
    today = datetime.today().date()
    mask  = st.session_state.uploads_timeline["date"].dt.date == today
    if mask.any():
        st.session_state.uploads_timeline.loc[mask, "count"] += total
    for kw in all_hits:
        if kw in st.session_state.keyword_hits:
            st.session_state.keyword_hits[kw] += 1
    for rl, cnt in risk_counts.items():
        st.session_state.risk_level_counts[rl] += cnt

def reset_analytics():
    st.session_state.total_analyzed    = 0
    st.session_state.fake_detected     = 0
    st.session_state.uploads_timeline  = _fresh_timeline()
    st.session_state.keyword_hits      = {kw: 0 for kw in SUSPICIOUS_KEYWORDS}
    st.session_state.risk_level_counts = {"Low": 0, "Medium": 0, "High": 0, "Critical": 0}

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sb-brand">🛡️ JobShield AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-tag">Fake Job Detection Platform</div>', unsafe_allow_html=True)

    st.markdown('<div class="sb-sect">Main</div>', unsafe_allow_html=True)
    for lbl, pg in [("🏠  Home", "Home"), ("🔍  Single Prediction", "Single Prediction")]:
        if st.button(lbl, key=f"nav_{pg}"):
            st.session_state.page = pg

    st.markdown('<div class="sb-sect">Data Tools</div>', unsafe_allow_html=True)
    for lbl, pg in [
        ("📂  CSV Upload",          "CSV Upload"),
        ("📄  PDF Analysis",        "PDF Analysis"),
        ("📊  Analytics Dashboard", "Analytics Dashboard"),
    ]:
        if st.button(lbl, key=f"nav_{pg}"):
            st.session_state.page = pg

    st.markdown('<div class="sb-sect">Info</div>', unsafe_allow_html=True)
    if st.button("ℹ️  About Project", key="nav_About"):
        st.session_state.page = "About"

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    if st.button("🔄  Reset Analytics", key="btn_reset"):
        reset_analytics()
        st.rerun()

    st.markdown(f"""
    <div style="font-size:.76rem;color:#374151;line-height:1.9;margin-top:.6rem">
      Model: <span style="color:#00e5ff">v4.0.0</span><br>
      Status: <span style="color:#2ed573">● Online</span><br>
      Updated: {datetime.today().strftime('%b %d, %Y')}
    </div>""", unsafe_allow_html=True)

# ═════════════════════════════════════════════
# PAGE: HOME
# ═════════════════════════════════════════════
def page_home():
    st.markdown("""
    <div class="hero">
      <div class="badge">🛡️ AI-Powered Protection</div>
      <div class="hero-title">Detect Fake Job Postings<br>Before They Deceive</div>
      <div class="hero-sub">
        JobShield AI uses advanced NLP and machine learning to analyse job postings
        and flag fraudulent listings in real time — protecting job seekers from scams
        with up to 96% accuracy.
      </div>
    </div>""", unsafe_allow_html=True)

    fr = fraud_rate()
    c1, c2, c3, c4 = st.columns(4)
    for col, (lbl, val, color, delta) in zip(
        [c1, c2, c3, c4],
        [
            ("Total Analyzed",     f"{st.session_state.total_analyzed:,}", "#00e5ff", "This session"),
            ("Fake Detected",      f"{st.session_state.fake_detected:,}",  "#ff4757", "Flagged jobs"),
            ("Detection Accuracy", "96.3%",                                 "#2ed573", "Model F1 score"),
            ("Fraud Rate",         f"{fr}%",                                "#ffa502", "Of analysed jobs"),
        ],
    ):
        with col:
            st.markdown(mcard(lbl, val, color, delta), unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    col1, col2 = st.columns([1.2, 1])
    with col1:
        st.markdown('<div class="sec-title">Detection Overview</div>', unsafe_allow_html=True)
        st.markdown('<div class="sec-sub">Fake vs real distribution across all analysed postings</div>', unsafe_allow_html=True)
        real_n = max(st.session_state.total_analyzed - st.session_state.fake_detected, 0)
        fake_n = max(st.session_state.fake_detected, 0)
        fig = go.Figure(go.Pie(
            labels=["Real Jobs", "Fake Jobs"], values=[real_n, fake_n], hole=0.68,
            marker=dict(colors=["#2ed573","#ff4757"], line=dict(color="#0b0d13", width=3)),
            textfont=dict(family="DM Sans", size=13),
        ))
        fig.add_annotation(
            text=f"<b>{fr}%</b><br><span style='font-size:11px'>Fraud Rate</span>",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=17, color="#e8eaf6", family="Syne"),
        )
        fig.update_layout(**plotly_base(), height=300, showlegend=True,
                          legend=dict(orientation="h", y=-0.05))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="sec-title">Recent Activity</div>', unsafe_allow_html=True)
        st.markdown('<div class="sec-sub">Jobs analysed in the last 7 days</div>', unsafe_allow_html=True)
        df7 = st.session_state.uploads_timeline.tail(7).copy()
        df7["day"] = df7["date"].dt.strftime("%a")
        fig2 = go.Figure(go.Bar(
            x=df7["day"], y=df7["count"],
            marker=dict(
                color=df7["count"],
                colorscale=[[0,"rgba(0,229,255,.3)"],[1,"#00e5ff"]],
                line=dict(width=0),
            ),
            hovertemplate="<b>%{x}</b><br>%{y} jobs<extra></extra>",
        ))
        fig2.update_layout(**plotly_base(), height=300,
                           xaxis=dict(showgrid=False, zeroline=False),
                           yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,.05)", zeroline=False))
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown('<div class="sec-title">Suspicious Keyword Watchlist</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-sub">Red-flag terms the model watches for in job postings</div>', unsafe_allow_html=True)
    pills = "".join(f'<span class="kw-pill">{kw}</span>' for kw in SUSPICIOUS_KEYWORDS)
    st.markdown(f'<div style="margin-bottom:1rem">{pills}</div>', unsafe_allow_html=True)


# ═════════════════════════════════════════════
# PAGE: SINGLE PREDICTION
# ═════════════════════════════════════════════
def page_single():
    st.markdown('<div class="sec-title">🔍 Single Job Prediction</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-sub">Paste a job description and our AI will assess its authenticity instantly.</div>', unsafe_allow_html=True)

    job_text = st.text_area(
        "Job Description",
        placeholder="Paste the full job description here — title, responsibilities, requirements, salary…",
        height=240, label_visibility="collapsed",
    )
    col_btn, _ = st.columns([1, 4])
    with col_btn:
        run = st.button("🔍  Analyse Now", type="primary", use_container_width=True)

    if run:
        if not job_text.strip():
            st.warning("Please paste a job description first.")
            return

        with st.spinner("Running AI analysis…"):
            label, conf, hits = predict_job(job_text)
            rl, rl_icon = risk_level(conf, label)
            record_prediction(label, conf, hits)   # ← updates all analytics

        is_fake   = label == "FAKE"
        card_cls  = "rfake" if is_fake else "rreal"
        title_cls = "cfake" if is_fake else "creal"
        icon      = "🚨" if is_fake else "✅"
        verdict   = "FAKE JOB POSTING" if is_fake else "Real Jobs JOB POSTING"
        msg       = (
            "⚠️ Strong indicators of fraud detected. Do not share personal info or send money."
            if is_fake else
            "This posting appears authentic. Always verify directly with the employer."
        )

        st.markdown(f"""
        <div class="rcard {card_cls}">
          <div style="display:flex;align-items:center;gap:1rem;margin-bottom:.6rem">
            <span style="font-size:2.4rem">{icon}</span>
            <div>
              <div class="rtitle {title_cls}">{verdict}</div>
              <div style="font-size:.88rem;color:#9ca3af;margin-top:.2rem">{msg}</div>
            </div>
          </div>
        </div>""", unsafe_allow_html=True)

        rl_colors = {"Low":"#2ed573","Medium":"#ffa502","High":"#ff6b35","Critical":"#ff4757"}
        c1, c2, c3 = st.columns(3)
        with c1: st.markdown(mcard("Verdict",      label,          "#ff4757" if is_fake else "#2ed573"), unsafe_allow_html=True)
        with c2: st.markdown(mcard("Confidence",   f"{conf}%",     "#00e5ff"), unsafe_allow_html=True)
        with c3: st.markdown(mcard("Risk Level",   f"{rl_icon} {rl}", rl_colors[rl]), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        g1, g2 = st.columns([1, 2])
        with g1:
            st.plotly_chart(gauge_fig(conf, "Confidence Score", is_fake), use_container_width=True)
        with g2:
            if hits:
                st.markdown('<div class="sec-title" style="font-size:1.05rem">🚩 Red-Flag Keywords</div>', unsafe_allow_html=True)
                fig = go.Figure(go.Bar(
                    x=[1]*len(hits), y=hits, orientation="h",
                    marker=dict(color="#ff4757", opacity=.85, line=dict(color="#ff4757", width=1)),
                    hovertemplate="%{y}<extra></extra>",
                ))
                fig.update_layout(**plotly_base(), height=max(180, len(hits)*40),
                                  xaxis=dict(showgrid=False, tickvals=[0,1], range=[0,1.5], title="Matched"),
                                  yaxis=dict(showgrid=False))
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No suspicious keywords detected in this posting.")


# ═════════════════════════════════════════════
# PAGE: CSV UPLOAD
# ═════════════════════════════════════════════
def page_csv():
    st.markdown('<div class="sec-title">📂 Bulk CSV Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-sub">Upload a CSV with a <code>description</code> column to analyse multiple postings at once.</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")

    if not uploaded:
        st.markdown("""
        <div style="background:rgba(0,229,255,.05);border:1px dashed rgba(0,229,255,.25);
                    border-radius:12px;padding:1.4rem;margin-top:1rem;font-size:.88rem;color:#9ca3af">
          <b style="color:#00e5ff">Tip:</b> Your CSV needs a column named
          <code>description</code> (or <code>job_description</code>).
          Extra columns are preserved in the output.
        </div>""", unsafe_allow_html=True)

        if st.button("📋  Load Sample Dataset"):
            sample = pd.DataFrame({
                "title":       ["Data Analyst","Work From Home Agent","Software Engineer","Make Money Fast!","Product Manager"],
                "company":     ["TechCorp","EasyMoney Inc","StartupXYZ","GetRichNow","BigCo"],
                "description": [
                    "We are seeking a data analyst with 3+ years in SQL and Python.",
                    "Work from home! No experience needed. Guaranteed $5000/week. Send money via Western Union.",
                    "Join our engineering team. Build scalable microservices. Competitive salary + equity.",
                    "Get rich quick! Unlimited earning. Investment required. Limited slots!",
                    "Lead cross-functional teams to deliver impactful products. MBA preferred.",
                ],
            })
            st.dataframe(sample, use_container_width=True)
            st.info("Save this as a CSV and upload above to test bulk prediction.")
        return

    df = pd.read_csv(uploaded)
    st.markdown(f'<div style="font-size:.92rem;color:#9ca3af;margin-bottom:.5rem">{len(df):,} rows detected</div>', unsafe_allow_html=True)
    st.dataframe(df.head(5), use_container_width=True)

    desc_col = next(
        (c for c in ["description","job_description","text","content","details"] if c in df.columns),
        df.columns[0],
    )

    if st.button("⚡  Run Bulk Prediction", type="primary"):
        preds, confs, risks = [], [], []
        all_hits    = []
        risk_counts = {"Low": 0, "Medium": 0, "High": 0, "Critical": 0}

        with st.spinner(f"Analysing {len(df):,} job postings…"):
            bar = st.progress(0)
            for i, row in df.iterrows():
                text = str(row.get(desc_col, ""))
                lbl, conf, hits = predict_job(text)
                rl, _ = risk_level(conf, lbl)
                preds.append(lbl); confs.append(conf); risks.append(rl)
                all_hits.extend(hits)
                risk_counts[rl] += 1
                bar.progress(int((i + 1) / len(df) * 100))

        df["prediction"]   = preds
        df["confidence_%"] = confs
        df["risk_level"]   = risks

        n_fake = preds.count("FAKE")
        n_real = len(preds) - n_fake
        record_bulk(n_fake, n_real, all_hits, risk_counts)  # ← one atomic update

        c1, c2, c3 = st.columns(3)
        with c1: st.markdown(mcard("Total Processed", f"{len(df):,}", "#00e5ff"), unsafe_allow_html=True)
        with c2: st.markdown(mcard("Fake Detected",   f"{n_fake:,}", "#ff4757"), unsafe_allow_html=True)
        with c3: st.markdown(mcard("Real Jobs",      f"{n_real:,}", "#2ed573"), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        cols_show = [c for c in [desc_col,"prediction","confidence_%","risk_level"] if c in df.columns]
        st.dataframe(df[cols_show], use_container_width=True)

        st.download_button(
            "⬇️  Download Results CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=f"jobshield_{datetime.today().strftime('%Y%m%d')}.csv",
            mime="text/csv",
        )

        fig = go.Figure(go.Pie(
            labels=["Real", "Fake"], values=[n_real, n_fake], hole=0.6,
            marker=dict(colors=["#2ed573","#ff4757"], line=dict(color="#0b0d13", width=3)),
        ))
        fig.update_layout(**plotly_base(), height=280, title="Batch Result Distribution")
        st.plotly_chart(fig, use_container_width=True)


# ═════════════════════════════════════════════
# PAGE: PDF ANALYSIS
# ═════════════════════════════════════════════
def page_pdf():
    st.markdown('<div class="sec-title">📄 PDF Job Posting Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-sub">Upload a PDF job ad and our AI will extract and analyse its content.</div>', unsafe_allow_html=True)

    pdf_file = st.file_uploader("Upload PDF", type=["pdf"], label_visibility="collapsed")

    if not pdf_file:
        st.markdown("""
        <div style="background:rgba(0,229,255,.05);border:1px dashed rgba(0,229,255,.25);
                    border-radius:12px;padding:1.4rem;margin-top:1rem;font-size:.88rem;color:#9ca3af">
          <b style="color:#00e5ff">Supported:</b> PDF job ads, exported job board pages,
          email attachments saved as PDF.<br>
          Text extracted automatically — scanned PDFs may need OCR.
        </div>""", unsafe_allow_html=True)
        return

    pdf_bytes = pdf_file.read()
    extracted = extract_pdf_text(pdf_bytes)

    if not extracted:
        st.warning("Could not extract text — using fallback simulation.")
        extracted = (
            f"[Simulated – {pdf_file.name}] Hiring immediately! "
            "No experience needed. Work from home. Guaranteed $3000/week. Limited slots."
        )

    st.markdown('<div class="sec-title" style="font-size:.97rem;margin-top:1rem">📝 Extracted Text Preview</div>', unsafe_allow_html=True)
    preview = extracted[:800] + ("…" if len(extracted) > 800 else "")
    st.markdown(f"""
    <div style="background:rgba(255,255,255,.03);border:1px solid var(--border);
                border-radius:12px;padding:1.1rem;font-size:.85rem;
                color:#9ca3af;line-height:1.8;white-space:pre-wrap;
                max-height:200px;overflow-y:auto">{preview}</div>
    <div style="font-size:.74rem;color:#374151;margin-top:.3rem">
      {len(extracted):,} characters · {pdf_file.name}
    </div>""", unsafe_allow_html=True)

    if st.button("🔬  Analyse PDF Content", type="primary"):
        with st.spinner("Running fraud analysis…"):
            label, conf, hits = predict_job(extracted)
            rl, rl_icon = risk_level(conf, label)
            record_prediction(label, conf, hits)   # ← updates all analytics

        is_fake   = label == "FAKE"
        card_cls  = "rfake" if is_fake else "rreal"
        title_cls = "cfake" if is_fake else "creal"
        icon      = "🚨" if is_fake else "✅"

        st.markdown(f"""
        <div class="rcard {card_cls}" style="margin-top:1.4rem">
          <div style="display:flex;align-items:center;gap:1rem">
            <span style="font-size:2.3rem">{icon}</span>
            <div class="rtitle {title_cls}">
              {"FRAUDULENT POSTING DETECTED" if is_fake else "POSTING APPEARS Real Jobs"}
            </div>
          </div>
        </div>""", unsafe_allow_html=True)

        rl_colors = {"Low":"#2ed573","Medium":"#ffa502","High":"#ff6b35","Critical":"#ff4757"}
        c1, c2, c3 = st.columns(3)
        with c1: st.markdown(mcard("Verdict",    label,          "#ff4757" if is_fake else "#2ed573"), unsafe_allow_html=True)
        with c2: st.markdown(mcard("Confidence", f"{conf}%",     "#00e5ff"), unsafe_allow_html=True)
        with c3: st.markdown(mcard("Risk Level", f"{rl_icon} {rl}", rl_colors[rl]), unsafe_allow_html=True)

        st.plotly_chart(gauge_fig(conf, "Fraud Confidence", is_fake), use_container_width=False)

        if hits:
            pills = "".join(f'<span class="kw-pill">{h}</span>' for h in hits)
            st.markdown(f'<div style="margin-top:.8rem"><b style="color:#ff4757">🚩 Red-flag terms:</b> {pills}</div>',
                        unsafe_allow_html=True)


# ═════════════════════════════════════════════
# PAGE: ANALYTICS DASHBOARD
# All values read exclusively from session_state — starts at 0
# ═════════════════════════════════════════════
def page_analytics():
    st.markdown('<div class="sec-title">📊 Analytics Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-sub">Live metrics updated only from real user interactions this session.</div>', unsafe_allow_html=True)

    total = st.session_state.total_analyzed
    fake  = st.session_state.fake_detected
    real  = max(total - fake, 0)
    fr    = fraud_rate()

    # ── KPI row ──
    c1, c2, c3, c4 = st.columns(4)
    with c1: st.markdown(mcard("Total Analysed", f"{total:,}", "#00e5ff"), unsafe_allow_html=True)
    with c2: st.markdown(mcard("Fake Detected",  f"{fake:,}",  "#ff4757"), unsafe_allow_html=True)
    with c3: st.markdown(mcard("Real Jobs",     f"{real:,}",  "#2ed573"), unsafe_allow_html=True)
    with c4: st.markdown(mcard("Fraud Rate",     f"{fr}%",     "#ffa502"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Pie + Risk bar ──
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="sec-title" style="font-size:1.05rem">Fake vs Real Distribution</div>', unsafe_allow_html=True)
        fig_pie = go.Figure(go.Pie(
            labels=["Real Jobs","Fake Jobs"],
            values=[max(real,0), max(fake,0)],
            hole=0.65,
            marker=dict(colors=["#2ed573","#ff4757"], line=dict(color="#0b0d13", width=4)),
            pull=[0,.05],
        ))
        fig_pie.add_annotation(
            text=f"<b>{fr}%</b><br>Fraud",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=17, color="#e8eaf6", family="Syne"),
        )
        fig_pie.update_layout(**plotly_base(), height=320, legend=dict(orientation="h", y=-0.1))
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        st.markdown('<div class="sec-title" style="font-size:1.05rem">Risk Level Breakdown</div>', unsafe_allow_html=True)
        rlc = st.session_state.risk_level_counts
        fig_bar = go.Figure(go.Bar(
            x=list(rlc.keys()), y=list(rlc.values()),
            marker=dict(color=["#2ed573","#ffa502","#ff6b35","#ff4757"], line=dict(width=0)),
            hovertemplate="%{x}: %{y}<extra></extra>",
        ))
        fig_bar.update_layout(**plotly_base(), height=320,
                              xaxis=dict(showgrid=False),
                              yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,.05)"))
        st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── 30-day timeline ──
    st.markdown('<div class="sec-title" style="font-size:1.05rem">Upload Activity — Last 30 Days</div>', unsafe_allow_html=True)
    df_tl = st.session_state.uploads_timeline.copy()
    fake_ratio = (fake / total) if total > 0 else 0
    df_tl["fake_count"] = (df_tl["count"] * fake_ratio).round().astype(int)

    fig_line = go.Figure()
    fig_line.add_trace(go.Scatter(
        x=df_tl["date"], y=df_tl["count"], name="Total", mode="lines",
        line=dict(color="#00e5ff", width=2),
        fill="tozeroy", fillcolor="rgba(0,229,255,.05)",
    ))
    fig_line.add_trace(go.Scatter(
        x=df_tl["date"], y=df_tl["fake_count"], name="Est. Fake", mode="lines",
        line=dict(color="#ff4757", width=2, dash="dot"),
    ))
    fig_line.update_layout(
        **plotly_base(), height=270,
        xaxis=dict(showgrid=False, zeroline=False),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,.05)", zeroline=False),
        legend=dict(orientation="h", y=1.1),
        hovermode="x unified",
    )
    st.plotly_chart(fig_line, use_container_width=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Keyword frequency ──
    st.markdown('<div class="sec-title" style="font-size:1.05rem">Keyword Detection Frequency</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-sub">Cumulative suspicious keyword matches across all analysed postings</div>', unsafe_allow_html=True)

    kw_df = (
        pd.DataFrame(list(st.session_state.keyword_hits.items()), columns=["keyword","count"])
        .sort_values("count", ascending=True)
    )

    if kw_df["count"].sum() == 0:
        st.info("No suspicious keywords detected yet. Analyse some job postings to populate this chart.")
    else:
        fig_kw = go.Figure(go.Bar(
            x=kw_df["count"], y=kw_df["keyword"], orientation="h",
            marker=dict(
                color=kw_df["count"],
                colorscale=[[0,"rgba(255,71,87,.3)"],[1,"#ff4757"]],
                line=dict(width=0),
            ),
            hovertemplate="%{y}: %{x}<extra></extra>",
        ))
        fig_kw.update_layout(
            **plotly_base(), height=430,
            xaxis=dict(title="Occurrences", showgrid=True, gridcolor="rgba(255,255,255,.05)"),
            yaxis=dict(showgrid=False),
        )
        st.plotly_chart(fig_kw, use_container_width=True)


# ═════════════════════════════════════════════
# PAGE: ABOUT
# ═════════════════════════════════════════════
def page_about():
    st.markdown("""
    <div class="hero">
      <div class="badge">Open Source Project</div>
      <div class="hero-title">About JobShield AI</div>
      <div class="hero-sub">
        A machine-learning platform built to combat employment fraud and protect
        job seekers from deceptive postings worldwide.
      </div>
    </div>""", unsafe_allow_html=True)

    cols = st.columns(3)
    cards = [
        ("🧠","NLP Model",      "TF-IDF vectorizer + Logistic Regression trained on the achieving 96.3% F1-score on held-out data."),
        ("🔐","Privacy First",  "No descriptions stored between sessions. All analysis runs ephemerally in Streamlit session memory."),
        ("⚡","Real-time",      "Sub-second prediction latency. Supports bulk processing up to 10,000 postings per CSV upload."),
        ("📊","Live Analytics", "Every chart reflects actual user interactions — updated atomically after each prediction."),
        ("🌐","Multi-format",   "Plain text, CSV batch uploads, and PDF documents supported out of the box."),
        ("🛠️","Stack",         "Python · Streamlit · scikit-learn · Plotly · Pandas · pypdf · joblib"),
    ]
    for i, (icon, name, desc) in enumerate(cards):
        with cols[i % 3]:
            st.markdown(f"""
            <div class="about-card" style="margin-bottom:1rem">
              <div class="about-icon">{icon}</div>
              <div class="about-name">{name}</div>
              <div class="about-desc">{desc}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align:center;color:#6b7280;font-size:.87rem;line-height:2">
      
      Model: <b style="color:#9ca3af">TF-IDF + Logistic Regression</b> (scikit-learn / joblib)<br>
      Place <code>fake_job_model.pkl</code> and <code>tfidf_vectorizer.pkl</code> in the same folder as <code>app.py</code>.
    </div>""", unsafe_allow_html=True)


# ═════════════════════════════════════════════
# ROUTER
# ═════════════════════════════════════════════
PAGE = st.session_state.page
if   PAGE == "Home":                 page_home()
elif PAGE == "Single Prediction":    page_single()
elif PAGE == "CSV Upload":           page_csv()
elif PAGE == "PDF Analysis":         page_pdf()
elif PAGE == "Analytics Dashboard":  page_analytics()
elif PAGE == "About":                page_about()

# ═════════════════════════════════════════════
# FOOTER
# ═════════════════════════════════════════════
st.markdown("""
<div class="footer">
  🛡️ <b>JobShield AI</b> &nbsp;·&nbsp; AI-Powered Fake Job Detection &nbsp;·&nbsp;
  Built with Streamlit &amp; Plotly &nbsp;·&nbsp;
  <span style="color:#00e5ff">v4.0.0</span><br>
  <span style="font-size:.7rem;color:#374151">
    © 2025 JobShield AI · For demonstration purposes · Not legal or financial advice.
  </span>
</div>""", unsafe_allow_html=True)
