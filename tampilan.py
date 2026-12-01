"""
tampilan.py
Gaya visual aplikasi: font, warna, kartu, dan grafik. Dipisah supaya app.py tetap rapi.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

# Palet netral hangat
BG = "#FAF9F5"
SURFACE = "#FFFFFF"
SUBTLE = "#F0EEE6"
BORDER = "#E3E0D6"
TEXT = "#1F1E1D"
MUTED = "#6B6A65"
ACCENT = "#C96442"      # terakota
ACCENT_SOFT = "#F5E3DA"
BLUE = "#5B7FA8"
GREEN = "#6B8F5A"
GRAY = "#A8A69E"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&display=swap');

html, body, .stApp, p, li, label, input, textarea, button, select, table, th, td,
.stMarkdown, [data-baseweb="tab"], [data-testid="stCaptionContainer"], [data-testid="stSidebar"] p,
[data-testid="stSidebarNavLink"] span:not([data-testid="stIconMaterial"]),
[data-testid="stExpander"] summary p {{
    font-family: 'Inter', system-ui, sans-serif !important;
}}
/* Ikon Material harus tetap memakai font ikonnya sendiri */
[data-testid="stIconMaterial"], .material-symbols-rounded, .material-icons {{
    font-family: 'Material Symbols Rounded' !important;
}}
h1, h2, h3 {{ font-family: 'Source Serif 4', Georgia, serif !important; font-weight: 500 !important;
             color: {TEXT}; letter-spacing: -0.01em; }}
h1 {{ font-size: 2.3rem !important; line-height: 1.15 !important; }}
h2 {{ font-size: 1.55rem !important; margin-top: 0.6rem !important; }}
h3 {{ font-size: 1.2rem !important; }}
p, li {{ line-height: 1.65; }}

/* Sembunyikan elemen bawaan Streamlit (termasuk tautan repositori, untuk penilaian anonim) */
#MainMenu, footer, [data-testid="stToolbarActions"], [data-testid="stMainMenu"],
[data-testid="stDecoration"], .stAppDeployButton, [data-testid="stAppDeployButton"],
[data-testid="stSkillsNudge"], [data-testid="stSkillsNudgeAnchor"] {{ display: none !important; }}
header[data-testid="stHeader"] {{ background: transparent; }}

.block-container {{ padding-top: 2.2rem; max-width: 1150px; }}
[data-testid="stSidebar"] {{ background: {SUBTLE}; border-right: 1px solid {BORDER}; }}

.eyebrow {{ text-transform: uppercase; letter-spacing: 0.08em; font-size: 0.74rem; font-weight: 600;
            color: {ACCENT}; margin-bottom: 0.3rem; }}
.lead {{ font-size: 1.08rem; color: {MUTED}; max-width: 760px; }}
.badge {{ display: inline-block; padding: 0.18rem 0.6rem; border-radius: 999px; font-size: 0.78rem;
          font-weight: 500; background: {ACCENT_SOFT}; color: #8A3D22; margin-right: 0.35rem; }}
.badge.gray {{ background: {SUBTLE}; color: {MUTED}; border: 1px solid {BORDER}; }}
.badge.green {{ background: #E6EEDD; color: #3F5A31; }}

.card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 14px; padding: 1.1rem 1.2rem;
         min-height: 205px; height: 100%; box-sizing: border-box; }}
.card h4 {{ font-family: 'Inter', sans-serif !important; font-size: 0.98rem; font-weight: 600; margin: 0.2rem 0 0.35rem;
            color: {TEXT}; }}
.card p {{ font-size: 0.9rem; color: {MUTED}; margin: 0; line-height: 1.55; }}
.step-num {{ display: inline-flex; align-items: center; justify-content: center; width: 1.7rem; height: 1.7rem;
             border-radius: 999px; background: {ACCENT_SOFT}; color: #8A3D22; font-weight: 600; font-size: 0.85rem; }}

.metric {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 14px; padding: 0.9rem 1rem; }}
.metric .label {{ font-size: 0.78rem; color: {MUTED}; font-weight: 500; }}
.metric .value {{ font-size: clamp(1.05rem, 1.7vw, 1.6rem); font-weight: 600; color: {TEXT}; line-height: 1.25;
                  margin-top: 0.15rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.metric .label, .metric .sub {{ line-height: 1.35; }}
.metric {{ min-height: 118px; box-sizing: border-box; }}
.metric .sub {{ font-size: 0.78rem; color: {MUTED}; margin-top: 0.15rem; }}
.metric.accent {{ border-color: {ACCENT}; box-shadow: 0 0 0 1px {ACCENT} inset; }}

.note {{ background: {SUBTLE}; border: 1px solid {BORDER}; border-radius: 12px; padding: 0.8rem 1rem;
         font-size: 0.9rem; color: {MUTED}; }}
.note b {{ color: {TEXT}; }}

div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primary"] {{
    background: {ACCENT}; border-color: {ACCENT}; border-radius: 10px; font-weight: 500; }}
div.stButton > button, div.stDownloadButton > button {{ border-radius: 10px; }}
[data-baseweb="tab-list"] {{ gap: 0.4rem; }}
[data-baseweb="tab"] {{ font-weight: 500; }}
</style>
"""


def apply():
    st.markdown(CSS, unsafe_allow_html=True)
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": BORDER,
        "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": SUBTLE,
        "grid.linewidth": 0.8, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "normal",
        "legend.frameon": False,
    })


def header(eyebrow: str, title: str, lead: str = ""):
    st.markdown(f'<div class="eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.markdown(f"# {title}")
    if lead:
        st.markdown(f'<p class="lead">{lead}</p>', unsafe_allow_html=True)


def metric(label: str, value: str, sub: str = "", accent: bool = False):
    cls = "metric accent" if accent else "metric"
    st.markdown(f'<div class="{cls}"><div class="label">{label}</div><div class="value">{value}</div>'
                f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def card(title: str, body: str, num: str | None = None):
    n = f'<span class="step-num">{num}</span>' if num else ""
    st.markdown(f'<div class="card">{n}<h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)


def note(html: str):
    st.markdown(f'<div class="note">{html}</div>', unsafe_allow_html=True)


def badges(items):
    html = "".join(f'<span class="badge {c}">{t}</span>' for t, c in items)
    st.markdown(html, unsafe_allow_html=True)


def show_fig(fig):
    st.pyplot(fig)
    plt.close(fig)
