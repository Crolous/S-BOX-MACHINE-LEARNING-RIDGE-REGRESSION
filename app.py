"""
Aplikasi Streamlit: Konstruksi S-Box dengan Pendekatan Machine Learning (pencarian lokal berpandu Ridge Regression).
Jalankan:  streamlit run app.py
"""
import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import citra
import konstruksi as kon
import referensi as ref
import sbox_metrics as sm
import spn_cipher as sc
import tampilan as ui
from tampilan import plt

st.set_page_config(page_title="Konstruksi S-Box · Machine Learning", page_icon="◆", layout="wide",
                   initial_sidebar_state="expanded")
ui.apply()

_BASE = Path(__file__).parent
# Folder hasil eksperimen: "RESULT" (dipakai di repositori) atau "hasil"
HASIL = next((_BASE / d / "hasil_eksperimen.json" for d in ("RESULT", "hasil")
              if (_BASE / d / "hasil_eksperimen.json").exists()), _BASE / "RESULT" / "hasil_eksperimen.json")
METRIC_COLS = ["NL", "NL komponen", "SAC", "BIC-NL", "BIC-SAC", "LAP", "DAP", "DU", "FP", "OFP", "Skor S"]
FMT = {"NL": "{:.0f}", "NL komponen": "{:.0f}", "SAC": "{:.5f}", "BIC-NL": "{:.0f}", "BIC-SAC": "{:.5f}",
       "LAP": "{:.5f}", "DAP": "{:.5f}", "DU": "{:.0f}", "FP": "{:.0f}", "OFP": "{:.0f}", "Skor S": "{:.5f}"}


# ----------------------------------------------------------------------------
# Data dan state
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_results():
    if HASIL.exists():
        return json.loads(HASIL.read_text())
    return None


@st.cache_data(show_spinner=False)
def report(sbox_tuple):
    return sm.full_report(np.array(sbox_tuple))


def rep(S):
    return report(tuple(int(v) for v in S))


R = load_results()
if R is None:
    st.error("File RESULT/hasil_eksperimen.json tidak ditemukan. Jalankan `python eksperimen.py` terlebih dahulu.")
    st.stop()
S_USULAN = np.array(R["final"]["sbox"], dtype=np.int64)
LABEL_USULAN = "S-box usulan"


def sbox_options() -> dict:
    opts = {LABEL_USULAN: S_USULAN}
    if "sbox_baru" in st.session_state:
        opts["S-box hasil konstruksi terakhir"] = st.session_state["sbox_baru"]
    opts["AES standar (pembanding)"] = ref.AES_SBOX
    opts["S-box44 jurnal (pembanding)"] = ref.SBOX44
    return opts


def metrics_df(named: dict) -> pd.DataFrame:
    return pd.DataFrame({n: {c: rep(S)[c] for c in METRIC_COLS} for n, S in named.items()}).T


def styled(df):
    return df.style.format({k: v for k, v in FMT.items() if k in df.columns}, na_rep="–")


def sbox_frame(S, hexa=True):
    lab = [format(i, "X") for i in range(16)]
    vals = np.asarray(S).reshape(16, 16)
    data = [[format(int(v), "02X") for v in row] for row in vals] if hexa else vals
    return pd.DataFrame(data, index=lab, columns=lab)


def excel_report(label, S, named):
    """Laporan Excel: ringkasan metrik, S-box, inverse, matriks SAC dan BIC-SAC."""
    try:
        import io
        import openpyxl  # noqa: F401
    except ImportError:
        return None
    buf = io.BytesIO()
    lab = [format(i, "X") for i in range(16)]
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        metrics_df(named).to_excel(xw, sheet_name="Komparasi metrik")
        pd.DataFrame(np.asarray(S).reshape(16, 16), index=lab, columns=lab).to_excel(xw, sheet_name="S-box")
        pd.DataFrame(sm.inverse(S).reshape(16, 16), index=lab, columns=lab).to_excel(xw, sheet_name="Inverse S-box")
        pd.DataFrame(sm.sac_matrix(S)).to_excel(xw, sheet_name="Matriks SAC")
        pd.DataFrame(sm.bic_sac_matrix(S)).to_excel(xw, sheet_name="Matriks BIC-SAC")
        info = {"S-box": label, "Konstruksi": "Pencarian lokal berpandu regresi Ridge",
                "Konstanta XOR (penghapus fixed point)": f"0x{R['final']['xor_const']:02X}" if label == LABEL_USULAN else "-",
                "Acuan": "Alamsyah dkk. (2024), Nonlinear Dynamics 113, 3869-3890"}
        pd.Series(info, name="Keterangan").to_excel(xw, sheet_name="Keterangan")
    return buf.getvalue()


def csv_bytes(S):
    return "\n".join(",".join(str(int(v)) for v in row) for row in np.asarray(S).reshape(16, 16)).encode()


# ----------------------------------------------------------------------------
# Halaman: Beranda
# ----------------------------------------------------------------------------
def page_home():
    r = rep(S_USULAN)
    ui.header("Kriptografi · Pencarian lokal berpandu Ridge Regression",
              "Konstruksi S-Box dengan Pendekatan Machine Learning",
              "S-box adalah tabel substitusi 256 nilai yang menjadi sumber ketidaklinearan sebuah cipher blok. "
              "S-box di sini dibangun dari permutasi acak, lalu diperbaiki langkah demi langkah dengan pencarian "
              "yang dipandu model machine learning, kemudian diuji kekuatannya dan diterapkan untuk enkripsi "
              "teks dan gambar.")
    ui.badges([("Model ML: Ridge Regression", ""), ("Bijektif · balance", "gray"), ("FP = OFP = 0", "green")])
    st.write("")
    cols = st.columns(6)
    cards = [("NL komponen", f"{r['NL komponen']}", "255 kombinasi bit", True),
             ("DU", f"{r['DU']}", f"DAP {r['DAP']:.4f}", False),
             ("LAP", f"{r['LAP']:.4f}", "makin kecil makin baik", False),
             ("SAC", f"{r['SAC']:.4f}", "ideal 0,5", False),
             ("BIC-SAC", f"{r['BIC-SAC']:.4f}", "ideal 0,5", False),
             ("Fixed point", f"{r['FP']} · {r['OFP']}", "FP · OFP", False)]
    for col, (lab, val, sub, acc) in zip(cols, cards):
        with col:
            ui.metric(lab, val, sub, accent=acc)

    st.markdown("## Alur proyek")
    c = st.columns(4)
    steps = [("Permutasi acak", "Mulai dari urutan acak 0–255. Pasti bijektif, belum kuat."),
             ("ML memilih pertukaran", "Model Ridge menilai 32.640 kemungkinan pertukaran, hanya 256 teratas yang dihitung."),
             ("Uji kekuatan", "NL, SAC, BIC, LAP, DAP, DU, dan fixed point dihitung langsung dari tabel."),
             ("Terapkan di cipher", "S-box dipasang di cipher SPN-128 untuk mengenkripsi teks dan gambar.")]
    for i, (t, b) in enumerate(steps):
        with c[i]:
            ui.card(t, b, str(i + 1))

    st.markdown("## Dibandingkan dengan acuan")
    df = metrics_df({LABEL_USULAN: S_USULAN, "AES standar": ref.AES_SBOX, "S-box44 jurnal": ref.SBOX44})
    st.dataframe(styled(df[["NL", "NL komponen", "SAC", "BIC-SAC", "LAP", "DAP", "FP", "OFP"]]))
    ui.note("<b>Cara membaca.</b> S-box usulan mencapai <b>NL 104 pada seluruh 255 kombinasi bit keluaran</b>, "
            "tanpa fixed point, dengan SAC dan BIC-SAC dekat 0,5. AES dan S-box44 dipakai sebagai pembanding; "
            "alasan NL keduanya 112 dijelaskan di halaman Tentang.")
    st.write("")
    c = st.columns(3)
    c[0].page_link(PAGES["konstruksi"], label="Lihat cara konstruksi →")
    c[1].page_link(PAGES["analisis"], label="Analisis S-box →")
    c[2].page_link(PAGES["gambar"], label="Coba enkripsi gambar →")


# ----------------------------------------------------------------------------
# Halaman: Konstruksi
# ----------------------------------------------------------------------------
def page_construct():
    ui.header("Langkah 1", "Konstruksi S-box dengan pencarian berpandu ML",
              "Setiap langkah menukar dua nilai keluaran S-box. Pertanyaannya: dari 32.640 kemungkinan pertukaran, "
              "mana yang paling memperbaiki S-box? Menghitung dampak sebenarnya untuk semuanya mahal, jadi model "
              "machine learning dipakai untuk menyaring kandidat.")
    c = st.columns(3)
    with c[0]:
        ui.card("Fitur murah", "Untuk semua 32.640 pasangan, dihitung 3 perkiraan perubahan spektrum Walsh "
                "lewat perkalian matriks.", "1")
    with c[1]:
        ui.card("Model memprediksi", "Regresi Ridge, dilatih dari 64.000 contoh pertukaran, memprediksi dampak "
                "tiap pertukaran dan meranking semuanya.", "2")
    with c[2]:
        ui.card("Hitung sungguhan", "Hanya 256 pasangan teratas yang dihitung dampak sebenarnya (Walsh dan DDT). "
                "Yang terbaik dipakai.", "3")

    st.markdown("## Pelatihan dan pemilihan model")
    left, right = st.columns([1.1, 1])
    with left:
        sp = pd.DataFrame({"Korelasi Spearman": R["spearman"]})
        sp.index.name = "Model"
        st.dataframe(sp.style.format("{:.3f}"))
        st.caption(f"Dataset {R['dataset']['n_samples']:,} pertukaran dari {R['dataset']['n_trajectories']} lintasan "
                   "pencarian; 2 lintasan disisihkan sebagai data uji. Korelasi mengukur seberapa mirip urutan "
                   "prediksi dengan urutan dampak sebenarnya.")
    with right:
        wdf = pd.DataFrame({"Bobot manual": R["manual_weights"], "Bobot hasil Ridge": R["ridge_weights"]},
                           index=["Level |W| ≥ 52", "Level |W| = 48", "Level |W| = 44"])
        st.dataframe(wdf.style.format("{:,.2f}"))
        st.caption("Ridge mempelajari sendiri seberapa penting tiap fitur. Yang berbeda paling jauh dari bobot "
                   "manual adalah fitur level 44: Ridge memberinya bobot jauh lebih besar.")

    st.markdown("## Apakah ML benar-benar membantu?")
    st.markdown("Semua pemandu diberi anggaran yang sama: **256 pasangan dihitung sungguhan per langkah**. "
                "Yang diukur: berapa langkah sampai NL komponen 104 tercapai (maksimum 300 langkah).")
    gc = R["guide_comparison"]
    rows = []
    for name, runs in gc.items():
        ok = [r["reached_step"] for r in runs if r["reached_step"]]
        rows.append({"Pemandu": name, "Berhasil": f"{len(ok)} / {len(runs)}",
                     "Rata-rata langkah": np.mean(ok) if ok else np.nan,
                     "Rata-rata waktu (detik)": np.mean([r["time_s"] for r in runs])})
    cmp = pd.DataFrame(rows).set_index("Pemandu")
    a, b = st.columns([1, 1.25])
    with a:
        st.dataframe(cmp.style.format({"Rata-rata langkah": "{:.0f}", "Rata-rata waktu (detik)": "{:.1f}"},
                                      na_rep="tidak tercapai"))
    with b:
        fig, ax = plt.subplots(figsize=(5.4, 2.6))
        names = list(gc)
        colors = {"Ridge (ML)": ui.ACCENT, "Bobot manual": ui.BLUE, "Acak (tanpa panduan)": ui.GRAY,
                  "KNN (ML)": ui.GREEN, "Random Forest (ML)": "#8C7A5B"}
        rng = np.random.default_rng(0)
        for i, name in enumerate(names):
            y = len(names) - 1 - i
            for r in gc[name]:
                jitter = rng.uniform(-0.18, 0.18)
                if r["reached_step"]:
                    ax.scatter(r["reached_step"], y + jitter, s=28, color=colors.get(name, ui.GRAY), zorder=3)
                else:
                    ax.scatter(325, y + jitter, s=34, marker="x", color=ui.MUTED, zorder=3)
        ax.axvline(300, color=ui.BORDER, lw=1)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names[::-1])
        ax.set_xlim(0, 345)
        ax.set_xticks([0, 100, 200, 325])
        ax.set_xticklabels(["0", "100", "200", "gagal"])
        ax.set_xlabel("Langkah sampai NL komponen 104 (makin kiri makin cepat)")
        ax.grid(axis="y", visible=False)
        fig.tight_layout()
        ui.show_fig(fig)
    ui.note("<b>Temuan.</b> Tanpa panduan (pasangan acak), NL 104 tidak pernah tercapai dalam 300 langkah. "
            "Ridge mencapai NL 104 lebih cepat daripada bobot manual. KNN dan Random Forest justru gagal: "
            "hubungan antara fitur dan dampak pertukaran hampir linear, sehingga model linear paling cocok.")

    st.markdown("## Coba bangun S-box sendiri")
    with st.form("build"):
        c1, c2, c3 = st.columns([1, 1.4, 1])
        seed = c1.number_input("Seed acak", 0, 9999, 7)
        guide = c2.radio("Pemandu", ["ML (Ridge)", "Bobot manual", "Acak"], horizontal=True)
        extra = c3.slider("Langkah pemolesan setelah NL 104", 0, 150, 60, step=10)
        go = st.form_submit_button("Bangun S-box", type="primary")
    if go:
        g = {"ML (Ridge)": "ml", "Bobot manual": "manual", "Acak": "acak"}[guide]
        bar = st.progress(0.0, text="Memulai dari permutasi acak ...")
        res = kon.build_sbox(seed=int(seed), guide=g, weights=np.array(R["ridge_weights"]) if g == "ml" else None,
                             max_steps=400, extra_steps=extra,
                             progress=lambda s, n: bar.progress(min(s / 300, 1.0), text=f"Langkah {s} · NL komponen {n}"))
        bar.empty()
        st.session_state["build_result"] = res
    res = st.session_state.get("build_result")
    if res:
        r = rep(res["sbox"])
        if res["reached_step"]:
            st.success(f"NL komponen 104 tercapai pada langkah {res['reached_step']} "
                       f"({res['time_s']:.1f} detik). Konstanta XOR untuk menghapus fixed point: 0x{res['xor_const']:02X}.")
        else:
            st.warning("NL komponen 104 belum tercapai dalam batas langkah. Coba seed lain atau pemandu ML.")
        cols = st.columns(5)
        for col, (k, f) in zip(cols, [("NL komponen", "{}"), ("DU", "{}"), ("SAC", "{:.4f}"),
                                      ("BIC-SAC", "{:.4f}"), ("FP", "{}")]):
            with col:
                ui.metric(k, f.format(r[k]))
        fig, ax = plt.subplots(figsize=(8, 2.4))
        ax.plot(res["history"], color=ui.ACCENT, lw=1.6)
        ax.axhline(104, color=ui.TEXT, lw=0.8, ls="--")
        ax.set_xlabel("Langkah")
        ax.set_ylabel("NL komponen")
        fig.tight_layout()
        ui.show_fig(fig)
        if st.button("Gunakan S-box ini di halaman lain"):
            st.session_state["sbox_baru"] = res["sbox"]
            st.toast("S-box tersimpan sebagai “S-box hasil konstruksi terakhir”.")


# ----------------------------------------------------------------------------
# Halaman: Analisis
# ----------------------------------------------------------------------------
def page_analysis():
    ui.header("Langkah 2", "Analisis kekuatan S-box",
              "Semua ukuran dihitung langsung dari tabel 256 nilai. Pilih S-box yang ingin dilihat, atau tempel "
              "S-box milikmu sendiri.")
    opts = sbox_options()
    choice = st.selectbox("S-box", list(opts) + ["Tempel / unggah S-box sendiri"])
    if choice == "Tempel / unggah S-box sendiri":
        up = st.file_uploader("File .txt / .csv berisi 256 angka", type=["txt", "csv"])
        txt = up.getvalue().decode() if up else st.text_area("Atau tempel 256 angka (desimal atau 0x..)", height=110)
        if not txt.strip():
            st.info("Masukkan S-box terlebih dahulu.")
            return
        try:
            S = sm.parse_sbox_text(txt)
        except ValueError as e:
            st.error(str(e))
            return
        if not sm.is_bijective(S):
            st.error("S-box tidak bijektif: ada nilai yang berulang atau di luar 0–255.")
            return
        label = "S-box kamu"
    else:
        S, label = opts[choice], choice
    r = rep(S)
    cols = st.columns(6)
    for col, (k, sub) in zip(cols, [("NL", "8 bit keluaran"), ("NL komponen", "255 kombinasi"),
                                    ("BIC-NL", "pasangan bit"), ("DU", f"DAP {r['DAP']:.4f}"),
                                    ("LAP", "pendekatan linear"), ("FP", f"OFP {r['OFP']}")]):
        with col:
            v = r[k]
            ui.metric(k, f"{v:.4f}" if isinstance(v, float) else str(v), sub)

    st.markdown("## Perbandingan lengkap")
    named = {label: S}
    for n, T in [("AES standar", ref.AES_SBOX), ("S-box44 jurnal", ref.SBOX44)]:
        if n not in label:
            named[n] = T
    st.dataframe(styled(metrics_df(named)))

    st.markdown("## Matriks SAC dan BIC-SAC")
    st.caption("Setiap sel idealnya 0,5. Warna makin pekat berarti makin jauh dari 0,5.")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, M, t in [(axs[0], sm.sac_matrix(S), f"SAC (rata-rata {r['SAC']:.4f})"),
                     (axs[1], sm.bic_sac_matrix(S), f"BIC-SAC (rata-rata {r['BIC-SAC']:.4f})")]:
        dev = np.abs(np.nan_to_num(M, nan=0.5) - 0.5)
        ax.imshow(dev, cmap="Oranges", vmin=0, vmax=0.12)
        for i in range(8):
            for j in range(8):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                            color="white" if dev[i, j] > 0.07 else ui.TEXT)
        ax.set_title(t)
        ax.set_xticks(range(8))
        ax.set_yticks(range(8))
        ax.grid(False)
    fig.tight_layout()
    ui.show_fig(fig)

    st.markdown("## Tabel S-box dan inverse S-box")
    hexa = st.toggle("Tampilkan heksadesimal", value=True)
    S_inv = sm.inverse(S)
    t1, t2 = st.tabs(["S-box", "Inverse S-box (untuk dekripsi)"])
    with t1:
        st.dataframe(sbox_frame(S, hexa))
    with t2:
        st.dataframe(sbox_frame(S_inv, hexa))
        st.caption("Inverse S-box memenuhi S⁻¹(S(x)) = x untuk semua x; dipakai pada langkah dekripsi.")

    st.markdown("## Unduh")
    d1, d2, d3, d4 = st.columns(4)
    d1.download_button("S-box (.csv)", csv_bytes(S), "sbox.csv", "text/csv")
    d2.download_button("Inverse S-box (.csv)", csv_bytes(S_inv), "sbox_inverse.csv", "text/csv")
    d3.download_button("Komparasi metrik (.csv)", metrics_df(named).to_csv().encode(), "komparasi_metrik.csv", "text/csv")
    xlsx = excel_report(label, S, named)
    if xlsx:
        d4.download_button("Laporan lengkap (.xlsx)", xlsx, "laporan_sbox.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    else:
        d4.caption("Pasang `openpyxl` untuk ekspor Excel.")


# ----------------------------------------------------------------------------
# Halaman: Enkripsi teks
# ----------------------------------------------------------------------------
def page_text():
    ui.header("Langkah 3a", "Enkripsi teks",
              "S-box dipasang di cipher blok SPN-128: 10 ronde, blok dan kunci 128 bit, mode CBC. Strukturnya "
              "mengikuti kerangka AES, tetapi lapisan difusinya hanya memakai XOR dan rotasi bit.")
    opts = sbox_options()
    c1, c2 = st.columns(2)
    choice = c1.selectbox("S-box", list(opts))
    password = c2.text_input("Kata sandi", "kriptografi-2026")
    key, iv = sc.key_from_text(password), sc.iv_from_text(password)
    a, b = st.columns(2)
    with a:
        msg = st.text_area("Pesan", "S-box ini dibangun dengan pendekatan machine learning.", height=120)
        if st.button("Enkripsi", type="primary"):
            ct = sc.SPNCipher(key, opts[choice]).encrypt_cbc(msg.encode(), iv)
            st.session_state["ct_text"] = base64.b64encode(ct).decode()
        if "ct_text" in st.session_state:
            st.code(st.session_state["ct_text"], language=None)
    with b:
        ct_in = st.text_area("Ciphertext (Base64)", st.session_state.get("ct_text", ""), height=120)
        if st.button("Dekripsi"):
            try:
                pt = sc.SPNCipher(key, opts[choice]).decrypt_cbc(base64.b64decode(ct_in), iv)
                st.success(pt.decode(errors="replace"))
            except Exception as e:
                st.error(f"Gagal: {e}")

    st.markdown("## Efek avalanche per ronde")
    st.markdown("Membalik 1 bit plaintext, berapa persen bit ciphertext berubah? Idealnya 50%. Sebagai kontrol, "
                "S-box identitas (tanpa substitusi) ikut dibandingkan.")
    if st.button("Hitung avalanche"):
        blk = (msg.encode() + bytes(16))[:16]
        named = {**opts, "Identitas (kontrol)": np.arange(256)}
        rows = {n: {f"{r} ronde": sc.block_avalanche(S, key, blk, r) for r in (1, 2, 3, 4, 10)}
                for n, S in named.items()}
        st.dataframe(pd.DataFrame(rows).T.style.format("{:.1f}%"))
        st.caption("Tanpa S-box yang baik, cipher tetap linear dan perubahan tidak menyebar ke ~50% bit.")


# ----------------------------------------------------------------------------
# Halaman: Enkripsi gambar
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def analyze_cached(img_bytes, shape, sbox_tuple, key, iv):
    img = np.frombuffer(img_bytes, dtype=np.uint8).reshape(shape)
    return citra.analyze(img, np.array(sbox_tuple), key, iv)


def hist_fig(arr, title, color):
    fig, ax = plt.subplots(figsize=(3.6, 2.1))
    chans = citra.channels(arr)
    cols = [color] if len(chans) == 1 else ["#C0533A", "#6B8F5A", "#5B7FA8"]
    for ch, c in zip(chans, cols):
        ax.plot(citra.histogram(ch), color=c, lw=0.9, alpha=0.9)
    ax.set_title(title)
    ax.set_xlim(0, 255)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    return fig


def corr_fig(plain, cipher, label):
    rng = np.random.default_rng(0)
    p = citra.channels(plain)[0].astype(int)
    c = citra.channels(cipher)[0].astype(int)
    h, w = p.shape
    ys, xs = rng.integers(0, h - 1, 3000), rng.integers(0, w - 1, 3000)
    dirs = [("Horizontal", 0, 1), ("Vertikal", 1, 0), ("Diagonal", 1, 1)]
    fig, axs = plt.subplots(2, 3, figsize=(9, 5.4))
    for row, (arr, name, col) in enumerate([(p, "Gambar asli", ui.MUTED), (c, f"Cipher · {label}", ui.ACCENT)]):
        for j, (dname, dy, dx) in enumerate(dirs):
            a, b = arr[ys, xs], arr[ys + dy, xs + dx]
            r = 0.0 if a.std() == 0 or b.std() == 0 else np.corrcoef(a, b)[0, 1]
            ax = axs[row, j]
            ax.scatter(a, b, s=1.5, alpha=0.45, color=col)
            ax.set_xlim(0, 255)
            ax.set_ylim(0, 255)
            ax.set_title(f"{name} · {dname} (r = {r:+.3f})", fontsize=8)
            ax.tick_params(labelsize=6)
    fig.tight_layout()
    return fig


def page_image():
    ui.header("Langkah 3b", "Enkripsi gambar",
              "Unggah gambar sendiri atau pakai gambar contoh. Gambar dienkripsi dengan cipher SPN-128 (CBC), "
              "diuji secara statistik, lalu bisa diunduh dan didekripsi kembali dari file.")
    opts = sbox_options()
    tab1, tab2, tab3 = st.tabs(["Enkripsi & analisis", "Dekripsi dari file", "Uji dengan banyak kunci"])

    with tab1:
        c1, c2, c3 = st.columns([1.2, 1, 1])
        with c1:
            src = st.radio("Sumber gambar", ["Gambar contoh", "Unggah gambar"], horizontal=True)
            if src == "Gambar contoh":
                preset = st.selectbox("Gambar contoh", list(citra.PRESETS))
                up = None
            else:
                up = st.file_uploader("PNG / JPG / BMP", type=["png", "jpg", "jpeg", "bmp"])
        with c2:
            color = st.toggle("Berwarna (RGB)", value=True)
            max_side = st.select_slider("Sisi terpanjang (piksel)", [128, 256, 384, 512], value=256)
        with c3:
            pwd = st.text_input("Kata sandi", "RahasiaKelompok", key="img_pwd")
            pick = st.multiselect("S-box", list(opts), default=[LABEL_USULAN, "AES standar (pembanding)"])
        if src == "Unggah gambar" and up is None:
            st.info("Unggah gambar terlebih dahulu.")
        elif not pick:
            st.warning("Pilih minimal satu S-box.")
        else:
            img = citra.load_upload(up.getvalue(), max_side, color) if up else citra.preset(preset, max_side, color)
            key, iv = sc.key_from_text(pwd), sc.iv_from_text(pwd)
            st.caption(f"Ukuran diproses: {img.shape[1]}×{img.shape[0]} piksel, {'RGB' if color else 'grayscale'}. "
                       "Lebar dibulatkan ke kelipatan 16 supaya data pas dengan blok 16 byte.")
            if st.button("Enkripsi & analisis", type="primary"):
                with st.spinner("Mengenkripsi dan menghitung uji statistik ..."):
                    st.session_state["img_out"] = {
                        "img": img, "pwd": pwd,
                        "res": {n: analyze_cached(img.tobytes(), img.shape, tuple(int(v) for v in opts[n]), key, iv)
                                for n in pick}}
            out = st.session_state.get("img_out")
            if out is None:
                st.image(img, caption="Gambar asli", width=260)
            else:
                img0, res = out["img"], out["res"]
                cols = st.columns(len(res) + 2)
                cols[0].image(img0, caption="Gambar asli")
                for col, (n, r) in zip(cols[1:], res.items()):
                    col.image(r["cipher"], caption=f"Cipher · {n.split(' (')[0]}")
                    col.download_button("Unduh cipher (.png)", citra.to_png(r["cipher"]),
                                        f"cipher_{n.split(' ')[0].lower()}.png", "image/png", key=f"c_{n}")
                last = list(res)[0]
                cols[-1].image(res[last]["decrypted"], caption="Hasil dekripsi")
                cols[-1].download_button("Unduh hasil dekripsi (.png)", citra.to_png(res[last]["decrypted"]),
                                         "dekripsi.png", "image/png", key="d_img")
                hc = st.columns(len(res) + 1)
                with hc[0]:
                    ui.show_fig(hist_fig(img0, "Histogram asli", ui.MUTED))
                for col, (n, r) in zip(hc[1:], res.items()):
                    with col:
                        ui.show_fig(hist_fig(r["cipher"], f"Histogram cipher · {n.split(' (')[0]}", ui.ACCENT))
                st.markdown("### Sebaran korelasi piksel bertetangga")
                st.caption("Setiap titik adalah pasangan (nilai piksel, nilai piksel tetangganya), 3.000 sampel acak. "
                           "Gambar asli membentuk garis diagonal (berkorelasi kuat); cipher yang baik menyebar rata.")
                ui.show_fig(corr_fig(img0, res[last]["cipher"], last.split(" (")[0]))
                st.markdown("### Hasil uji statistik")
                st.dataframe(pd.DataFrame(citra.summary_rows(img0, res)), hide_index=True)
                th = citra.wu_thresholds(img0.size)
                st.caption(f"Nilai kritis NPCR/UACI dari Wu dkk. (2011) untuk {img0.size:,} byte, α = 0,05: "
                           f"NPCR ≥ {th['NPCR*']:.4f}%, UACI {th['UACI-']:.4f}–{th['UACI+']:.4f}%. Sensitivitas "
                           "plaintext: 1 nilai pada piksel pertama diubah. Sensitivitas kunci: 1 bit kunci dibalik. "
                           "Dengan α = 0,05, cipher yang baik pun sesekali tidak lulus; lihat tab Uji dengan banyak kunci.")
                st.session_state["img_for_multikey"] = img0

    with tab2:
        st.markdown("Unggah PNG cipher yang diunduh dari tab sebelumnya. Kata sandi dan S-box harus sama "
                    "dengan saat enkripsi.")
        c1, c2 = st.columns(2)
        cup = c1.file_uploader("PNG cipher", type=["png"], key="cipher_up")
        dpw = c2.text_input("Kata sandi", "RahasiaKelompok", key="dec_pwd")
        dsb = c2.selectbox("S-box", list(opts), key="dec_sb")
        if cup and st.button("Dekripsi gambar", type="primary"):
            try:
                carr = citra.read_cipher_png(cup.getvalue())
                dec = citra.decrypt(carr, opts[dsb], sc.key_from_text(dpw), sc.iv_from_text(dpw))
                a, b = st.columns(2)
                a.image(carr, caption="Cipher yang diunggah")
                b.image(dec, caption="Hasil dekripsi")
                b.download_button("Unduh hasil dekripsi (.png)", citra.to_png(dec), "dekripsi.png", "image/png")
                st.caption("Kalau hasilnya masih berupa noise, kata sandi atau S-box-nya berbeda.")
            except ValueError as e:
                st.error(str(e))

    with tab3:
        st.markdown("Uji NPCR/UACI memakai taraf α = 0,05, jadi cipher yang sempurna pun **gagal sekitar 5% dari "
                    "waktu** karena kebetulan. Mengulang uji dengan banyak kunci memberi gambaran yang lebih adil: "
                    f"rata-rata seharusnya dekat nilai ideal (NPCR {citra.IDEAL_NPCR:.4f}%, "
                    f"UACI {citra.IDEAL_UACI:.4f}%) dan sekitar 95% percobaan lulus.")
        img_mk = st.session_state.get("img_for_multikey")
        if img_mk is None:
            st.info("Jalankan enkripsi di tab pertama terlebih dahulu; gambar yang sama dipakai di sini.")
        else:
            n = st.slider("Jumlah kunci", 10, 50, 20, step=5)
            if st.button("Jalankan uji banyak kunci", type="primary"):
                with st.spinner("Mengenkripsi berulang kali ..."):
                    iv = sc.iv_from_text("uji")
                    mk = {nm: citra.multi_key_test(img_mk, opts[nm], iv, n)
                          for nm in [LABEL_USULAN, "AES standar (pembanding)"]}
                st.dataframe(pd.DataFrame(mk).T.style.format("{:.4f}"))


# ----------------------------------------------------------------------------
# Halaman: Metodologi
# ----------------------------------------------------------------------------
def page_method():
    ui.header("Tentang", "Tentang proyek dan metodologi")
    st.markdown(r"""
### Acuan
Alamsyah dkk. (2024), *AES S-box modification uses affine matrices exploration for increased S-box strength*,
Nonlinear Dynamics 113, 3869–3890. Jurnal membangun S-box dengan $B(X) = (K \cdot X^{-1} + C) \bmod 2$, yang
memerlukan invers di GF(2⁸) dengan polinomial $x^8+x^4+x^3+x+1$. Proyek ini **tidak** memakai cara itu.
Ukuran kekuatan dan skor yang dipakai tetap mengikuti jurnal.

### Ketentuan: tanpa polinomial
Sesuai ketentuan tugas, konstruksi S-box di proyek ini **tidak memakai polinomial irredusibel maupun aritmetika
GF(2⁸)**. Begitu juga cipher yang dipakai untuk demo enkripsi. S-box AES dan S-box44 hanya disimpan sebagai
tabel pembanding (keduanya dibangun pemiliknya dengan GF(2⁸), sehingga NL-nya 112).

### Konstruksi S-box
1. Mulai dari permutasi acak 0–255.
2. Setiap langkah menukar dua nilai keluaran. Dampak pertukaran pada spektrum Walsh dihitung dengan
   rumus pembaruan: $\Delta W(v,a) = -(p_1 - p_2)(q_1 - q_2)$, dengan $p = (-1)^{v \cdot S(x)}$ dan $q = (-1)^{a \cdot x}$.
3. Biaya spektrum menghukum $|W| \ge 52$ (yang membuat NL < 104) dengan berat, dan $|W| = 48$ dengan ringan.
   Biaya DDT menghukum entri ≥ 6.
4. **Peran ML:** tiga fitur murah (perkiraan linear perubahan biaya di level 52, 48, dan 44) dihitung untuk
   semua 32.640 pasangan. Model regresi Ridge, yang dilatih dari 64.000 contoh pertukaran, meranking semua
   pasangan. Hanya 256 teratas yang dihitung dampak sebenarnya.
5. Setelah NL komponen 104 tercapai, pencarian diteruskan dengan syarat NL tidak turun untuk memperbaiki
   DU dan SAC/BIC-SAC.
6. Keluaran di-XOR dengan konstanta agar FP = OFP = 0. Operasi ini tidak mengubah NL, LAP, DU, SAC, maupun BIC.

### Cipher demo SPN-128
Kerangka AES (AddRoundKey, SubBytes, ShiftRows, difusi, 10 ronde), tetapi MixColumns diganti lapisan difusi
yang hanya memakai XOR dan rotasi bit: $b_i = a_i \oplus \mathrm{rotl}(a_{i+1},1) \oplus \mathrm{rotl}(a_{i+2},3)
\oplus \mathrm{rotl}(a_{i+3},5) \oplus \mathrm{rotl}(a_i,2)$. Lapisan ini bisa dibalik (rank 32 atas GF(2))
dan *branch number*-nya 4. Konstanta ronde memakai nomor ronde. Cipher ini dibuat untuk menguji S-box,
bukan untuk melindungi data sungguhan.

### Keterbatasan
- NL 112 milik AES berasal dari struktur aljabar GF(2⁸). Tanpa polinomial, NL komponen 104 adalah hasil
  terbaik yang dicapai di sini; DU-nya 8 (AES: 4).
- Uji statistik citra memakai α = 0,05, sehingga sesekali tidak lulus walau cipher-nya baik.
- KNN dan Random Forest diuji sebagai pemandu, tetapi gagal; Ridge dipakai karena terbukti paling efektif.
""")


# ----------------------------------------------------------------------------
# Navigasi
# ----------------------------------------------------------------------------
PAGES = {
    "beranda": st.Page(page_home, title="Ringkasan", icon=":material/home:", default=True),
    "konstruksi": st.Page(page_construct, title="Konstruksi (ML)", url_path="konstruksi", icon=":material/neurology:"),
    "analisis": st.Page(page_analysis, title="Analisis S-box", url_path="analisis", icon=":material/grid_on:"),
    "teks": st.Page(page_text, title="Enkripsi teks", url_path="enkripsi-teks", icon=":material/text_fields:"),
    "gambar": st.Page(page_image, title="Enkripsi gambar", url_path="enkripsi-gambar", icon=":material/image:"),
    "metode": st.Page(page_method, title="Tentang & metodologi", url_path="tentang", icon=":material/info:"),
}
nav = st.navigation({"Proyek": [PAGES["beranda"], PAGES["konstruksi"], PAGES["analisis"]],
                     "Penerapan": [PAGES["teks"], PAGES["gambar"]],
                     "Lainnya": [PAGES["metode"]]})
with st.sidebar:
    st.markdown("**Konstruksi S-Box · ML**")
    st.caption("Pencarian lokal berpandu Ridge Regression · uji kekuatan · enkripsi teks dan gambar")
nav.run()
