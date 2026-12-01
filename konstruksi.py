"""
konstruksi.py
Konstruksi S-box 8-bit TANPA polinomial, dengan pencarian lokal yang dipandu machine learning.

Gagasan
-------
1. Mulai dari permutasi acak 0..255 (pasti bijektif).
2. Perbaiki sedikit demi sedikit dengan MENUKAR dua nilai keluaran (tetap bijektif).
3. Pertukaran mana yang dipilih? Ada 32.640 kemungkinan per langkah. Menghitung dampak
   sebenarnya untuk semuanya mahal, jadi:
     - fitur murah dihitung untuk SEMUA pasangan (3 perkiraan linear perubahan spektrum Walsh),
     - model ML (regresi Ridge) memprediksi dampak tiap pertukaran dari fitur itu,
     - hanya 256 pasangan terbaik menurut model yang dihitung dampak sebenarnya,
     - dari pasangan terbaik, dipilih yang juga baik untuk tabel diferensial (DDT).
4. Setelah NL komponen 104 tercapai, pencarian diteruskan sebentar dengan syarat NL tidak turun,
   untuk memperbaiki DU dan SAC/BIC-SAC.
5. Terakhir, keluaran di-XOR dengan konstanta c supaya tidak ada fixed point (FP = OFP = 0).
   XOR konstanta tidak mengubah NL, LAP, DU, SAC, maupun BIC.

Tidak ada invers GF(2^8), matriks affine, atau polinomial irreducible di modul ini.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor

import sbox_metrics as sm

H = sm.H
X = sm.X
IU0, IU1 = np.triu_indices(256, 1)          # semua pasangan (x1 < x2)
N_PAIRS = len(IU0)                          # 32.640

# Bobot yang ditentukan manual (pembanding untuk model ML)
MANUAL_WEIGHTS = np.array([1000.0, 1.0, 0.05])
# Bobot hasil pelatihan Ridge (diisi oleh latih_model(); nilai bawaan dari eksperimen offline)
RIDGE_WEIGHTS = np.array([772070.3, 11485.9, 59717.0])
FEATURE_NAMES = ["Perkiraan perubahan di level |W| ≥ 52",
                 "Perkiraan perubahan di level |W| = 48",
                 "Perkiraan perubahan di level |W| = 44"]


# ----------------------------------------------------------------------------
# Biaya spektrum Walsh dan DDT
# ----------------------------------------------------------------------------
def walsh_cost(A: np.ndarray) -> np.ndarray:
    """Biaya per entri |W|: sangat besar untuk >= 52 (merusak NL 104), kecil untuk 48."""
    return np.where(A >= 52, 1000.0 * np.exp(0.5 * (A - 52)), np.where(A >= 48, 1.0, 0.0))


def ddt_cost(T: np.ndarray) -> float:
    """Biaya DDT: entri >= 6 dihukum, makin besar makin berat (6 -> 1, 8 -> 30, 10 -> 900, ...)."""
    return float(((T >= 6) * 30.0 ** ((T - 6) / 2)).sum())


def exact_delta(F: np.ndarray, W: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Perubahan biaya Walsh SEBENARNYA bila pasangan (x1, x2) ditukar.
    Menukar S(x1) dan S(x2) mengubah W[v, a] sebesar -(p1 - p2)(q1 - q2),
    dengan p = (-1)^(v.S(x)) dan q = (-1)^(a.x). Hanya entri |W| >= 44 yang bisa mencapai 48."""
    A = np.abs(W)
    idx = np.argwhere(A >= 44)
    x1, x2 = IU0[pairs], IU1[pairs]
    vv, aa = idx[:, 0], idx[:, 1]
    p, q, w = F[vv], H[aa], W[vv, aa][:, None]
    new = np.abs(w - (p[:, x1] - p[:, x2]) * (q[:, x1] - q[:, x2]))
    return (walsh_cost(new) - walsh_cost(np.abs(w))).sum(0)


def features(F: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Fitur murah untuk SEMUA 32.640 pasangan sekaligus (lewat perkalian matriks).
    Untuk tiap level |W| (>=52, 48, 44): perkiraan linear perubahan jumlah sign(W)*W
    bila pasangan ditukar. Hasil: matriks 32.640 x 3."""
    A, s = np.abs(W), np.sign(W)
    feats = []
    for lo in (52, 48, 44):
        mask = (A >= 52) if lo == 52 else ((A >= lo) & (A < lo + 4))
        M = F.T @ np.where(mask, s, 0.0) @ H
        dg = np.diag(M)
        feats.append(-(dg[IU0] + dg[IU1] - M[IU0, IU1] - M[IU1, IU0]))
    return np.stack(feats, 1)


# ----------------------------------------------------------------------------
# Pencarian
# ----------------------------------------------------------------------------
def search(seed: int = 0, guide: str = "ml", weights=None, model=None, budget: int = 256,
           max_steps: int = 500, extra_steps: int = 150, mu: float = 1.0, top_w: int = 24,
           progress=None) -> dict:
    """Bangun satu S-box.
    guide: 'ml'     -> urutkan pasangan dengan model ML (default: bobot Ridge terlatih)
           'manual' -> urutkan dengan bobot manual
           'acak'   -> pilih pasangan secara acak (tanpa panduan)
    budget: jumlah pasangan yang dihitung dampak sebenarnya per langkah (sama untuk semua guide)."""
    rng = np.random.default_rng(seed)
    S = rng.permutation(256)
    F = sm.component_signs(S)
    W = F @ H.T
    T = sm.ddt(S)
    cD = ddt_cost(T)
    if weights is None:
        weights = RIDGE_WEIGHTS if guide == "ml" else MANUAL_WEIGHTS
    tabu, hist = [], []
    reached, best = None, None
    t0 = time.perf_counter()
    for step in range(max_steps):
        if guide == "acak":
            cand = rng.choice(N_PAIRS, budget, replace=False)
        else:
            fe = features(F, W)
            score = model.predict(fe) if model is not None else fe @ weights
            cand = np.argsort(score)[:budget]
        dw = exact_delta(F, W, cand)
        if reached is not None:
            dw = np.where(dw >= 1000, np.inf, dw)          # jangan turunkan NL lagi
        choice = None
        for j in np.argsort(dw)[:top_w]:
            k = cand[j]
            if k in tabu or not np.isfinite(dw[j]):
                continue
            x1, x2 = IU0[k], IU1[k]
            S2 = S.copy()
            S2[[x1, x2]] = S2[[x2, x1]]
            T2 = sm.ddt(S2)
            c = dw[j] + mu * (ddt_cost(T2) - cD)
            if choice is None or c < choice[0]:
                choice = (c, k, S2, T2)
        if choice is None:
            break
        _, k, S, T = choice
        x1, x2 = IU0[k], IU1[k]
        F[:, [x1, x2]] = F[:, [x2, x1]]
        W = F @ H.T
        cD = ddt_cost(T)
        tabu = (tabu + [k])[-40:]
        nlc = int(128 - np.abs(W[:, 1:]).max() // 2)
        hist.append(nlc)
        if nlc >= 104:
            if reached is None:
                reached = step + 1
            key = (int(T.max()), int((T == T.max()).sum()), sm.sac_bic(S)[2])
            if best is None or key < best[0]:
                best = (key, S.copy())
        if progress and step % 10 == 0:
            progress(step, nlc)
        if reached is not None and step + 1 - reached >= extra_steps:
            break
    return {
        "seed": seed, "guide": guide, "reached_step": reached,
        "sbox_raw": best[1] if best else S, "history": hist,
        "time_s": time.perf_counter() - t0, "steps": len(hist),
    }


def remove_fixed_points(S: np.ndarray) -> tuple[np.ndarray, int]:
    """Cari konstanta c sehingga S(x) XOR c tidak punya FP maupun OFP.
    Dipilih c dengan bobot Hamming terkecil (lalu nilai terkecil)."""
    S = np.asarray(S)
    ok = [c for c in range(256) if sm.fixed_points(S ^ c) == (0, 0)]
    if not ok:
        return S, 0
    c = min(ok, key=lambda v: (bin(v).count("1"), v))
    return S ^ c, c


def build_sbox(seed: int = 0, guide: str = "ml", progress=None, **kw) -> dict:
    res = search(seed, guide, progress=progress, **kw)
    S, c = remove_fixed_points(res["sbox_raw"])
    res.update({"sbox": S, "xor_const": c})
    return res


# ----------------------------------------------------------------------------
# Pelatihan model ML
# ----------------------------------------------------------------------------
def collect_dataset(seeds=range(8), per_state: int = 400, steps: int = 120, every: int = 6):
    """Rekam (fitur, dampak sebenarnya) dari banyak keadaan pencarian.
    Lintasan pencarian dibuat dengan bobot manual; dari setiap keadaan diambil sampel
    pasangan acak + pasangan teratas, lalu dampak sebenarnya dihitung sebagai label."""
    Xs, Ys, Gs = [], [], []
    for sd in seeds:
        rng = np.random.default_rng(1000 + sd)
        S = rng.permutation(256)
        F = sm.component_signs(S)
        W = F @ H.T
        for step in range(steps):
            fe = features(F, W)
            if step % every == 0:
                cand = np.concatenate([rng.choice(N_PAIRS, per_state // 2, replace=False),
                                       np.argsort(fe @ MANUAL_WEIGHTS)[:per_state // 2]])
                Xs.append(fe[cand]); Ys.append(exact_delta(F, W, cand)); Gs.append(np.full(len(cand), sd))
            cand = np.argsort(fe @ MANUAL_WEIGHTS)[:256]
            k = cand[np.argmin(exact_delta(F, W, cand))]
            x1, x2 = IU0[k], IU1[k]
            F[:, [x1, x2]] = F[:, [x2, x1]]
            W = F @ H.T
            if 128 - np.abs(W[:, 1:]).max() // 2 >= 104:
                break
    return np.vstack(Xs), np.concatenate(Ys), np.concatenate(Gs)


SCALE = np.array([1 / 1000, 1, 20])   # menyamakan skala fitur untuk KNN / Random Forest


class ScaledModel:
    """Pembungkus supaya model sklearn bisa dipakai langsung pada fitur asli."""
    def __init__(self, model):
        self.model = model

    def fit(self, Xf, y):
        self.model.fit(Xf * SCALE, y)
        return self

    def predict(self, Xf):
        return self.model.predict(Xf * SCALE)


def make_models() -> dict:
    return {
        "Ridge (regresi linear)": ScaledModel(Ridge(alpha=1.0)),
        "KNN (k = 15)": ScaledModel(KNeighborsRegressor(15, weights="distance")),
        "Random Forest": ScaledModel(RandomForestRegressor(100, min_samples_leaf=5, n_jobs=-1, random_state=0)),
    }


def ridge_weights(model: ScaledModel) -> np.ndarray:
    return model.model.coef_ * SCALE


def evaluate_models(Xd, Yd, Gd, test_groups=(6, 7)) -> tuple[dict, dict]:
    """Latih tiap model pada sebagian lintasan, uji pada lintasan lain (Spearman)."""
    te = np.isin(Gd, test_groups)
    out, fitted = {}, {}
    out["Bobot manual (tanpa ML)"] = float(spearmanr(Xd[te] @ MANUAL_WEIGHTS, Yd[te]).correlation)
    for name, m in make_models().items():
        m.fit(Xd[~te], Yd[~te])
        out[name] = float(spearmanr(m.predict(Xd[te]), Yd[te]).correlation)
        fitted[name] = m.fit(Xd, Yd)
    return out, fitted
