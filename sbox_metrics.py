"""
sbox_metrics.py
Uji kekuatan S-box 8-bit. Semua dihitung langsung dari tabel S-box (tanpa polinomial).

Ukuran yang dihitung (definisi mengikuti jurnal acuan):
  NL          : nonlinearity, minimum dari 8 fungsi bit keluaran (Persamaan 5 jurnal)
  NL komponen : minimum nonlinearity atas SEMUA 255 kombinasi linear bit keluaran (lebih ketat)
  SAC         : Strict Avalanche Criterion, rata-rata matriks 8x8, ideal 0,5
  BIC-NL      : NL minimum dari XOR dua bit keluaran
  BIC-SAC     : SAC dari XOR dua bit keluaran, ideal 0,5
  LAP         : Linear Approximation Probability, max |W| / 512
  DAP         : Differential Approximation Probability = DU / 256
  DU          : differential uniformity, entri terbesar tabel diferensial (DDT)
  FP / OFP    : jumlah fixed point S(x) = x dan opposite fixed point S(x) = x XOR 0xFF
"""
from __future__ import annotations

import numpy as np

X = np.arange(256)
BIT = np.arange(8)
PARITY = np.array([bin(i).count("1") & 1 for i in range(256)], dtype=np.int64)
V = np.arange(1, 256)
# Matriks Hadamard: H[a, x] = (-1)^(a.x)
H = (1 - 2 * PARITY[X[:, None] & X[None, :]]).astype(np.float64)


def component_signs(S: np.ndarray) -> np.ndarray:
    """F[v-1, x] = (-1)^(v . S(x)) untuk v = 1..255."""
    return (1 - 2 * PARITY[V[:, None] & np.asarray(S)[None, :]]).astype(np.float64)


def walsh(S: np.ndarray) -> np.ndarray:
    """Spektrum Walsh semua fungsi komponen: W[v-1, a]."""
    return component_signs(S) @ H.T


def is_bijective(S) -> bool:
    S = np.asarray(S)
    return S.shape == (256,) and S.min() >= 0 and S.max() <= 255 and len(np.unique(S)) == 256


def is_balanced(S) -> bool:
    return bool(np.all(((np.asarray(S)[:, None] >> BIT) & 1).sum(0) == 128))


def fixed_points(S) -> tuple[int, int]:
    S = np.asarray(S)
    return int((S == X).sum()), int((S == (X ^ 0xFF)).sum())


def ddt(S) -> np.ndarray:
    """Tabel distribusi diferensial untuk dx = 1..255 (baris) dan dy = 0..255 (kolom)."""
    S = np.asarray(S)
    D = S[None, :] ^ S[X[None, :] ^ X[1:, None]]
    return np.bincount((np.arange(255)[:, None] * 256 + D).ravel(), minlength=255 * 256).reshape(255, 256)


def _avalanche(S) -> np.ndarray:
    B = ((np.asarray(S)[:, None] >> BIT) & 1).astype(np.uint8)
    return np.stack([B ^ B[X ^ (1 << i)] for i in range(8)])  # 8 x 256 x 8


def sac_matrix(S) -> np.ndarray:
    return _avalanche(S).mean(axis=1)


def bic_sac_matrix(S) -> np.ndarray:
    D = _avalanche(S)
    M = (D[:, :, :, None] ^ D[:, :, None, :]).mean(axis=(0, 1))
    np.fill_diagonal(M, np.nan)
    return M


def sac_bic(S) -> tuple[float, float, float]:
    """SAC, BIC-SAC, dan skor S = (|SAC-0,5| + |BIC-SAC-0,5|) / 2 (Persamaan 9 jurnal)."""
    sac = float(sac_matrix(S).mean())
    bic = float(np.nanmean(bic_sac_matrix(S)))
    return sac, bic, (abs(sac - 0.5) + abs(bic - 0.5)) / 2


def nl_from_walsh(W: np.ndarray, rows) -> int:
    return int(128 - np.abs(W[rows]).max() // 2)


def full_report(S) -> dict:
    S = np.asarray(S, dtype=np.int64)
    rep = {"Bijektif": is_bijective(S)}
    if not rep["Bijektif"]:
        return rep
    W = walsh(S)
    single = [(1 << j) - 1 for j in range(8)]                      # baris v = 1,2,4,...,128
    pairs = [((1 << i) | (1 << j)) - 1 for i in range(8) for j in range(i + 1, 8)]
    T = ddt(S)
    sac, bic, s = sac_bic(S)
    nl = min(int(128 - np.abs(W[r]).max() // 2) for r in single)
    bicnl = min(int(128 - np.abs(W[r]).max() // 2) for r in pairs)
    fp, ofp = fixed_points(S)
    rep.update({
        "Balance": is_balanced(S),
        "NL": nl,
        "NL komponen": int(128 - np.abs(W[:, 1:]).max() // 2),
        "SAC": sac,
        "BIC-NL": bicnl,
        "BIC-SAC": bic,
        "LAP": float(np.abs(W[:, 1:]).max() / 512),
        "DAP": float(T.max() / 256),
        "DU": int(T.max()),
        "FP": fp,
        "OFP": ofp,
        "Skor S": s,
        "SV": (120 - nl) + abs(0.5 - sac) + (120 - bicnl) + abs(0.5 - bic),
    })
    return rep


def parse_sbox_text(text: str) -> np.ndarray:
    tokens = text.replace(",", " ").replace(";", " ").split()
    vals = [int(t, 16) if t.lower().startswith("0x") else int(t) for t in tokens]
    if len(vals) != 256:
        raise ValueError(f"Butuh tepat 256 angka, ditemukan {len(vals)}.")
    return np.array(vals, dtype=np.int64)


def inverse(S) -> np.ndarray:
    """Inverse S-box: S_inv[S[x]] = x."""
    S = np.asarray(S)
    inv = np.zeros(256, dtype=np.int64)
    inv[S] = X
    return inv
