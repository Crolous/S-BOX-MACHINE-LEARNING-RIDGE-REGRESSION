"""
citra.py
Enkripsi gambar (RGB atau grayscale) dengan cipher SPN-128 mode CBC dan uji statistiknya.

- Ukuran gambar diubah supaya sisi terpanjang <= batas yang dipilih, perbandingan sisi tetap,
  dan lebar kelipatan 16, sehingga jumlah byte selalu kelipatan 16 (tanpa padding).
  Akibatnya gambar cipher punya ukuran yang sama persis dengan gambar asli dan bisa
  disimpan sebagai PNG, lalu didekripsi lagi dari file itu.
- Uji: entropi, chi-square histogram, korelasi piksel bertetangga (H/V/D), NPCR/UACI untuk
  sensitivitas plaintext dan kunci (nilai kritis Wu dkk., 2011), serta MSE/PSNR dekripsi.
"""
from __future__ import annotations

import io
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy.stats import chi2, norm

import spn_cipher as sc

ALPHA = 0.05
CHI2_THRESHOLD = float(chi2.ppf(1 - ALPHA, 255))   # 293,25


# ----------------------------------------------------------------------------
# Gambar contoh (dibuat dengan kode)
# ----------------------------------------------------------------------------
def _scene(w: int, h: int) -> Image.Image:
    y, x = np.mgrid[0:h, 0:w] / max(h, w)
    r = 200 - 90 * y
    g = 170 + 60 * x
    b = 230 - 80 * x * y
    img = np.stack([r, g, b], -1)
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.ellipse([w * 0.42, h * 0.18, w * 0.88, h * 0.7], fill=(217, 119, 87), outline=(60, 40, 30), width=max(2, w // 64))
    d.rectangle([w * 0.1, h * 0.12, w * 0.4, h * 0.45], fill=(31, 30, 29))
    d.polygon([(w * 0.08, h * 0.92), (w * 0.35, h * 0.55), (w * 0.62, h * 0.92)], fill=(106, 155, 204))
    return im


def _gradient(w: int, h: int) -> Image.Image:
    y, x = np.mgrid[0:h, 0:w] / max(h, w)
    r = 128 + 100 * np.sin(5 * x)
    g = 128 + 100 * np.cos(4 * y)
    b = 128 + 100 * np.sin(3 * (x + y))
    return Image.fromarray(np.clip(np.stack([r, g, b], -1), 0, 255).astype(np.uint8))


def _checker(w: int, h: int) -> Image.Image:
    k = max(1, max(w, h) // 8)
    y, x = np.mgrid[0:h, 0:w] // k
    m = ((x + y) % 2 == 0)
    img = np.where(m[..., None], np.array([240, 236, 225]), np.array([31, 30, 29]))
    return Image.fromarray(img.astype(np.uint8))


PRESETS = {"Bentuk berwarna": _scene, "Gradien warna": _gradient, "Papan catur": _checker}


def fit_size(w: int, h: int, max_side: int) -> tuple[int, int]:
    s = min(1.0, max_side / max(w, h))
    nw = max(16, int(round(w * s / 16)) * 16)
    nh = max(16, int(round(h * s)))
    return nw, nh


def prepare(im: Image.Image, max_side: int, color: bool) -> np.ndarray:
    im = im.convert("RGB" if color else "L")
    nw, nh = fit_size(im.width, im.height, max_side)
    if (nw, nh) != im.size:
        im = im.resize((nw, nh), Image.LANCZOS)
    return np.array(im, dtype=np.uint8)


def preset(name: str, max_side: int, color: bool) -> np.ndarray:
    return prepare(PRESETS[name](max_side, max_side), max_side, color)


def load_upload(data: bytes, max_side: int, color: bool) -> np.ndarray:
    return prepare(Image.open(io.BytesIO(data)), max_side, color)


def to_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def read_cipher_png(data: bytes) -> np.ndarray:
    im = Image.open(io.BytesIO(data))
    if im.mode not in ("RGB", "L"):
        raise ValueError(f"Mode gambar {im.mode} tidak didukung; unggah PNG cipher dari aplikasi ini.")
    arr = np.array(im, dtype=np.uint8)
    if arr.size % 16:
        raise ValueError("Ukuran gambar bukan kelipatan 16 byte; pastikan ini PNG cipher dari aplikasi ini.")
    return arr


# ----------------------------------------------------------------------------
# Enkripsi dan dekripsi
# ----------------------------------------------------------------------------
def encrypt(img: np.ndarray, sbox, key: bytes, iv: bytes) -> np.ndarray:
    ct = sc.SPNCipher(key, sbox).encrypt_cbc(img.tobytes(), iv, pad=False)
    return np.frombuffer(ct, dtype=np.uint8).reshape(img.shape)


def decrypt(cimg: np.ndarray, sbox, key: bytes, iv: bytes) -> np.ndarray:
    pt = sc.SPNCipher(key, sbox).decrypt_cbc(cimg.tobytes(), iv, pad=False)
    return np.frombuffer(pt, dtype=np.uint8).reshape(cimg.shape)


# ----------------------------------------------------------------------------
# Uji statistik
# ----------------------------------------------------------------------------
def channels(img: np.ndarray) -> list[np.ndarray]:
    return [img] if img.ndim == 2 else [img[..., i] for i in range(img.shape[2])]


def histogram(ch: np.ndarray) -> np.ndarray:
    return np.bincount(ch.ravel(), minlength=256)


def entropy(img: np.ndarray) -> float:
    """Rata-rata entropi Shannon per kanal (ideal 8)."""
    vals = []
    for ch in channels(img):
        p = histogram(ch) / ch.size
        p = p[p > 0]
        vals.append(float(-(p * np.log2(p)).sum()))
    return float(np.mean(vals))


def chi_square(img: np.ndarray) -> float:
    """Chi-square histogram terbesar di antara kanal (lulus jika < 293,25)."""
    out = []
    for ch in channels(img):
        e = ch.size / 256
        out.append(float(((histogram(ch) - e) ** 2 / e).sum()))
    return max(out)


def correlation(img: np.ndarray) -> dict:
    """Koefisien korelasi piksel bertetangga, dirata-rata atas kanal (ideal mendekati 0)."""
    res = {"Horizontal": [], "Vertikal": [], "Diagonal": []}
    for ch in channels(img):
        a = ch.astype(np.float64)
        for k, (u, v) in {"Horizontal": (a[:, :-1], a[:, 1:]), "Vertikal": (a[:-1, :], a[1:, :]),
                          "Diagonal": (a[:-1, :-1], a[1:, 1:])}.items():
            u, v = u.ravel(), v.ravel()
            res[k].append(0.0 if u.std() == 0 or v.std() == 0 else float(np.corrcoef(u, v)[0, 1]))
    return {k: float(np.mean(v)) for k, v in res.items()}


def npcr(a: np.ndarray, b: np.ndarray) -> float:
    return float((a != b).mean() * 100)


def uaci(a: np.ndarray, b: np.ndarray) -> float:
    return float((np.abs(a.astype(int) - b.astype(int)) / 255).mean() * 100)


def wu_thresholds(n_values: int, alpha: float = ALPHA) -> dict:
    """Nilai kritis NPCR dan interval UACI (Wu, Noonan & Agaian, 2011) untuk n_values byte 8-bit."""
    F = 255
    z = norm.ppf(1 - alpha)
    npcr_star = (F - z * np.sqrt(F / n_values)) / (F + 1) * 100
    mu = (F + 2) / (3 * F + 3)
    sigma = np.sqrt((F + 2) * (F ** 2 + 2 * F + 3) / (18 * (F + 1) ** 2 * n_values * F))
    z2 = norm.ppf(1 - alpha / 2)
    return {"NPCR*": float(npcr_star), "UACI-": float((mu - z2 * sigma) * 100), "UACI+": float((mu + z2 * sigma) * 100)}


IDEAL_NPCR = 255 / 256 * 100
IDEAL_UACI = 257 / 768 * 100


def mse_psnr(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    mse = float(((a.astype(float) - b.astype(float)) ** 2).mean())
    return mse, (float("inf") if mse == 0 else float(10 * np.log10(255 ** 2 / mse)))


def analyze(img: np.ndarray, sbox, key: bytes, iv: bytes) -> dict:
    t = time.perf_counter()
    c = encrypt(img, sbox, key, iv)
    t_enc = (time.perf_counter() - t) * 1000
    dec = decrypt(c, sbox, key, iv)
    img2 = img.copy()
    img2.flat[0] = (int(img2.flat[0]) + 1) % 256          # ubah 1 nilai pada piksel pertama
    c_pt = encrypt(img2, sbox, key, iv)
    key2 = key[:-1] + bytes([key[-1] ^ 1])                 # balik 1 bit kunci
    c_key = encrypt(img, sbox, key2, iv)
    mse, psnr = mse_psnr(img, dec)
    return {"cipher": c, "decrypted": dec, "time_ms": t_enc,
            "entropy": entropy(c), "chi2": chi_square(c), "corr": correlation(c),
            "npcr_pt": npcr(c, c_pt), "uaci_pt": uaci(c, c_pt),
            "npcr_key": npcr(c, c_key), "uaci_key": uaci(c, c_key),
            "mse": mse, "psnr": psnr, "lossless": bool((dec == img).all())}


def summary_rows(img: np.ndarray, results: dict) -> list[dict]:
    th = wu_thresholds(img.size)
    ok = lambda b: "Lulus" if b else "Tidak lulus"
    rows = []

    def row(name, plain, fn):
        r = {"Uji": name, "Gambar asli": plain}
        for label, res in results.items():
            r[label] = fn(res)
        rows.append(r)

    row("Entropi (ideal 8)", f"{entropy(img):.4f}", lambda r: f"{r['entropy']:.4f}")
    cp = chi_square(img)
    row(f"Chi-square histogram (< {CHI2_THRESHOLD:.2f})", f"{cp:,.0f} · {ok(cp < CHI2_THRESHOLD)}",
        lambda r: f"{r['chi2']:.1f} · {ok(r['chi2'] < CHI2_THRESHOLD)}")
    pc = correlation(img)
    for k in ("Horizontal", "Vertikal", "Diagonal"):
        row(f"Korelasi {k.lower()} (ideal 0)", f"{pc[k]:+.4f}", lambda r, k=k: f"{r['corr'][k]:+.4f}")
    row(f"NPCR plaintext (≥ {th['NPCR*']:.3f}%)", "–", lambda r: f"{r['npcr_pt']:.4f}% · {ok(r['npcr_pt'] >= th['NPCR*'])}")
    row(f"UACI plaintext ({th['UACI-']:.2f}–{th['UACI+']:.2f}%)", "–",
        lambda r: f"{r['uaci_pt']:.4f}% · {ok(th['UACI-'] <= r['uaci_pt'] <= th['UACI+'])}")
    row(f"NPCR kunci (≥ {th['NPCR*']:.3f}%)", "–", lambda r: f"{r['npcr_key']:.4f}% · {ok(r['npcr_key'] >= th['NPCR*'])}")
    row(f"UACI kunci ({th['UACI-']:.2f}–{th['UACI+']:.2f}%)", "–",
        lambda r: f"{r['uaci_key']:.4f}% · {ok(th['UACI-'] <= r['uaci_key'] <= th['UACI+'])}")

    def dec(r):
        p = "∞" if r["psnr"] == float("inf") else f"{r['psnr']:.1f} dB"
        return f"MSE {r['mse']:.1f} · PSNR {p} · {ok(r['lossless'])}"
    row("Dekripsi tanpa kehilangan (MSE / PSNR)", "–", dec)
    row("Waktu enkripsi", "–", lambda r: f"{r['time_ms']:.0f} ms")
    return rows


def multi_key_test(img: np.ndarray, sbox, iv: bytes, n_keys: int = 20) -> dict:
    th = wu_thresholds(img.size)
    img2 = img.copy()
    img2.flat[0] = (int(img2.flat[0]) + 1) % 256
    n_vals, u_vals = [], []
    for k in range(n_keys):
        key = sc.key_from_text(f"kunci-uji-{k}")
        a, b = encrypt(img, sbox, key, iv), encrypt(img2, sbox, key, iv)
        n_vals.append(npcr(a, b))
        u_vals.append(uaci(a, b))
    n_vals, u_vals = np.array(n_vals), np.array(u_vals)
    return {"NPCR rata-rata (%)": float(n_vals.mean()),
            "NPCR lulus (%)": float((n_vals >= th["NPCR*"]).mean() * 100),
            "UACI rata-rata (%)": float(u_vals.mean()),
            "UACI lulus (%)": float(((u_vals >= th["UACI-"]) & (u_vals <= th["UACI+"])).mean() * 100)}
