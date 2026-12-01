"""
spn_cipher.py
Cipher blok demonstrasi "SPN-128" yang memakai S-box pilihan, TANPA polinomial / GF(2^8).

Struktur mengikuti kerangka AES (blok 128 bit, kunci 128 bit, 10 ronde):
    AddRoundKey -> [SubBytes -> ShiftRows -> Difusi -> AddRoundKey] x 9
                -> SubBytes -> ShiftRows -> AddRoundKey
Perbedaannya dengan AES:
  - MixColumns AES (perkalian di GF(2^8) modulo polinomial x^8+x^4+x^3+x+1) diganti
    lapisan difusi yang hanya memakai XOR dan rotasi bit:
        b_i = a_i XOR rotl(a_{i+1}, 1) XOR rotl(a_{i+2}, 3) XOR rotl(a_{i+3}, 5) XOR rotl(a_i, 2)
    Lapisan ini linear atas GF(2) (bit), bisa dibalik (rank 32), dan branch number-nya 4.
  - Konstanta ronde pada jadwal kunci memakai nomor ronde (1..10), bukan pangkat x di GF(2^8).

Cipher ini dibuat untuk menguji perilaku S-box dalam tugas kuliah, bukan untuk melindungi
data sungguhan.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np

ROT = (1, 3, 5, 2)  # rotasi untuk a_{i+1}, a_{i+2}, a_{i+3}, dan a_i


def _rotl8(x: int, r: int) -> int:
    return ((x << r) | (x >> (8 - r))) & 0xFF


def _diffuse_col(a: list[int]) -> list[int]:
    r1, r2, r3, r4 = ROT
    return [a[i] ^ _rotl8(a[(i + 1) % 4], r1) ^ _rotl8(a[(i + 2) % 4], r2)
            ^ _rotl8(a[(i + 3) % 4], r3) ^ _rotl8(a[i], r4) for i in range(4)]


def _matrix() -> np.ndarray:
    """Matriks biner 32x32 dari lapisan difusi (kolom j = keluaran untuk bit masukan j)."""
    M = np.zeros((32, 32), dtype=np.uint8)
    for j in range(32):
        a = [0, 0, 0, 0]
        a[j // 8] = 1 << (j % 8)
        out = _diffuse_col(a)
        for i in range(32):
            M[i, j] = (out[i // 8] >> (i % 8)) & 1
    return M


def _gf2_inverse(M: np.ndarray) -> np.ndarray:
    n = M.shape[0]
    A = np.concatenate([M % 2, np.eye(n, dtype=np.uint8)], axis=1)
    r = 0
    for c in range(n):
        piv = [i for i in range(r, n) if A[i, c]]
        if not piv:
            raise ValueError("Lapisan difusi tidak bisa dibalik.")
        A[[r, piv[0]]] = A[[piv[0], r]]
        for i in range(n):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        r += 1
    return A[:, n:]


def _tables(M: np.ndarray) -> list[list[int]]:
    """T[j][b] = hasil difusi (sebagai int 32-bit) bila byte ke-j kolom bernilai b dan lainnya 0."""
    T = [[0] * 256 for _ in range(4)]
    for j in range(4):
        for b in range(256):
            v = np.zeros(32, dtype=np.uint8)
            for k in range(8):
                v[8 * j + k] = (b >> k) & 1
            out = M.dot(v) % 2
            T[j][b] = int(sum(int(out[i]) << i for i in range(32)))
    return T


_M = _matrix()
_MI = _gf2_inverse(_M)
_T = _tables(_M)
_TI = _tables(_MI)
DIFFUSION_RANK = int(np.linalg.matrix_rank(_M.astype(float)))  # informasi saja

# ShiftRows seperti AES: state disusun kolom demi kolom (byte 4c..4c+3 = kolom c)
_SHIFT = [(i + 4 * (i % 4)) % 16 for i in range(16)]
_INV_SHIFT = [(i - 4 * (i % 4)) % 16 for i in range(16)]


def _mix(state: list[int], T) -> list[int]:
    out = [0] * 16
    for c in range(4):
        b = 4 * c
        w = T[0][state[b]] ^ T[1][state[b + 1]] ^ T[2][state[b + 2]] ^ T[3][state[b + 3]]
        out[b], out[b + 1], out[b + 2], out[b + 3] = w & 0xFF, (w >> 8) & 0xFF, (w >> 16) & 0xFF, w >> 24
    return out


class SPNCipher:
    ROUNDS = 10

    def __init__(self, key: bytes, sbox):
        if len(key) != 16:
            raise ValueError("Kunci harus 16 byte.")
        sbox = [int(v) for v in sbox]
        if sorted(sbox) != list(range(256)):
            raise ValueError("S-box harus bijektif (permutasi 0..255).")
        self.s = sbox
        self.si = [0] * 256
        for x, y in enumerate(sbox):
            self.si[y] = x
        self.rk = self._expand(key)

    def _expand(self, key: bytes) -> list[list[int]]:
        w = [list(key[i:i + 4]) for i in range(0, 16, 4)]
        for i in range(4, 4 * (self.ROUNDS + 1)):
            t = list(w[i - 1])
            if i % 4 == 0:
                t = t[1:] + t[:1]                      # rotasi kata
                t = [self.s[b] for b in t]             # substitusi dengan S-box
                t[0] ^= i // 4                         # konstanta ronde = nomor ronde
            w.append([a ^ b for a, b in zip(w[i - 4], t)])
        return [sum(w[4 * r:4 * r + 4], []) for r in range(self.ROUNDS + 1)]

    def encrypt_block(self, block: bytes) -> bytes:
        s = [b ^ k for b, k in zip(block, self.rk[0])]
        for r in range(1, self.ROUNDS):
            s = [self.s[b] for b in s]
            s = [s[_SHIFT[i]] for i in range(16)]
            s = _mix(s, _T)
            s = [b ^ k for b, k in zip(s, self.rk[r])]
        s = [self.s[b] for b in s]
        s = [s[_SHIFT[i]] for i in range(16)]
        return bytes(b ^ k for b, k in zip(s, self.rk[self.ROUNDS]))

    def decrypt_block(self, block: bytes) -> bytes:
        s = [b ^ k for b, k in zip(block, self.rk[self.ROUNDS])]
        s = [s[_INV_SHIFT[i]] for i in range(16)]
        s = [self.si[b] for b in s]
        for r in range(self.ROUNDS - 1, 0, -1):
            s = [b ^ k for b, k in zip(s, self.rk[r])]
            s = _mix(s, _TI)
            s = [s[_INV_SHIFT[i]] for i in range(16)]
            s = [self.si[b] for b in s]
        return bytes(b ^ k for b, k in zip(s, self.rk[0]))

    # ---------------- mode CBC ----------------
    def encrypt_cbc(self, data: bytes, iv: bytes, pad: bool = True) -> bytes:
        if pad:
            n = 16 - len(data) % 16
            data = data + bytes([n]) * n
        elif len(data) % 16:
            raise ValueError("Panjang data harus kelipatan 16 byte.")
        out, prev = [], iv
        for i in range(0, len(data), 16):
            prev = self.encrypt_block(bytes(a ^ b for a, b in zip(data[i:i + 16], prev)))
            out.append(prev)
        return b"".join(out)

    def decrypt_cbc(self, data: bytes, iv: bytes, pad: bool = True) -> bytes:
        if len(data) % 16:
            raise ValueError("Panjang ciphertext harus kelipatan 16 byte.")
        out, prev = [], iv
        for i in range(0, len(data), 16):
            blk = data[i:i + 16]
            out.append(bytes(a ^ b for a, b in zip(self.decrypt_block(blk), prev)))
            prev = blk
        pt = b"".join(out)
        if pad:
            n = pt[-1] if pt else 0
            if not 1 <= n <= 16 or pt[-n:] != bytes([n]) * n:
                raise ValueError("Padding tidak valid: kunci, IV, atau S-box berbeda.")
            pt = pt[:-n]
        return pt


def key_from_text(text: str) -> bytes:
    """Kata sandi -> kunci 16 byte (SHA-256, 16 byte pertama)."""
    return hashlib.sha256(text.encode()).digest()[:16]


def iv_from_text(text: str) -> bytes:
    """IV 16 byte diturunkan dari teks (supaya demo bisa diulang)."""
    return hashlib.sha256(("iv:" + text).encode()).digest()[:16]


def random_iv() -> bytes:
    return os.urandom(16)


def block_avalanche(sbox, key: bytes, block: bytes, rounds: int | None = None) -> float:
    """% bit ciphertext yang berubah saat 1 bit plaintext dibalik (rata-rata 128 posisi bit)."""
    c = SPNCipher(key, sbox)
    if rounds:
        c.ROUNDS = rounds
        c.rk = c._expand(key)
    base = int.from_bytes(c.encrypt_block(block), "big")
    tot = 0
    for i in range(128):
        fl = (int.from_bytes(block, "big") ^ (1 << i)).to_bytes(16, "big")
        tot += bin(base ^ int.from_bytes(c.encrypt_block(fl), "big")).count("1")
    return tot / (128 * 128) * 100
