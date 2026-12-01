"""
eksperimen.py
Menjalankan seluruh eksperimen offline dan menyimpan hasilnya ke RESULT/ (dipakai aplikasi).
Pemakaian:  python eksperimen.py            (semua, sekitar 15-20 menit)
            python eksperimen.py cepat      (tanpa KNN dan Random Forest dalam pencarian)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

import konstruksi as k
import sbox_metrics as sm

OUT = Path(__file__).parent / "RESULT"
OUT.mkdir(exist_ok=True)
CEPAT = "cepat" in sys.argv


def log(*a):
    print(*a, flush=True)


def main():
    res = {}
    # 1. Dataset dan perbandingan model
    t = time.time()
    Xd, Yd, Gd = k.collect_dataset()
    log(f"1) Dataset: {len(Yd)} sampel pertukaran dari 8 lintasan ({time.time() - t:.1f} s)")
    spear, fitted = k.evaluate_models(Xd, Yd, Gd)
    w = k.ridge_weights(fitted["Ridge (regresi linear)"])
    log("   Spearman (lintasan uji):", {a: round(b, 3) for a, b in spear.items()})
    log("   Bobot Ridge:", np.round(w, 1))
    res["dataset"] = {"n_samples": int(len(Yd)), "n_trajectories": 8, "test_trajectories": [6, 7]}
    res["spearman"] = spear
    res["ridge_weights"] = w.tolist()
    res["manual_weights"] = k.MANUAL_WEIGHTS.tolist()

    # 2. Perbandingan pemandu pencarian (anggaran sama: 256 pasangan dihitung per langkah)
    log("2) Perbandingan pemandu pencarian (maks. 300 langkah)")
    runs = {}
    plans = [("Ridge (ML)", dict(guide="ml", weights=w), range(10)),
             ("Bobot manual", dict(guide="manual"), range(10)),
             ("Acak (tanpa panduan)", dict(guide="acak"), range(10))]
    if not CEPAT:
        plans += [("KNN (ML)", dict(guide="ml", model=fitted["KNN (k = 15)"]), range(3)),
                  ("Random Forest (ML)", dict(guide="ml", model=fitted["Random Forest"]), range(3))]
    for name, kw, seeds in plans:
        rows = []
        for sd in seeds:
            r = k.search(seed=100 + sd, max_steps=300, extra_steps=0, **kw)
            rows.append({"seed": 100 + sd, "reached_step": r["reached_step"], "time_s": round(r["time_s"], 2),
                         "history": r["history"]})
            log(f"   {name:22s} seed {100 + sd}: langkah {r['reached_step']}, {r['time_s']:.1f} s")
        runs[name] = rows
    res["guide_comparison"] = runs

    # 3. S-box final: pemandu Ridge, 20 seed, pilih yang terbaik
    log("3) Membangun kandidat S-box final dengan Ridge (20 seed)")
    cands = []
    for sd in range(20):
        r = k.build_sbox(seed=sd, guide="ml", weights=w)
        rep = sm.full_report(r["sbox"])
        key = (-rep["NL komponen"], rep["DU"], rep["Skor S"])
        cands.append((key, sd, r, rep))
        log(f"   seed {sd}: NLk {rep['NL komponen']} DU {rep['DU']} S {rep['Skor S']:.5f} c=0x{r['xor_const']:02X}")
    cands.sort(key=lambda c: c[0])
    _, sd, r, rep = cands[0]
    S = r["sbox"]
    res["final"] = {"seed": sd, "xor_const": r["xor_const"], "reached_step": r["reached_step"],
                    "sbox": [int(v) for v in S], "report": rep, "history": r["history"]}
    res["final_candidates"] = [{"seed": c[1], **{kk: c[3][kk] for kk in ("NL komponen", "DU", "Skor S")}} for c in cands]
    np.savetxt(OUT / "sbox_usulan.csv", S.reshape(16, 16), fmt="%d", delimiter=",")
    (OUT / "hasil_eksperimen.json").write_text(json.dumps(res, indent=1, default=float))
    log("Selesai. S-box final dari seed", sd, rep)


if __name__ == "__main__":
    main()
