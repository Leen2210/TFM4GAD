"""
Uji 2 (revisi pasca-sidang): metrik berambang dari skor yang disimpan main.py --save_scores.

Menjawab revisi D1-3 dan L2: accuracy, precision, recall, dan F1 seperti saat model dipakai
untuk memutuskan ulasan palsu atau asli. Metrik utama penelitian tetap ROC-AUC.

Aturan (disepakati 10 Desember 2026, sebelum run):
  - kelas positif = anomali (ulasan palsu)
  - aturan A (utama): ditandai palsu bila skor > 0,5, sama dengan predict() bawaan TabPFN
  - aturan B (cek ketahanan): per split, ambang yang memaksimalkan F1 pada 100 node validasi,
    diambil dari titik kurva precision-recall validasi (bila seri, ambang terendah),
    lalu dipakai apa adanya pada test (skor >= ambang ditandai palsu)
  - hanya F1 aturan A yang diuji berpasangan (IK95% dan Wilcoxon), pada pasangan Eksperimen 1
  - aturan B dilaporkan deskriptif (rata-rata selisih dan menang-kalah), tanpa uji
  - baseline kelas mayoritas ("tebak semua asli") dihitung langsung dari label test
  - tidak dipakai: ambang yang disetel di data test, dan ambang top-K (butuh label test)

Sebelum metrik dihitung, AUROC dan AUPRC per split dari skor yang disimpan dicocokkan dengan
log lama (paired_stats.LOG). Konfigurasi yang tidak cocok dilaporkan GAGAL dan tidak dipakai.

Jalankan dari root repo:
    python threshold_metrics.py                  # YelpChi, Uji 2
    python threshold_metrics.py --dataset comp   # FDCompCN, Uji 3

Untuk dataset selain YelpChi, cek reproduksi memakai log run yang sama (tidak ada log lama),
dan ditambah uji berpasangan ROC-AUC dan AUPRC karena itu metrik utama Uji 3.

Keluaran (folder --out, default "final_log/Uji 2" untuk yelp, "final_log/Uji 3" untuk comp):
    ringkasan_metrik.txt   cek reproduksi, tabel metrik, uji berpasangan F1
    metrik_per_split.csv   semua metrik per konfigurasi, split, dan aturan
    matriks_konfusi.csv    rata-rata TP, FP, FN, TN per konfigurasi (aturan A dan B)
"""

import argparse
import csv
import os

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from paired_stats import LOG, per_split, summarize

# (kunci, nama file skor, log pembanding untuk cek reproduksi, nama tampil)
KONFIGURASI_YELP = (
    ("raw", "tanpa_graf.npz", LOG["raw_100"], "TabPFNv2.5 tanpa graf"),
    ("TFM", "tfm4gad.npz", LOG["TFM_100"], "TFM4GAD"),
    ("A4", "ra_concat.npz", LOG["A4_100"], "RA concat (A4)"),
    ("mean", "ra_mean.npz", LOG["mean_100"], "RA mean"),
    ("max", "ra_max.npz", LOG["max_100"], "RA max"),
    ("hybrid", "ra_hybrid.npz", LOG["hybrid_100"], "RA hybrid"),
)

# Pasangan perbandingan Eksperimen 1, sama dengan paired_stats.py
PASANGAN_YELP = (
    ("A4", "TFM"), ("TFM", "raw"), ("A4", "raw"),
    ("A4", "hybrid"), ("A4", "max"), ("A4", "mean"),
    ("max", "mean"), ("mean", "TFM"),
)

# Uji 3: FDCompCN. Log pembanding = log run itu sendiri, disalin ke final_log/Uji 3/log/
KONFIGURASI_COMP = (
    ("raw", "comp_tanpa_graf.npz", "final_log/Uji 3/log/comp_uji3_raw.log", "TabPFNv2.5 tanpa graf"),
    ("TFM", "comp_tfm4gad.npz", "final_log/Uji 3/log/comp_uji3.log", "TFM4GAD"),
    ("A4", "comp_ra_concat.npz", "final_log/Uji 3/log/comp_ra_invest-provide-sale_concat_uji3.log",
     "RA concat"),
)
PASANGAN_COMP = (("A4", "TFM"), ("TFM", "raw"), ("A4", "raw"))

DATASET = {
    "yelp": {"folder": "final_log/Uji 2/skor", "out": "final_log/Uji 2", "konfigurasi": KONFIGURASI_YELP,
             "pasangan": PASANGAN_YELP, "mayoritas": "Tebak semua asli", "unit": "ulasan",
             "uji_auc": False},
    "comp": {"folder": "final_log/Uji 3/skor", "out": "final_log/Uji 3", "konfigurasi": KONFIGURASI_COMP,
             "pasangan": PASANGAN_COMP, "mayoritas": "Tebak semua bukan fraud", "unit": "perusahaan",
             "uji_auc": True},
}

AMBANG_A = 0.5
TOLERANSI_LOG = 0.005 + 1e-9  # log menulis 2 desimal


# ---------------------------------------------------------------------------
# Perhitungan
# ---------------------------------------------------------------------------
def muat_skor(path):
    d = np.load(path)
    y = d["y"].astype(int)
    n = int(d["n_splits"])
    splits = []
    for j in range(n):
        splits.append({
            "test_idx": d[f"test_idx_{j}"], "p_test": d[f"p_test_{j}"],
            "val_idx": d[f"val_idx_{j}"], "p_val": d[f"p_val_{j}"],
        })
    return y, splits


def metrik(y_true, pred):
    """Metrik dalam persen. Precision tidak terdefinisi (NaN) bila tidak ada yang ditandai palsu."""
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    prec = tp / (tp + fp) if tp + fp > 0 else np.nan
    rec = tp / (tp + fn) if tp + fn > 0 else np.nan
    if tp + fp == 0 or tp == 0:
        f1 = 0.0
    else:
        f1 = 2 * prec * rec / (prec + rec)
    return {
        "accuracy": 100 * (tp + tn) / len(y_true), "precision": 100 * prec,
        "recall": 100 * rec, "f1": 100 * f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def ambang_validasi(y_val, p_val):
    """Aturan B: ambang yang memaksimalkan F1 pada validasi. Bila seri, ambang terendah."""
    prec, rec, thr = precision_recall_curve(y_val, p_val)
    prec, rec = prec[:-1], rec[:-1]  # titik terakhir (recall 0) tidak punya ambang
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    return float(thr[int(np.argmax(f1))])


def label_buku(lo, hi, p):
    """Tiga label bagian 4.1."""
    ik = lo > 0 or hi < 0
    wil = p < 0.05
    if ik and wil:
        return "terdeteksi"
    if ik or wil:
        return "indikasi yang belum kuat"
    return "tidak terdeteksi"


def ringkas_pasangan(d):
    """summarize() dari paired_stats, dengan p = NaN bila semua selisih nol."""
    try:
        return summarize(d)
    except ValueError:
        return (d.mean(), d.std(ddof=1), np.nan, np.nan, int((d > 0).sum()), int((d < 0).sum()), np.nan)


# ---------------------------------------------------------------------------
# Laporan
# ---------------------------------------------------------------------------
class Laporan:
    def __init__(self):
        self.baris = []

    def __call__(self, teks=""):
        print(teks)
        self.baris.append(teks)

    def simpan(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.baris) + "\n")


def rata_sd(x):
    x = np.asarray(x, dtype=float)
    ok = x[~np.isnan(x)]
    if ok.size == 0:
        return "-"
    return f"{ok.mean():6.2f} ± {ok.std():5.2f}"  # SD ddof=0, sama dengan ringkasan di log


def tulis_csv(path, baris):
    if not baris:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(baris[0].keys()))
        w.writeheader()
        w.writerows(baris)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Uji 2: metrik berambang dari skor tersimpan")
    ap.add_argument("--dataset", type=str, default="yelp", choices=list(DATASET))
    ap.add_argument("--folder", type=str, default=None,
                    help="Folder berisi file .npz dari --save_scores (default menurut dataset)")
    ap.add_argument("--out", type=str, default=None, help="Folder keluaran (default menurut dataset)")
    args = ap.parse_args(argv)
    ds = DATASET[args.dataset]
    args.folder = args.folder or ds["folder"]
    args.out = args.out or ds["out"]
    KONFIGURASI, PASANGAN = ds["konfigurasi"], ds["pasangan"]
    os.makedirs(args.out, exist_ok=True)
    lap = Laporan()

    # ---- 1. Muat skor dan cek reproduksi ----
    lap("=" * 78)
    lap("1. Cek reproduksi: AUROC dan AUPRC per split dari skor tersimpan vs "
        + ("log lama" if args.dataset == "yelp" else "log run yang sama"))
    lap("=" * 78)
    data = {}
    for kunci, berkas, log_pembanding, nama in KONFIGURASI:
        path = os.path.join(args.folder, berkas)
        if not os.path.exists(path):
            lap(f"  [TIDAK ADA] {nama:24s} {path}")
            continue
        y, splits = muat_skor(path)
        if not os.path.exists(log_pembanding):
            lap(f"  [TIDAK ADA LOG] {nama:24s} {log_pembanding}")
            continue
        lama = per_split(log_pembanding)
        auroc = np.array([100 * roc_auc_score(y[s["test_idx"]], s["p_test"]) for s in splits])
        auprc = np.array([100 * average_precision_score(y[s["test_idx"]], s["p_test"]) for s in splits])
        ok_roc = np.abs(auroc - lama["AUROC"]) <= TOLERANSI_LOG
        ok_prc = np.abs(auprc - lama["AUPRC"]) <= TOLERANSI_LOG
        lolos = bool(ok_roc.all() and ok_prc.all() and len(splits) == 10)
        lap(f"  [{'COCOK' if lolos else 'GAGAL'}] {nama:24s} AUROC sama di {int(ok_roc.sum())}/10 split, "
            f"AUPRC sama di {int(ok_prc.sum())}/10 split (log: {log_pembanding})")
        if lolos:
            data[kunci] = (nama, y, splits)
        else:
            lap(f"           selisih AUROC terbesar {np.abs(auroc - lama['AUROC']).max():.4f}. "
                f"Konfigurasi ini TIDAK dipakai sampai penyebabnya ditemukan.")
    if not data:
        lap("Tidak ada konfigurasi yang lolos cek reproduksi.")
        lap.simpan(os.path.join(args.out, "ringkasan_metrik.txt"))
        return

    # ---- 2. Metrik per split ----
    baris_csv, per = [], {}
    ref = next(iter(data.values()))
    y_ref, splits_ref = ref[1], ref[2]
    for kunci, (nama, y, splits) in data.items():
        sama = all(np.array_equal(s["test_idx"], r["test_idx"]) and np.array_equal(s["val_idx"], r["val_idx"])
                   for s, r in zip(splits, splits_ref)) and np.array_equal(y, y_ref)
        if not sama:
            lap(f"  PERINGATAN: split atau label {nama} berbeda dari konfigurasi pertama. Perbandingan tidak sah.")
    mayoritas = []
    for j, s in enumerate(splits_ref, start=1):
        yt = y_ref[s["test_idx"]]
        m = metrik(yt, np.zeros_like(yt))
        mayoritas.append(m)
        baris_csv.append({"konfigurasi": ds["mayoritas"], "split": j, "aturan": "mayoritas",
                          "ambang": "", **{k: round(v, 4) if isinstance(v, float) else v
                                           for k, v in m.items()}})

    for kunci, (nama, y, splits) in data.items():
        per[kunci] = {"A": [], "B": [], "ambang_B": []}
        for j, s in enumerate(splits, start=1):
            yt, yv = y[s["test_idx"]], y[s["val_idx"]]
            mA = metrik(yt, (s["p_test"] > AMBANG_A).astype(int))
            thr = ambang_validasi(yv, s["p_val"])
            mB = metrik(yt, (s["p_test"] >= thr).astype(int))
            per[kunci]["A"].append(mA)
            per[kunci]["B"].append(mB)
            per[kunci]["ambang_B"].append(thr)
            for aturan, m, a in (("A", mA, AMBANG_A), ("B", mB, thr)):
                baris_csv.append({"konfigurasi": nama, "split": j, "aturan": aturan, "ambang": round(a, 6),
                                  **{k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}})
    tulis_csv(os.path.join(args.out, "metrik_per_split.csv"), baris_csv)

    def kolom(kunci, aturan, nama_m):
        return np.array([m[nama_m] for m in per[kunci][aturan]], dtype=float)

    # ---- 1b. Uji berpasangan ROC-AUC dan AUPRC (hanya dataset selain YelpChi) ----
    if ds["uji_auc"]:
        lap("")
        lap("=" * 78)
        lap("1b. ROC-AUC dan AUPRC (metrik utama), dari skor tersimpan. Rata-rata ± SD atas 10 split")
        lap("=" * 78)
        auc = {}
        for kunci, (nama, y, splits) in data.items():
            auc[kunci] = {
                "ROC-AUC": np.array([100 * roc_auc_score(y[s["test_idx"]], s["p_test"]) for s in splits]),
                "AUPRC": np.array([100 * average_precision_score(y[s["test_idx"]], s["p_test"]) for s in splits]),
            }
            lap(f"  {nama:24s} ROC-AUC {rata_sd(auc[kunci]['ROC-AUC'])}   AUPRC {rata_sd(auc[kunci]['AUPRC'])}")
        lap("")
        lap(f"  {'perbandingan':40s} {'metrik':8s} {'rata2':>7s} {'SD':>6s} {'IK95%':>18s} "
            f"{'menang-kalah':>13s} {'p Wilcoxon':>10s}  label")
        for metrik_ in ("ROC-AUC", "AUPRC"):
            for a, b in PASANGAN:
                if a not in data or b not in data:
                    continue
                d = auc[a][metrik_] - auc[b][metrik_]
                mean, sd, lo, hi, w, l, p = ringkas_pasangan(d)
                lap(f"  {data[a][0] + ' - ' + data[b][0]:40s} {metrik_:8s} {mean:+7.2f} {sd:6.2f} "
                    f"[{lo:+7.2f}; {hi:+7.2f}] {w:>6d}-{l:<6d} {p:>10.3f}  {label_buku(lo, hi, p)}")

    # ---- 3. Tabel aturan A ----
    lap("")
    lap("=" * 78)
    lap(f"2. Aturan A (utama): skor > 0,5 ditandai {'palsu' if ds['unit'] == 'ulasan' else 'fraud'}. Rata-rata ± SD atas 10 split, dalam persen")
    lap("=" * 78)
    lap(f"  {'konfigurasi':24s} {'accuracy':>15s} {'precision':>15s} {'recall':>15s} {'F1':>15s} {'ditandai':>9s}")
    acc_m = [m["accuracy"] for m in mayoritas]
    lap(f"  {ds['mayoritas']:24s} {rata_sd(acc_m):>15s} {'-':>15s} {rata_sd([0] * 10):>15s} "
        f"{rata_sd([0] * 10):>15s} {0:>9d}")
    baris_km = []
    for kunci, (nama, _, _) in data.items():
        ditandai = np.mean([m["tp"] + m["fp"] for m in per[kunci]["A"]])
        lap(f"  {nama:24s} {rata_sd(kolom(kunci, 'A', 'accuracy')):>15s} "
            f"{rata_sd(kolom(kunci, 'A', 'precision')):>15s} {rata_sd(kolom(kunci, 'A', 'recall')):>15s} "
            f"{rata_sd(kolom(kunci, 'A', 'f1')):>15s} {ditandai:>9.0f}")
        n_nan = int(np.isnan(kolom(kunci, "A", "precision")).sum())
        if n_nan:
            lap(f"    catatan: precision tidak terdefinisi di {n_nan} split (tidak ada yang ditandai palsu)")
        for aturan in ("A", "B"):
            baris_km.append({"konfigurasi": nama, "aturan": aturan,
                             **{k: round(float(np.mean([m[k] for m in per[kunci][aturan]])), 1)
                                for k in ("tp", "fp", "fn", "tn")}})
    tulis_csv(os.path.join(args.out, "matriks_konfusi.csv"), baris_km)
    lap(f"  ditandai = rata-rata jumlah {ds['unit']} test yang ditandai {'palsu' if ds['unit'] == 'ulasan' else 'fraud'}, "
        f"dari {len(splits_ref[0]['test_idx'])} {ds['unit']} test per split")

    # ---- 4. Tabel aturan B ----
    lap("")
    lap("=" * 78)
    lap("3. Aturan B (cek ketahanan): ambang dari validasi. Rata-rata ± SD atas 10 split")
    lap("=" * 78)
    lap(f"  {'konfigurasi':24s} {'precision':>15s} {'recall':>15s} {'F1':>15s} {'ambang (min-maks)':>20s}")
    for kunci, (nama, _, _) in data.items():
        a = per[kunci]["ambang_B"]
        lap(f"  {nama:24s} {rata_sd(kolom(kunci, 'B', 'precision')):>15s} "
            f"{rata_sd(kolom(kunci, 'B', 'recall')):>15s} {rata_sd(kolom(kunci, 'B', 'f1')):>15s} "
            f"{min(a):>9.4f}-{max(a):<9.4f}")

    # ---- 5. Uji berpasangan F1 aturan A ----
    lap("")
    lap("=" * 78)
    lap("4. Uji berpasangan F1 aturan A (pasangan Eksperimen 1), selisih dalam poin persen")
    lap("=" * 78)
    lap(f"  {'perbandingan':40s} {'rata2':>7s} {'SD':>6s} {'IK95%':>18s} {'menang-kalah':>13s} "
        f"{'p Wilcoxon':>10s}  label")
    for a, b in PASANGAN:
        if a not in data or b not in data:
            continue
        d = kolom(a, "A", "f1") - kolom(b, "A", "f1")
        mean, sd, lo, hi, w, l, p = ringkas_pasangan(d)
        lap(f"  {data[a][0] + ' - ' + data[b][0]:40s} {mean:+7.2f} {sd:6.2f} "
            f"[{lo:+7.2f}; {hi:+7.2f}] {w:>6d}-{l:<6d} {p:>10.3f}  {label_buku(lo, hi, p)}")

    # ---- 6. Aturan B deskriptif ----
    lap("")
    lap("=" * 78)
    lap("5. Cek ketahanan F1 aturan B (deskriptif, tanpa uji)")
    lap("=" * 78)
    for a, b in PASANGAN:
        if a not in data or b not in data:
            continue
        d = kolom(a, "B", "f1") - kolom(b, "B", "f1")
        arah_A = np.sign(np.mean(kolom(a, "A", "f1") - kolom(b, "A", "f1")))
        sama_arah = "searah dengan aturan A" if np.sign(d.mean()) == arah_A else "BERLAWANAN dengan aturan A"
        lap(f"  {data[a][0] + ' - ' + data[b][0]:40s} rata-rata {d.mean():+7.2f}, "
            f"menang-kalah {int((d > 0).sum())}-{int((d < 0).sum())}, {sama_arah}")

    lap("")
    lap(f"Baseline kelas mayoritas: accuracy {rata_sd(acc_m)} pada test. "
        f"Accuracy model mana pun dibaca relatif terhadap angka ini.")
    lap.simpan(os.path.join(args.out, "ringkasan_metrik.txt"))
    print(f"\nSemua keluaran ada di folder: {args.out}")


if __name__ == "__main__":
    main()