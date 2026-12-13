"""
Uji 5 (revisi pasca-sidang): isi blok X_nbr sebelum dan sesudah pemisahan relasi.

Menjawab revisi L1 dan D1-1: memperlihatkan isi kolom yang diterima TabPFN untuk beberapa
ulasan nyata, pada TFM4GAD (satu blok dari graf gabungan) dan RA-TFM4GAD (satu blok per relasi).

Skrip ini memanggil fungsi yang sama dengan pipeline: load_data_hetero() dan augment.py milik
TabPFN-RA/ra-tfm4gad. Fungsi augment_node_features() di sana identik dengan milik
TabPFN/tfm4gad (hanya beda komentar). Cache PageRank dan LapPE yang sama ikut terpakai,
jadi angka yang ditampilkan sama dengan yang dipakai saat run. Tidak ada kode lama yang diubah.

Jalankan dari root repo di dalam container:
    python tampil_blok_xnbr.py --data_dir /workspace/datasets

Keluaran (folder --out, default "final_log/Uji 5"):
    ringkasan_uji5.txt     peta kolom, cek otomatis, jumlah nol per blok, bobot normalisasi R-U-R
    fitur_tfm4gad.csv      114 kolom TFM4GAD untuk node contoh, dengan nama kolom
    fitur_ra.csv           306 kolom RA-TFM4GAD untuk node contoh, dengan nama kolom
    isi_blok.csv           format panjang: node, sumber, filter, fitur, nilai (untuk tabel/gambar buku)
    heatmap_blok_xnbr.png  draf gambar isi blok per node contoh (bila matplotlib tersedia)
    ringkasan_blok.csv     rata-rata nilai dan jumlah kolom nol per blok, per node, untuk kedua model
    strip_vektor_penuh.png draf gambar seluruh kolom yang masuk ke TabPFN (114 lawan 306), per node
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

AKAR = os.path.dirname(os.path.abspath(__file__))
RA_DIR = os.path.join(AKAR, "TabPFN-RA", "ra-tfm4gad")
FILTER = ("low", "band", "high")   # urutan theta i = 0, 1, 2 dari calculate_theta(d=2)
NAMA_RELASI = {"rur": "R-U-R", "rtr": "R-T-R", "rsr": "R-S-R"}
NODE_DEFAULT = ((6123, "anomali_bertetangga_RUR"), (5979, "anomali_terisolasi_RUR"),
                (43, "normal_bertetangga_RUR"), (3, "normal_terisolasi_RUR"))
# |nilai| di bawah ini dihitung nol. Sisa pembulatan float32 pada node contoh paling besar ~9e-7,
# nilai nyata terkecil ~1,2e-5 (dicek terhadap implementasi float64), jadi ambang ada di celah itu.
TOL_NOL = 5e-6


# ---------------------------------------------------------------------------
# Hitung (DGL dan torch, sama dengan pipeline)
# ---------------------------------------------------------------------------
def hitung(data_dir, node_contoh):
    sys.path.insert(0, RA_DIR)
    from augment import augment_node_features, augment_node_features_ra, calculate_theta
    from dataloader import load_data_hetero
    from misc import get_training_config

    conf = get_training_config("yelp", config_path=os.path.join(RA_DIR, "icl.conf.yaml"))
    root = Path(data_dir).expanduser().resolve()
    for key in ("pagerank", "laplacian_pe"):  # sama dengan main.py: cache di dalam data_dir
        if key in conf["augmentation"] and "cache_dir" in conf["augmentation"][key]:
            conf["augmentation"][key]["cache_dir"] = os.path.join(root, conf["augmentation"][key]["cache_dir"])
    aug = conf["augmentation"]

    g, rel_graphs, x, y, *_ = load_data_hetero("yelp", root=str(root), relations=None, verbose_fn=print)
    f_tfm = augment_node_features(g, x, aug)
    f_ra = augment_node_features_ra(homo_graph=g, rel_graphs=rel_graphs, base_feat=x, conf=aug,
                                    merge_op="concat", verbose_fn=print)

    tetangga = {}
    for i in node_contoh:
        tetangga[i] = {"gabungan": [int(v) for v in g.predecessors(i).numpy() if v != i]}
        for r, gr in rel_graphs:
            tetangga[i][r] = [int(v) for v in gr.predecessors(i).numpy() if v != i]

    rur = dict(rel_graphs)["rur"]
    s, d = rur.edges()
    s, d = s.numpy(), d.numpy()
    pasangan_rur = np.stack([s[s < d], d[s < d]], axis=1)

    return {
        "x": x.numpy(), "y": y.numpy().astype(int).ravel(),
        "tfm": f_tfm.numpy(), "ra": f_ra.numpy(),
        "deg_gab": g.in_degrees().numpy(),
        "deg_rel": {r: gr.in_degrees().numpy() for r, gr in rel_graphs},
        "relasi": [r for r, _ in rel_graphs],
        "num_layers": aug["neighbor"]["num_layers"], "k_lap": aug["laplacian_pe"]["k"],
        "theta0": float(calculate_theta(d=aug["neighbor"]["num_layers"])[0][0]),
        "tetangga": tetangga, "pasangan_rur": pasangan_rur,
    }


# ---------------------------------------------------------------------------
# Susun dan laporkan (numpy saja)
# ---------------------------------------------------------------------------
def nama_kolom(n_fitur, blok, k_lap):
    kolom = [f"{b}_{flt}_f{j}" for b in blok for flt in FILTER for j in range(n_fitur)]
    return kolom + ["derajat_log", "pagerank_log"] + [f"lap{k}" for k in range(k_lap)]


def potong_blok(baris, n_fitur, blok):
    """Pecah satu baris fitur menjadi {blok: matriks (3 filter x n_fitur)}."""
    lebar = len(FILTER) * n_fitur
    return {b: baris[i * lebar:(i + 1) * lebar].reshape(len(FILTER), n_fitur) for i, b in enumerate(blok)}


class Laporan:
    def __init__(self):
        self.baris = []

    def __call__(self, teks=""):
        print(teks)
        self.baris.append(teks)

    def simpan(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.baris) + "\n")


def tulis_csv(path, header, baris):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(baris)


def laporkan(h, contoh, out):
    x, y, tfm, ra = h["x"], h["y"], h["tfm"], h["ra"]
    n_fitur, rel, k_lap = x.shape[1], h["relasi"], h["k_lap"]
    lap = Laporan()
    ok_semua = True

    def cek(nama, lolos, ket=""):
        nonlocal ok_semua
        ok_semua &= bool(lolos)
        lap(f"  [{'OK' if lolos else 'GAGAL'}] {nama} {ket}")

    lebar = len(FILTER) * n_fitur
    lap("=" * 78)
    lap("1. Peta kolom")
    lap("=" * 78)
    lap(f"  TFM4GAD ({tfm.shape[1]} kolom): gabungan low 0-{n_fitur - 1}, band {n_fitur}-{2 * n_fitur - 1}, "
        f"high {2 * n_fitur}-{lebar - 1}, derajat {lebar}, PageRank {lebar + 1}, LapPE {lebar + 2}-{tfm.shape[1] - 1}")
    for i, r in enumerate(rel):
        lap(f"  RA blok {NAMA_RELASI.get(r, r)}: kolom {i * lebar}-{(i + 1) * lebar - 1} "
            f"(low, band, high masing-masing {n_fitur} kolom)")
    lap(f"  RA ({ra.shape[1]} kolom): derajat {len(rel) * lebar}, PageRank {len(rel) * lebar + 1}, "
        f"LapPE {len(rel) * lebar + 2}-{ra.shape[1] - 1}")

    lap("")
    lap("=" * 78)
    lap("2. Cek otomatis")
    lap("=" * 78)
    cek("dimensi TFM4GAD 114", tfm.shape[1] == lebar + 2 + k_lap == 114, f"({tfm.shape[1]})")
    cek("dimensi RA 306", ra.shape[1] == len(rel) * lebar + 2 + k_lap == 306, f"({ra.shape[1]})")
    cek("jumlah filter = num_layers + 1", len(FILTER) == h["num_layers"] + 1)
    cek("kolom derajat, PageRank, LapPE identik di TFM4GAD dan RA",
        np.allclose(tfm[:, lebar:], ra[:, len(rel) * lebar:]))
    for i, r in enumerate(rel):
        iso = h["deg_rel"][r] == 1  # hanya self-loop
        b = ra[iso, i * lebar:(i + 1) * lebar].reshape(-1, len(FILTER), n_fitur)
        nol = np.abs(b[:, 1:, :]).max() if iso.any() else 0.0
        low = np.abs(b[:, 0, :] - h["theta0"] * x[iso]).max() if iso.any() else 0.0
        cek(f"{NAMA_RELASI.get(r, r)}: node terisolasi ({int(iso.sum())}) band & high = 0", nol == 0,
            f"(maks |nilai| {nol:.2e})")
        cek(f"{NAMA_RELASI.get(r, r)}: node terisolasi low = {h['theta0']:g} x fitur sendiri", low < 1e-4,
            f"(maks selisih {low:.2e})")

    p = h["pasangan_rur"]
    dg, dr = h["deg_gab"].astype(float), h["deg_rel"]["rur"].astype(float)
    rasio = np.sqrt(dg[p[:, 0]] * dg[p[:, 1]] / (dr[p[:, 0]] * dr[p[:, 1]]))
    q1, med, q3 = np.percentile(rasio, [25, 50, 75])
    cek("rasio peredaman R-U-R sama dengan buku (median 20,05; IQR 11,42-36,08)",
        round(med, 2) == 20.05 and round(q1, 2) == 11.42 and round(q3, 2) == 36.08,
        f"(n={len(rasio)}, median {med:.2f}, IQR {q1:.2f}-{q3:.2f})")

    lap("")
    lap("=" * 78)
    lap(f"3. Node contoh: jumlah kolom bernilai nol (|nilai| < {TOL_NOL:g}) per blok (dari 96)")
    lap("=" * 78)
    lap(f"  {'node':>6s} {'kelompok':26s} {'label':>5s} {'gabungan':>9s} "
        + " ".join(f"{NAMA_RELASI.get(r, r):>7s}" for r in rel))
    blok_ra = rel
    baris_panjang, baris_tfm, baris_ra = [], [], []
    for i, kel in contoh:
        bt = potong_blok(tfm[i], n_fitur, ["gabungan"])
        br = potong_blok(ra[i], n_fitur, blok_ra)
        nol_t = int((np.abs(bt["gabungan"]) < TOL_NOL).sum())
        nol_r = [int((np.abs(br[r]) < TOL_NOL).sum()) for r in rel]
        lap(f"  {i:>6d} {kel:26s} {y[i]:>5d} {nol_t:>9d} " + " ".join(f"{v:>7d}" for v in nol_r))
        baris_tfm.append([i, kel, int(y[i])] + [float(v) for v in tfm[i]])
        baris_ra.append([i, kel, int(y[i])] + [float(v) for v in ra[i]])
        for j in range(n_fitur):
            baris_panjang.append([i, kel, int(y[i]), "asli", "-", f"f{j}", float(x[i, j])])
        for nama, blok in [("TFM4GAD gabungan", bt["gabungan"])] + \
                          [(f"RA {NAMA_RELASI.get(r, r)}", br[r]) for r in rel]:
            for a, flt in enumerate(FILTER):
                for j in range(n_fitur):
                    baris_panjang.append([i, kel, int(y[i]), nama, flt, f"f{j}", float(blok[a, j])])
    lap("  (nol juga muncul bila fitur asli bernilai nol, atau bila fitur node sama persis dengan")
    lap("   semua tetangganya, karena band dan high mengukur selisih dengan tetangga. Ambang dipakai")
    lap("   karena selisih nol bisa tersimpan sebagai sisa pembulatan kecil, bukan nol persis)")

    # Kemiripan blok gabungan TFM4GAD dengan tiap blok relasi RA (deskriptif, di luar buku)
    gab = tfm[:, :lebar]
    jarak = np.stack([np.abs(gab - ra[:, k * lebar:(k + 1) * lebar]).mean(axis=1) for k in range(len(rel))], axis=1)
    terdekat = np.bincount(jarak.argmin(axis=1), minlength=len(rel))
    lap("")
    lap("  Blok gabungan TFM4GAD paling mirip dengan blok relasi mana? (rata-rata |selisih| 96 kolom)")
    lap("  seluruh node: " + ", ".join(
        f"{NAMA_RELASI.get(r, r)} {100 * terdekat[k] / len(gab):.1f}%" for k, r in enumerate(rel)))
    for i, kel in contoh:
        lap(f"  node {i:>6d}: " + ", ".join(f"{NAMA_RELASI.get(r, r)} {jarak[i, k]:.3f}" for k, r in enumerate(rel)))

    lap("")
    lap("=" * 78)
    lap("4. Bobot normalisasi tetangga R-U-R node contoh: w = 1/sqrt(d_i d_j), derajat setelah praproses")
    lap("=" * 78)
    for i, kel in contoh:
        tt = h["tetangga"][i]
        lap(f"  node {i} ({kel}): tetangga " + ", ".join(
            f"{NAMA_RELASI.get(r, r)} {len(tt[r])}" for r in rel) + f", gabungan {len(tt['gabungan'])}")
        for j in tt["rur"]:
            w_sub = 1 / np.sqrt(dr[i] * dr[j])
            w_gab = 1 / np.sqrt(dg[i] * dg[j])
            lap(f"    pasangan ({i}, {j}), label tetangga {y[j]}: w di subgraf R-U-R {w_sub:.4f}, "
                f"w di graf gabungan {w_gab:.4f}, rasio {w_sub / w_gab:.2f}")

    tulis_csv(os.path.join(out, "fitur_tfm4gad.csv"), ["node", "kelompok", "label"] +
              nama_kolom(n_fitur, ["gabungan"], k_lap), baris_tfm)
    tulis_csv(os.path.join(out, "fitur_ra.csv"), ["node", "kelompok", "label"] +
              nama_kolom(n_fitur, rel, k_lap), baris_ra)
    tulis_csv(os.path.join(out, "isi_blok.csv"),
              ["node", "kelompok", "label", "sumber", "filter", "fitur", "nilai"], baris_panjang)
    ringkas_blok(h, contoh, out, lap)
    lap("")
    lap(f"  -> semua cek lolos: {ok_semua}")
    gambar(h, contoh, out, lap)
    gambar_vektor(h, contoh, out, lap)
    lap.simpan(os.path.join(out, "ringkasan_uji5.txt"))
    return ok_semua


def gambar(h, contoh, out, lap):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        lap(f"  [lewati gambar] {e}")
        return
    x, y, n_fitur, rel = h["x"], h["y"], h["x"].shape[1], h["relasi"]
    label_baris = ["asli"] + [f"gabungan {f}" for f in FILTER] + \
                  [f"{NAMA_RELASI.get(r, r)} {f}" for r in rel for f in FILTER]
    mats = []
    for i, _ in contoh:
        bt = potong_blok(h["tfm"][i], n_fitur, ["gabungan"])["gabungan"]
        br = potong_blok(h["ra"][i], n_fitur, rel)
        mats.append(np.vstack([x[i][None, :], bt] + [br[r] for r in rel]))
    vmax = max(np.abs(m).max() for m in mats)

    fig, axes = plt.subplots(len(mats), 1, figsize=(11, 4.2 * len(mats)))
    axes = np.atleast_1d(axes)
    for ax, m, (i, kel) in zip(axes, mats, contoh):
        im = ax.imshow(m, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto", interpolation="nearest")
        ax.set_yticks(range(len(label_baris)))
        ax.set_yticklabels(label_baris, fontsize=7)
        ax.set_xticks(range(0, n_fitur, 4))
        ax.set_xticklabels([f"f{j}" for j in range(0, n_fitur, 4)], fontsize=7)
        for batas in (0.5, 3.5) + tuple(3.5 + 3 * (k + 1) for k in range(len(rel) - 1)):
            ax.axhline(batas, color="black", lw=0.8)
        ax.set_title(f"Ulasan {i} ({kel}, label {y[i]}). Baris 2-4: TFM4GAD (graf gabungan). "
                     f"Baris 5-13: RA-TFM4GAD (satu blok per relasi)", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    fig.tight_layout()
    path = os.path.join(out, "heatmap_blok_xnbr.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    lap(f"  draf gambar disimpan ke {path}")


def peta_blok(n_fitur, blok, k_lap):
    """Potongan kolom (nama, awal, akhir) sesuai urutan masuk ke TabPFN."""
    segmen, a = [], 0
    for b in blok:
        for flt in FILTER:
            segmen.append((f"{NAMA_RELASI.get(b, b)} {flt}", a, a + n_fitur))
            a += n_fitur
    return segmen + [("derajat (log)", a, a + 1), ("PageRank (log)", a + 1, a + 2), ("LapPE", a + 2, a + 2 + k_lap)]


def ringkas_blok(h, contoh, out, lap):
    """Bagian 5 ringkasan dan ringkasan_blok.csv: rata-rata nilai dan jumlah kolom nol per blok."""
    n_fitur, rel, k_lap, y = h["x"].shape[1], h["relasi"], h["k_lap"], h["y"]
    baris = []
    lap("")
    lap("=" * 78)
    lap(f"5. Isi tiap blok yang masuk ke TabPFN: rata-rata nilai (jumlah kolom |nilai| < {TOL_NOL:g})")
    lap("=" * 78)
    lap(f"  {'kolom':>7s} {'blok':16s} " + "  ".join(f"{'node ' + str(i):>13s}" for i, _ in contoh))
    for nama_model, F, blok in (("TFM4GAD", h["tfm"], ["gabungan"]), ("RA-TFM4GAD", h["ra"], rel)):
        lap(f"  {nama_model} ({F.shape[1]} kolom)")
        for nama, a, b in peta_blok(n_fitur, blok, k_lap):
            sel = []
            for i, kel in contoh:
                v = F[i, a:b]
                rata, nol = float(v.mean()), int((np.abs(v) < TOL_NOL).sum())
                baris.append([nama_model, a, b - 1, nama, i, kel, int(y[i]), b - a, round(rata, 6), nol])
                sel.append(f"{rata:13.3f}" if b - a == 1 else f"{rata:8.3f} ({nol:>2d})")
            lap(f"  {a:>3d}-{b - 1:<3d} {nama:16s} " + "  ".join(sel))
    lap("  (blok satu kolom: nilainya langsung; derajat, PageRank, dan LapPE identik di kedua model)")
    tulis_csv(os.path.join(out, "ringkasan_blok.csv"),
              ["model", "kolom_awal", "kolom_akhir", "blok", "node", "kelompok", "label",
               "jumlah_kolom", "rata_rata", "jumlah_nol"], baris)


def gambar_vektor(h, contoh, out, lap, batas_warna=3.0):
    """Draf gambar seluruh kolom yang masuk ke TabPFN: satu strip TFM4GAD dan satu strip RA per node."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch, Rectangle
    except ImportError as e:
        lap(f"  [lewati gambar] {e}")
        return
    n_fitur, rel, k_lap, y = h["x"].shape[1], h["relasi"], h["k_lap"], h["y"]
    model = (("TFM4GAD", h["tfm"], ["gabungan"]), ("RA-TFM4GAD", h["ra"], rel))
    lebar = h["ra"].shape[1]
    warna_blok = {"low": "#fdd0a2", "band": "#c7e9c0", "high": "#dadaeb"}

    fig, axes = plt.subplots(len(contoh) + 1, 1, figsize=(13, 1.6 + 1.2 * len(contoh)), constrained_layout=True,
                             gridspec_kw={"height_ratios": [1.4] + [1] * len(contoh)})
    ax0 = axes[0]
    for r, (nama_model, F, blok) in enumerate(model):
        for nama, a, b in peta_blok(n_fitur, blok, k_lap):
            jenis = nama.split()[-1]
            warna = warna_blok.get(jenis, "#e0e0e0" if b - a < 3 else "#c6dbef")
            ax0.add_patch(Rectangle((a - 0.5, r - 0.4), b - a, 0.8, facecolor=warna, edgecolor="black", lw=0.6))
            if b - a >= k_lap:
                ax0.text((a + b - 1) / 2, r, nama, ha="center", va="center", fontsize=6.5)
        a = len(blok) * len(FILTER) * n_fitur
        ax0.text(a + 0.5, r - 0.5, "derajat, PageRank", ha="center", va="bottom", fontsize=5.5)
    ax0.set_xlim(-0.5, lebar - 0.5)
    ax0.set_ylim(1.6, -0.6)
    ax0.set_yticks([0, 1])
    ax0.set_yticklabels([f"{m} ({F.shape[1]})" for m, F, _ in model], fontsize=8)
    ax0.set_xticks([])
    for sisi in ("top", "right", "bottom", "left"):
        ax0.spines[sisi].set_visible(False)
    ax0.set_title("Peta kolom yang masuk ke TabPFN, urut dari kiri ke kanan", fontsize=9)

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("white")
    for ax, (i, kel) in zip(axes[1:], contoh):
        M = np.full((2, lebar), np.nan)
        M[0, :h["tfm"].shape[1]] = h["tfm"][i]
        M[1, :] = h["ra"][i]
        im = ax.imshow(M, cmap=cmap, vmin=-batas_warna, vmax=batas_warna, aspect="auto", interpolation="nearest")
        nol = np.where(np.abs(np.nan_to_num(M, nan=1.0)) < TOL_NOL, 1.0, np.nan)
        ax.imshow(nol, cmap=ListedColormap(["#6e6e6e"]), vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        for r, (_, F, blok) in enumerate(model):
            for _, a, b in peta_blok(n_fitur, blok, k_lap):
                ax.vlines(a - 0.5, r - 0.5, r + 0.5, color="black", lw=0.6)
            ax.vlines(F.shape[1] - 0.5, r - 0.5, r + 0.5, color="black", lw=0.6)
        ax.axhline(0.5, color="black", lw=0.6)
        ax.set_yticks([0, 1])
        ax.set_yticklabels([m for m, _, _ in model], fontsize=8)
        ax.set_xticks([])
        ax.set_title(f"Ulasan {i} ({kel}, label {y[i]})", fontsize=8.5)
    axes[-1].set_xticks(range(0, lebar, 25))
    axes[-1].tick_params(axis="x", labelsize=7)
    axes[-1].set_xlabel("indeks kolom", fontsize=8)
    cb = fig.colorbar(im, ax=list(axes[1:]), shrink=0.85, pad=0.01)
    cb.set_label(f"nilai kolom (dipotong ke ±{batas_warna:g}; PageRank sekitar -11)", fontsize=7)
    axes[-1].legend(handles=[Patch(facecolor="#6e6e6e", label=f"nol (|nilai| < {TOL_NOL:g})")],
                    loc="upper center", bbox_to_anchor=(0.5, -0.45), fontsize=7, frameon=False)
    path = os.path.join(out, "strip_vektor_penuh.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    lap(f"  draf gambar disimpan ke {path}")


def baca_contoh(path):
    if not os.path.exists(path):
        print(f"[info] {path} tidak ada, memakai node contoh default")
        return list(NODE_DEFAULT)
    with open(path, encoding="utf-8") as f:
        return [(int(b["node"]), b["kelompok"]) for b in csv.DictReader(f)]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Uji 5: isi blok X_nbr TFM4GAD dan RA-TFM4GAD")
    ap.add_argument("--data_dir", type=str, default="datasets")
    ap.add_argument("--contoh", type=str, default="final_log/Uji 4/contoh_node.csv",
                    help="Node contoh dari Uji 4")
    ap.add_argument("--out", type=str, default="final_log/Uji 5")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    contoh = baca_contoh(args.contoh)
    h = hitung(args.data_dir, [i for i, _ in contoh])
    if not laporkan(h, contoh, args.out):
        print("\nAda cek yang GAGAL. Kirim ringkasan_uji5.txt sebelum memakai angkanya.")
    print(f"\nSemua keluaran ada di folder: {args.out}")


if __name__ == "__main__":
    main()