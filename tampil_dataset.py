"""
Menampilkan dataset YelpChi persis seperti dimuat dari library.

Jalankan dari root repo di dalam container:
    python tampil_dataset.py --data_dir /workspace/datasets

Keluaran (folder --out, default "final_log/Uji 4"):
    ringkasan.txt              bentuk objek DGL, ringkasan node/label/edge per relasi, cek ke angka buku
    komposisi_split.csv        isi train/validasi/test per split + akurasi "tebak semua asli"
    statistik_fitur.csv        min, maks, rata-rata, SD tiap fitur, dan rata-rata per kelas
    contoh_node.csv            4 node contoh: label, derajat per relasi, 32 fitur (dipakai lagi di Uji 5)
    contoh_tetangga.csv        tetangga node contoh per relasi beserta labelnya
    subgraf_contoh.csv         edge subgraf kecil di sekitar node contoh pertama, per relasi
    subgraf_contoh.png         draf gambar subgraf (hanya bila matplotlib dan networkx tersedia)

"""

import argparse
import csv
import os

import numpy as np
import scipy.sparse as sp

# (kunci, nama etype di file hetero, nama di buku); urutan sama dengan RELATION_ORDER
RELASI = (("rur", "net_rur", "R-U-R"), ("rtr", "net_rtr", "R-T-R"), ("rsr", "net_rsr", "R-S-R"))

# Kolom split semi-supervised (n_anomalies = 20), sama dengan dataloader: masks[:, 10:]
KOLOM_SEMI = list(range(10, 20))

# Angka yang tertulis di buku (bagian 3.2.3 dan Tabel 3.2), dipakai sebagai pembanding otomatis.
# Format: nama -> (nilai di buku, jumlah desimal yang ditulis di buku)
ANGKA_BUKU = {
    "jumlah node": (45954, 0),
    "edge tak berarah R-U-R": (49315, 0),
    "edge tak berarah R-T-R": (573616, 0),
    "edge tak berarah R-S-R": (3402743, 0),
    "edge tak berarah graf gabungan": (3846979, 0),
    "jumlah edge tiga relasi": (4025674, 0),
    "pasangan di lebih dari satu relasi": (178695, 0),
    "pangsa edge R-U-R (%)": (1.2, 1),
    "pangsa edge R-T-R (%)": (14.2, 1),
    "pangsa edge R-S-R (%)": (84.5, 1),
    "H(r) R-U-R": (0.0036, 4),
    "H(r) R-T-R": (0.2407, 4),
    "H(r) R-S-R": (0.2278, 4),
    "H graf gabungan": (0.2269, 4),
    "node terisolasi R-U-R": (22123, 0),
    "node terisolasi R-T-R": (522, 0),
    "node terisolasi R-S-R": (40, 0),
    "rasio anomali dataset (%)": (14.53, 2),
    "rasio anomali, terisolasi di R-U-R (%)": (24.68, 2),
    "rasio anomali, bertetangga di R-U-R (%)": (5.11, 2),
    "rasio anomali, terisolasi di R-T-R (%)": (13.98, 2),
}

MAKS_TETANGGA_GAMBAR = 6   # tetangga per relasi yang digambar di subgraf contoh
MAKS_TETANGGA_CSV = 50     # tetangga per relasi yang ditulis ke contoh_tetangga.csv


# ---------------------------------------------------------------------------
# Muat data
# ---------------------------------------------------------------------------
def muat_gadbench(data_dir):
    """Muat file homogen dan hetero apa adanya (tanpa to_bidirected, tanpa self-loop).

    Nama file sama dengan dataloader RA-TFM4GAD: <data_dir>/yelp dan <data_dir>/hetero/yelp.
    """
    from dgl.data.utils import load_graphs

    g = load_graphs(os.path.join(data_dir, "yelp"))[0][0]
    gh = load_graphs(os.path.join(data_dir, "hetero", "yelp"))[0][0]
    return {
        "repr_homo": repr(g),
        "repr_hetero": repr(gh),
        "ndata_homo": {k: (tuple(v.shape), str(v.dtype)) for k, v in g.ndata.items()},
        "x": g.ndata["feature"].numpy(),
        "y": g.ndata["label"].numpy().astype(int).ravel(),
        "train": g.ndata["train_masks"].numpy().astype(bool),
        "val": g.ndata["val_masks"].numpy().astype(bool),
        "test": g.ndata["test_masks"].numpy().astype(bool),
        "homo": tuple(t.numpy() for t in g.edges()),
        "rel": {r: tuple(t.numpy() for t in gh.edges(etype=et)) for r, et, _ in RELASI},
        "x_hetero": gh.ndata["feature"].numpy(),
        "y_hetero": gh.ndata["label"].numpy().astype(int).ravel(),
    }


def bersihkan(src, dst, n):
    """Adjacency tak berarah, biner, tanpa self-loop (setara to_bidirected + remove_self_loop)."""
    src, dst = np.asarray(src), np.asarray(dst)
    bukan_loop = src != dst
    src, dst = src[bukan_loop], dst[bukan_loop]
    # int32 agar edge duplikat yang dijumlahkan tidak meluap sebelum diubah ke biner
    a = sp.coo_matrix((np.ones(len(src), dtype=np.int32), (src, dst)), shape=(n, n)).tocsr()
    a = ((a + a.T) > 0).astype(np.int8).tocsr()
    a.eliminate_zeros()
    return a


def tetangga(a, i):
    return a.indices[a.indptr[i]:a.indptr[i + 1]]


# ---------------------------------------------------------------------------
# Ringkasan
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


def cocok(nama, nilai, lap):
    """SAMA bila sama setelah dibulatkan seperti di buku, PEMBULATAN bila selisihnya
    hanya satu angka di desimal terakhir (misalnya 0,22695 ditulis 0,2269), selain itu BEDA."""
    acuan, des = ANGKA_BUKU[nama]
    nilai = float(nilai)
    if round(nilai, des) == acuan:
        status = "SAMA"
    elif abs(nilai - acuan) <= 10 ** (-des) + 1e-12:
        status = "PEMBULATAN"
    else:
        status = "BEDA"
    tampil = 0 if des == 0 else des + 2
    lap(f"  {nama:42s} {nilai:>14.{tampil}f}   buku {acuan:>12.{des}f}   {status}")
    return status != "BEDA"


def ringkasan(data, adj, lap):
    x, y = data["x"], data["y"]
    n = len(y)
    semua_sama = True

    lap("=" * 78)
    lap("1. Bentuk dataset seperti dimuat dari library (DGL, file GADBench)")
    lap("=" * 78)
    lap("File homogen <data_dir>/yelp:")
    lap("  " + data["repr_homo"].replace("\n", "\n  "))
    lap("File hetero <data_dir>/hetero/yelp:")
    lap("  " + data["repr_hetero"].replace("\n", "\n  "))
    lap("Isi ndata file homogen (nama: bentuk, tipe):")
    for k, (shape, dtype) in data["ndata_homo"].items():
        lap(f"  {k:12s} {str(shape):16s} {dtype}")
    lap("Kolom mask 0-9 = protokol fully-supervised (tidak dipakai).")
    lap("Kolom mask 10-19 = protokol semi-supervised 100 label (dipakai, sama dengan dataloader).")

    lap("")
    lap("Penjajaran file homogen dan hetero:")
    lap(f"  label sama persis : {np.array_equal(data['y_hetero'], y)}")
    lap(f"  fitur sama (allclose) : {np.allclose(data['x_hetero'], x)}")

    lap("")
    lap("=" * 78)
    lap("2. Node, fitur, dan label")
    lap("=" * 78)
    lap(f"  jumlah node {n}, jumlah fitur per node {x.shape[1]}, tipe fitur {x.dtype}")
    lap(f"  rentang nilai fitur [{x.min():.4f}; {x.max():.4f}]")
    n_anom = int((y == 1).sum())
    lap(f"  label 0 (ulasan asli/direkomendasikan) : {n - n_anom}")
    lap(f"  label 1 (ulasan palsu/tersaring)        : {n_anom}")
    semua_sama &= cocok("jumlah node", n, lap)
    semua_sama &= cocok("rasio anomali dataset (%)", 100 * n_anom / n, lap)

    lap("")
    lap("=" * 78)
    lap("3. Edge per relasi (tak berarah = pasangan unik tanpa self-loop)")
    lap("=" * 78)
    total_rel = 0
    lap(f"  {'relasi':10s} {'berarah di file':>16s} {'self-loop file':>15s} {'tak berarah':>12s} "
        f"{'bertetangga':>12s} {'terisolasi':>11s} {'H(r)':>7s}")
    for r, _, nama in RELASI:
        src, dst = data["rel"][r]
        a = adj[r]
        tri = sp.triu(a, 1).tocoo()
        deg = a.getnnz(axis=1)
        h = float((y[tri.row] != y[tri.col]).mean())
        total_rel += tri.nnz
        lap(f"  {nama:10s} {len(src):>16d} {int((src == dst).sum()):>15d} {tri.nnz:>12d} "
            f"{int((deg > 0).sum()):>12d} {int((deg == 0).sum()):>11d} {h:>7.4f}")
    src, dst = data["homo"]
    tri_g = sp.triu(adj["gabungan"], 1).tocoo()
    h_g = float((y[tri_g.row] != y[tri_g.col]).mean())
    deg_g = adj["gabungan"].getnnz(axis=1)
    lap(f"  {'gabungan':10s} {len(src):>16d} {int((src == dst).sum()):>15d} {tri_g.nnz:>12d} "
        f"{int((deg_g > 0).sum()):>12d} {int((deg_g == 0).sum()):>11d} {h_g:>7.4f}")

    gabung_ulang = ((adj["rur"] + adj["rtr"] + adj["rsr"]) > 0).astype(np.int8).tocsr()
    selisih = (gabung_ulang != adj["gabungan"]).nnz
    lap(f"  graf gabungan = gabungan tiga relasi? {selisih == 0} (entri berbeda: {selisih})")
    lap("  pangsa edge tiap relasi terhadap jumlah edge tiga relasi:")
    for r, _, nama in RELASI:
        pangsa = 100 * sp.triu(adj[r], 1).nnz / total_rel
        lap(f"    {nama}: {pangsa:.1f}%")

    lap("")
    lap("Cek ke angka buku:")
    for r, _, nama in RELASI:
        semua_sama &= cocok(f"edge tak berarah {nama}", sp.triu(adj[r], 1).nnz, lap)
    semua_sama &= cocok("edge tak berarah graf gabungan", tri_g.nnz, lap)
    semua_sama &= cocok("jumlah edge tiga relasi", total_rel, lap)
    semua_sama &= cocok("pasangan di lebih dari satu relasi", total_rel - tri_g.nnz, lap)
    for r, _, nama in RELASI:
        semua_sama &= cocok(f"pangsa edge {nama} (%)", 100 * sp.triu(adj[r], 1).nnz / total_rel, lap)
    for r, _, nama in RELASI:
        tri = sp.triu(adj[r], 1).tocoo()
        semua_sama &= cocok(f"H(r) {nama}", (y[tri.row] != y[tri.col]).mean(), lap)
    semua_sama &= cocok("H graf gabungan", h_g, lap)
    for r, _, nama in RELASI:
        semua_sama &= cocok(f"node terisolasi {nama}", int((adj[r].getnnz(axis=1) == 0).sum()), lap)
    iso_rur = adj["rur"].getnnz(axis=1) == 0
    iso_rtr = adj["rtr"].getnnz(axis=1) == 0
    semua_sama &= cocok("rasio anomali, terisolasi di R-U-R (%)", 100 * y[iso_rur].mean(), lap)
    semua_sama &= cocok("rasio anomali, bertetangga di R-U-R (%)", 100 * y[~iso_rur].mean(), lap)
    semua_sama &= cocok("rasio anomali, terisolasi di R-T-R (%)", 100 * y[iso_rtr].mean(), lap)
    lap(f"  -> semua angka sama dengan buku: {semua_sama}")
    return semua_sama


# ---------------------------------------------------------------------------
# Split, fitur, node contoh, subgraf
# ---------------------------------------------------------------------------
def komposisi_split(data, out, lap):
    y = data["y"]
    baris = []
    for j, kol in enumerate(KOLOM_SEMI, start=1):
        tr, va, te = data["train"][:, kol], data["val"][:, kol], data["test"][:, kol]
        n_te, a_te = int(te.sum()), int(y[te].sum())
        baris.append({
            "split": j, "kolom_mask": kol,
            "train_node": int(tr.sum()), "train_anomali": int(y[tr].sum()),
            "val_node": int(va.sum()), "val_anomali": int(y[va].sum()),
            "test_node": n_te, "test_anomali": a_te,
            "rasio_anomali_test_persen": round(100 * a_te / n_te, 4),
            "akurasi_tebak_semua_asli_persen": round(100 * (n_te - a_te) / n_te, 4),
            "irisan_train_test": int((tr & te).sum()), "irisan_val_test": int((va & te).sum()),
            "irisan_train_val": int((tr & va).sum()),
        })
    tulis_csv(os.path.join(out, "komposisi_split.csv"), baris)
    lap("")
    lap("=" * 78)
    lap("4. Komposisi split semi-supervised (kolom mask 10-19)")
    lap("=" * 78)
    lap(f"  {'split':>5s} {'train':>11s} {'validasi':>11s} {'test':>13s} {'tebak semua asli':>17s} {'irisan':>7s}")
    for b in baris:
        irisan = b["irisan_train_test"] + b["irisan_val_test"] + b["irisan_train_val"]
        lap(f"  {b['split']:>5d} {b['train_node']:>5d} ({b['train_anomali']:>3d}) "
            f"{b['val_node']:>5d} ({b['val_anomali']:>3d}) {b['test_node']:>6d} ({b['test_anomali']:>4d}) "
            f"{b['akurasi_tebak_semua_asli_persen']:>16.2f}% {irisan:>7d}")
    lap("  angka dalam kurung = jumlah anomali; irisan = node yang muncul di dua bagian sekaligus")


def statistik_fitur(data, out):
    x, y = data["x"].astype(np.float64), data["y"]
    baris = []
    for j in range(x.shape[1]):
        k = x[:, j]
        baris.append({
            "fitur": f"f{j}", "min": round(k.min(), 6), "maks": round(k.max(), 6),
            "rata2": round(k.mean(), 6), "sd": round(k.std(), 6),
            "rata2_asli": round(k[y == 0].mean(), 6), "rata2_palsu": round(k[y == 1].mean(), 6),
        })
    tulis_csv(os.path.join(out, "statistik_fitur.csv"), baris)


def pilih_node_contoh(y, deg):
    """Aturan tetap: indeks node terkecil yang memenuhi syarat kelompoknya.

    Syarat derajat R-T-R 1-10 dan R-S-R 1-30 dipakai agar subgrafnya masih bisa digambar.
    Bila tidak ada node yang memenuhi, syarat derajat itu dilepas.
    """
    mudah = (deg["rtr"] >= 1) & (deg["rtr"] <= 10) & (deg["rsr"] >= 1) & (deg["rsr"] <= 30)
    kelompok = (
        ("anomali_bertetangga_RUR", (y == 1) & (deg["rur"] >= 2) & (deg["rur"] <= 5)),
        ("anomali_terisolasi_RUR", (y == 1) & (deg["rur"] == 0)),
        ("normal_bertetangga_RUR", (y == 0) & (deg["rur"] >= 2) & (deg["rur"] <= 5)),
        ("normal_terisolasi_RUR", (y == 0) & (deg["rur"] == 0)),
    )
    hasil = []
    for nama, syarat in kelompok:
        idx = np.flatnonzero(syarat & mudah)
        if idx.size == 0:
            idx = np.flatnonzero(syarat)
        hasil.append((nama, int(idx[0])))
    return hasil


def contoh_node(data, adj, out, lap):
    y, x = data["y"], data["x"]
    deg = {k: adj[k].getnnz(axis=1) for k in ("rur", "rtr", "rsr", "gabungan")}
    contoh = pilih_node_contoh(y, deg)

    baris, baris_tt = [], []
    for nama, i in contoh:
        b = {"kelompok": nama, "node": i, "label": int(y[i]),
             "deg_rur": int(deg["rur"][i]), "deg_rtr": int(deg["rtr"][i]),
             "deg_rsr": int(deg["rsr"][i]), "deg_gabungan": int(deg["gabungan"][i])}
        b.update({f"f{j}": round(float(x[i, j]), 6) for j in range(x.shape[1])})
        baris.append(b)
        for r, _, nama_r in RELASI:
            tt = tetangga(adj[r], i)
            for v in tt[:MAKS_TETANGGA_CSV]:
                baris_tt.append({"node_contoh": i, "kelompok": nama, "relasi": nama_r,
                                 "tetangga": int(v), "label_tetangga": int(y[v]),
                                 "derajat_relasi_node_contoh": len(tt)})
    tulis_csv(os.path.join(out, "contoh_node.csv"), baris)
    tulis_csv(os.path.join(out, "contoh_tetangga.csv"), baris_tt)

    lap("")
    lap("=" * 78)
    lap("5. Node contoh (aturan: indeks terkecil per kelompok, lihat pilih_node_contoh)")
    lap("=" * 78)
    lap(f"  {'kelompok':26s} {'node':>6s} {'label':>5s} {'R-U-R':>6s} {'R-T-R':>6s} {'R-S-R':>6s} {'gabungan':>9s}")
    for b in baris:
        lap(f"  {b['kelompok']:26s} {b['node']:>6d} {b['label']:>5d} {b['deg_rur']:>6d} "
            f"{b['deg_rtr']:>6d} {b['deg_rsr']:>6d} {b['deg_gabungan']:>9d}")
    lap("  8 fitur pertama (lengkapnya di contoh_node.csv):")
    for b in baris:
        lap(f"  {b['node']:>6d}: " + " ".join(f"{b[f'f{j}']:.4f}" for j in range(8)))
    lap("  derajat dihitung tanpa self-loop; derajat 0 di R-U-R = ulasan tanpa ulasan lain dari pengguna yang sama")
    return contoh


def subgraf_contoh(data, adj, pusat, out, lap):
    """Subgraf terinduksi: node pusat + maksimal MAKS_TETANGGA_GAMBAR tetangga per relasi.

    Tetangga yang juga terhubung lewat relasi lain didahulukan, lalu indeks terkecil.
    """
    y = data["y"]
    tt_rel = {r: set(tetangga(adj[r], pusat).tolist()) for r, _, _ in RELASI}
    pilihan = set()
    for r, _, _ in RELASI:
        urut = sorted(tt_rel[r], key=lambda v: (-sum(v in tt_rel[q] for q in tt_rel), v))
        pilihan.update(urut[:MAKS_TETANGGA_GAMBAR])
    simpul = sorted(pilihan | {pusat})
    idx = np.array(simpul)

    baris = []
    for r, _, nama in RELASI:
        sub = sp.triu(adj[r][idx][:, idx], 1).tocoo()
        for a, b in zip(sub.row, sub.col):
            u, v = int(idx[a]), int(idx[b])
            baris.append({"sumber": u, "tujuan": v, "relasi": nama,
                          "label_sumber": int(y[u]), "label_tujuan": int(y[v])})
    tulis_csv(os.path.join(out, "subgraf_contoh.csv"), baris)

    lap("")
    lap("=" * 78)
    lap(f"6. Subgraf contoh di sekitar node {pusat}")
    lap("=" * 78)
    for r, _, nama in RELASI:
        lap(f"  {nama}: node {pusat} punya {len(tt_rel[r])} tetangga, "
            f"{len(tt_rel[r] & pilihan)} digambar")
    lap(f"  {len(simpul)} node dan {len(baris)} edge dalam subgraf (edge antar-tetangga ikut digambar)")
    gambar_subgraf(simpul, baris, y, pusat, out, lap)


def gambar_subgraf(simpul, edges, y, pusat, out, lap):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        import networkx as nx
    except ImportError as e:
        lap(f"  [lewati gambar] {e}. Data subgraf tetap ada di subgraf_contoh.csv")
        return

    warna_rel = {"R-U-R": "#2E7D32", "R-T-R": "#EF6C00", "R-S-R": "#6A1B9A"}
    lengkung = {"R-U-R": 0.0, "R-T-R": 0.18, "R-S-R": -0.18}
    G = nx.Graph()
    G.add_nodes_from(simpul)
    G.add_edges_from((e["sumber"], e["tujuan"]) for e in edges)
    pos = nx.spring_layout(G, seed=0)

    fig, ax = plt.subplots(figsize=(8, 7))
    for nama in warna_rel:
        el = [(e["sumber"], e["tujuan"]) for e in edges if e["relasi"] == nama]
        if el:
            nx.draw_networkx_edges(G, pos, edgelist=el, edge_color=warna_rel[nama], width=1.6,
                                   alpha=0.85, arrows=True, arrowstyle="-",
                                   connectionstyle=f"arc3,rad={lengkung[nama]}", ax=ax)
    warna_node = ["#C62828" if y[v] == 1 else "#1565C0" for v in simpul]
    ukuran = [700 if v == pusat else 380 for v in simpul]
    nx.draw_networkx_nodes(G, pos, node_color=warna_node, node_size=ukuran,
                           edgecolors=["black" if v == pusat else "white" for v in simpul],
                           linewidths=2.0, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=7, font_color="white", ax=ax)
    legenda = [Line2D([0], [0], color=c, lw=2, label=n) for n, c in warna_rel.items()]
    legenda += [Line2D([0], [0], marker="o", color="w", markerfacecolor="#1565C0", markersize=10,
                       label="ulasan asli (label 0)"),
                Line2D([0], [0], marker="o", color="w", markerfacecolor="#C62828", markersize=10,
                       label="ulasan palsu (label 1)")]
    ax.legend(handles=legenda, loc="lower left", fontsize=8, frameon=False)
    ax.set_title(f"Subgraf YelpChi di sekitar ulasan {pusat} "
                 f"(maks. {MAKS_TETANGGA_GAMBAR} tetangga per relasi)", fontsize=10)
    ax.axis("off")
    path = os.path.join(out, "subgraf_contoh.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    lap(f"  gambar draf disimpan ke {path}")


def tulis_csv(path, baris):
    if not baris:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(baris[0].keys()))
        w.writeheader()
        w.writerows(baris)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Uji 4: tampilkan YelpChi seperti dimuat dari library")
    ap.add_argument("--data_dir", type=str, default="../../datasets")
    ap.add_argument("--out", type=str, default="final_log/Uji 4")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    data = muat_gadbench(args.data_dir)
    n = len(data["y"])
    adj = {r: bersihkan(*data["rel"][r], n) for r, _, _ in RELASI}
    adj["gabungan"] = bersihkan(*data["homo"], n)

    lap = Laporan()
    ringkasan(data, adj, lap)
    komposisi_split(data, args.out, lap)
    statistik_fitur(data, args.out)
    contoh = contoh_node(data, adj, args.out, lap)
    subgraf_contoh(data, adj, contoh[0][1], args.out, lap)
    lap.simpan(os.path.join(args.out, "ringkasan.txt"))
    print(f"\nSemua keluaran ada di folder: {args.out}")


if __name__ == "__main__":
    main()