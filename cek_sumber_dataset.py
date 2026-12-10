"""
Uji 4 (revisi pasca-sidang): cek apakah file YelpChi GADBench identik dengan rilis asli CARE-GNN.

Menjawab revisi L6 (kredibilitas dataset). Rantai sumber yang diuji:
    filter Yelp -> Rayana & Akoglu (2015) -> Dou et al. (2020, CARE-GNN, YelpChi.mat) -> GADBench

Jalankan dari root repo di dalam container (tampil_dataset.py harus ada di folder yang sama):
    python cek_sumber_dataset.py --data_dir /workspace/datasets --mat /path/ke/YelpChi.mat

YelpChi.mat ada di dalam data/YelpChi.zip pada repo CARE-GNN (github.com/YingtongDou/CARE-GNN).

Keluaran: <out>/cek_sumber.txt. Skrip ini hanya membaca data.
"""

import argparse
import os

import numpy as np
import scipy.io as scio
import scipy.sparse as sp

from tampil_dataset import RELASI, Laporan, bersihkan, muat_gadbench


def edge_sama(a, b):
    """Jumlah entri yang berbeda antara dua adjacency biner (0 = himpunan edge identik)."""
    return int((a != b).nnz)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Uji 4: cek kesamaan YelpChi GADBench dengan rilis CARE-GNN")
    ap.add_argument("--data_dir", type=str, default="../../datasets")
    ap.add_argument("--mat", type=str, required=True, help="Path ke YelpChi.mat rilis CARE-GNN")
    ap.add_argument("--out", type=str, default="final_log/Uji 4")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    lap = Laporan()
    hasil = []

    def cek(nama, lolos, ket):
        hasil.append((nama, bool(lolos), ket))

    m = scio.loadmat(args.mat)
    g = muat_gadbench(args.data_dir)

    x_mat = m["features"]
    x_mat = x_mat.toarray() if sp.issparse(x_mat) else np.asarray(x_mat)
    y_mat = np.asarray(m["label"]).ravel().astype(int)
    x_gad, y_gad = g["x"], g["y"]
    n = len(y_gad)

    # 1. Node dan label
    cek("jumlah node", len(y_mat) == n, f"CARE-GNN {len(y_mat)}, GADBench {n}")
    sama_label = len(y_mat) == n and np.array_equal(y_mat, y_gad)
    cek("label sama persis dan berurutan sama", sama_label,
        f"anomali CARE-GNN {int(y_mat.sum())}, GADBench {int(y_gad.sum())}")

    # 2. Fitur
    if x_mat.shape == x_gad.shape:
        selisih = float(np.abs(x_mat - x_gad.astype(np.float64)).max())
        cek("bentuk matriks fitur sama", True, f"{x_gad.shape}")
        cek("fitur sama setelah dibulatkan ke tipe GADBench",
            np.array_equal(x_mat.astype(x_gad.dtype), x_gad), f"tipe GADBench {x_gad.dtype}")
        cek("fitur sama dalam toleransi 1e-6", np.allclose(x_mat, x_gad, atol=1e-6, rtol=0),
            f"selisih mutlak terbesar {selisih:.3e}")
    else:
        cek("bentuk matriks fitur sama", False, f"CARE-GNN {x_mat.shape}, GADBench {x_gad.shape}")

    # 3. Struktur: graf gabungan dan tiap relasi
    pasangan = [("homo", "graf gabungan", g["homo"])]
    pasangan += [(et, nama, g["rel"][r]) for r, et, nama in RELASI]
    catatan = []
    for kunci, nama, (src, dst) in pasangan:
        coo = sp.coo_matrix(m[kunci])
        a_mat = bersihkan(coo.row, coo.col, n)
        a_gad = bersihkan(src, dst, n)
        beda = edge_sama(a_mat, a_gad)
        cek(f"edge {nama} identik", beda == 0,
            f"tak berarah CARE-GNN {sp.triu(a_mat, 1).nnz}, GADBench {sp.triu(a_gad, 1).nnz}, "
            f"entri berbeda {beda}")
        # Jumlah edge berarah dibandingkan TANPA self-loop. Self-loop dicatat terpisah karena
        # praproses pipeline selalu membuang lalu menambahkan ulang self-loop (dataloader.py).
        loop_mat, loop_gad = int((coo.row == coo.col).sum()), int((src == dst).sum())
        cek(f"jumlah edge berarah {nama} tanpa self-loop sama",
            coo.nnz - loop_mat == len(src) - loop_gad,
            f"CARE-GNN {coo.nnz - loop_mat}, GADBench {len(src) - loop_gad}")
        if loop_mat != loop_gad:
            catatan.append(f"{nama}: self-loop di file CARE-GNN {loop_mat}, di file GADBench {loop_gad}. "
                           f"Tidak berpengaruh, karena praproses membuang lalu menambahkan ulang self-loop.")

    lap("=" * 78)
    lap("Cek kesamaan YelpChi: GADBench (dipakai penelitian) vs CARE-GNN (Dou et al., 2020)")
    lap("=" * 78)
    lap(f"file GADBench : {os.path.join(args.data_dir, 'yelp')} dan {os.path.join(args.data_dir, 'hetero', 'yelp')}")
    lap(f"file CARE-GNN : {args.mat}")
    lap("")
    for nama, lolos, ket in hasil:
        lap(f"  [{'SAMA' if lolos else 'BEDA'}] {nama:58s} {ket}")
    if catatan:
        lap("")
        lap("Catatan (bukan perbedaan isi):")
        for c in catatan:
            lap(f"  - {c}")
    lap("")
    semua = all(l for _, l, _ in hasil)
    if semua:
        lap("Kesimpulan: file GADBench identik dengan rilis CARE-GNN untuk node, label, fitur, dan ketiga relasi.")
    else:
        lap("Kesimpulan: ada perbedaan. Lihat baris BEDA sebelum menulis klaim apa pun tentang asal-usul data.")
    lap.simpan(os.path.join(args.out, "cek_sumber.txt"))


if __name__ == "__main__":
    main()