"""
Uji 4 (revisi pasca-sidang): tampilkan bentuk penyimpanan YelpChi di library sebagai bukti.

Menjawab catatan lisan "versi dataset di library" dan "node tanpa edge di suatu relasi".
Setiap perintah dijalankan sungguhan, lalu perintah dan keluarannya dicatat apa adanya,
seperti sesi Python interaktif. Tidak ada angka yang ditulis tangan.

Jalankan dari root repo di dalam container:
    python tampil_bentuk_dataset.py --data_dir /workspace/datasets --mat /path/ke/YelpChi.mat

Keluaran (folder --out, default "final_log/Uji 4"):
    bentuk_dataset.txt              semua perintah dan keluarannya, plus versi library
    bentuk_dataset_1_mat.png        YelpChi.mat rilis CARE-GNN (matriks sparse scipy)
    bentuk_dataset_2_hetero.png     file DGL heterogen (src dan dst per relasi)
    bentuk_dataset_3_homo.png       file DGL homogen (self-loop dan data edge count)
    bentuk_dataset_4_subgraf.png    subgraf relasi setelah praproses (node terisolasi tetap ada)

Skrip ini hanya membaca data.
"""

import argparse
import contextlib
import io
import os
import sys
import textwrap

LEBAR_GAMBAR = 110  # karakter per baris di gambar, baris lebih panjang dibungkus


def jalankan(perintah, ns):
    """Jalankan satu perintah di namespace ns, kembalikan teks keluarannya seperti di REPL."""
    buf = io.StringIO()
    try:
        try:
            kode = compile(perintah, "<perintah>", "eval")
            mode = "eval"
        except SyntaxError:
            kode = compile(perintah, "<perintah>", "exec")
            mode = "exec"
        with contextlib.redirect_stdout(buf):
            hasil = eval(kode, ns) if mode == "eval" else exec(kode, ns)
        teks = buf.getvalue()
        if mode == "eval" and hasil is not None:
            teks += repr(hasil) + "\n"
    except Exception as e:  # dicatat apa adanya, tidak disembunyikan
        teks = buf.getvalue() + f"{type(e).__name__}: {e}\n"
    return teks.replace("\t", "    ").rstrip("\n")


def bagian(judul, perintah_list, ns, log):
    baris = []
    for p in perintah_list:
        baris.append(">>> " + p)
        keluaran = jalankan(p, ns)
        if keluaran:
            baris.extend(keluaran.split("\n"))
    log.append(judul)
    log.extend(baris)
    log.append("")
    for b in [judul] + baris:
        print(b)
    print()
    return baris


def gambar(judul, baris, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tampil = []  # (teks, jenis)
    for b in baris:
        jenis = "perintah" if b.startswith(">>> ") else "keluaran"
        potong = textwrap.wrap(b, LEBAR_GAMBAR, subsequent_indent="    ",
                               drop_whitespace=False, replace_whitespace=False) or [""]
        tampil.extend((x, jenis) for x in potong)

    fs = 9
    lebar_char = fs * 0.6 / 72
    tinggi_baris = fs * 1.45 / 72
    tepi = 0.2
    n_char = max([len(judul)] + [len(t) for t, _ in tampil])
    W = n_char * lebar_char + 2 * tepi
    H = (len(tampil) + 2) * tinggi_baris + 2 * tepi

    fig = plt.figure(figsize=(W, H))
    fig.patch.set_facecolor("#f6f6f6")
    warna = {"perintah": "#1f4e9e", "keluaran": "#1a1a1a"}
    fig.text(tepi / W, 1 - tepi / H, judul, family="DejaVu Sans Mono", fontsize=fs,
             fontweight="bold", va="top", ha="left", color="#1a1a1a")
    for i, (t, jenis) in enumerate(tampil):
        y = 1 - (tepi + (i + 2) * tinggi_baris) / H
        fig.text(tepi / W, y, t, family="DejaVu Sans Mono", fontsize=fs, va="top", ha="left",
                 color=warna[jenis])
    fig.savefig(path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Uji 4: bukti bentuk penyimpanan YelpChi di library")
    ap.add_argument("--data_dir", type=str, default="../../datasets")
    ap.add_argument("--mat", type=str, required=True, help="Path ke YelpChi.mat rilis CARE-GNN")
    ap.add_argument("--out", type=str, default="final_log/Uji 4")
    ap.add_argument("--tanpa_gambar", action="store_true", help="Hanya tulis bentuk_dataset.txt")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    import numpy as np
    import scipy
    import scipy.io as scio
    import torch
    import dgl
    from dgl.data.utils import load_graphs

    np.set_printoptions(linewidth=100, threshold=20)
    torch.set_printoptions(linewidth=100, threshold=20)
    ns = {"np": np, "scio": scio, "torch": torch, "dgl": dgl, "load_graphs": load_graphs}

    path_homo = os.path.join(args.data_dir, "yelp")
    path_hetero = os.path.join(args.data_dir, "hetero", "yelp")

    log = [f"python {sys.version.split()[0]} | dgl {dgl.__version__} | torch {torch.__version__} "
           f"| scipy {scipy.__version__} | numpy {np.__version__}", ""]
    print(log[0] + "\n")

    daftar = [
        ("1", "mat", "1. YelpChi.mat rilis CARE-GNN, dibaca dengan scipy: tiap relasi berupa matriks sparse", [
            f"m = scio.loadmat({args.mat!r})",
            "sorted(k for k in m if not k.startswith('__'))",
            "for k in ['homo', 'net_rur', 'net_rtr', 'net_rsr']: print(k, type(m[k]).__name__, m[k].shape, 'isi bukan nol:', m[k].nnz)",
            "m['features'].shape, m['label'].shape",
            "rur = m['net_rur'].tocsr()",
            "rur[6123].indices      # ulasan 6123: nomor tetangga R-U-R",
            "rur[5979]              # ulasan 5979: barisnya ada, isinya kosong",
        ]),
        ("2", "hetero", "2. File DGL heterogen: satu tipe node (review), satu pasang daftar src dan dst per relasi", [
            "dgl.__version__",
            f"gh = load_graphs({path_hetero!r})[0][0]",
            "gh",
            "gh.formats()",
            "src, dst = gh.edges(etype='net_rur')",
            "src[:8], dst[:8]",
            "for et in gh.canonical_etypes: s, d = gh.edges(etype=et); print(et[1], '| edge berarah:', len(s), '| self-loop:', int((s == d).sum()))",
        ]),
        ("3", "homo", "3. File DGL homogen: satu pasang daftar src dan dst untuk semua relasi", [
            f"g = load_graphs({path_homo!r})[0][0]",
            "g",
            "src, dst = g.edges()",
            "src[:8], dst[:8]",
            "loop = src == dst",
            "int(loop.sum()), len(torch.unique(src[loop]))    # jumlah self-loop, jumlah ulasan yang punya self-loop",
            "torch.unique(g.edata['count'][~loop], return_counts=True)    # count pada edge bukan self-loop",
            "torch.unique(g.edata['count'][loop], return_counts=True)     # count pada self-loop",
        ]),
        ("4", "subgraf", "4. Subgraf relasi setelah praproses RA-TFM4GAD: ulasan tanpa edge R-U-R tetap ada", [
            "n = g.num_nodes()",
            "for et in ['net_rur', 'net_rtr', 'net_rsr']: s, d = gh.edges(etype=et); print(et, '| num_nodes bila tidak diisi:', dgl.graph((s, d)).num_nodes())",
            "s, d = gh.edges(etype='net_rur')",
            "g_rur = dgl.graph((s, d), num_nodes=n)",
            "g_rur = dgl.add_self_loop(dgl.remove_self_loop(dgl.to_bidirected(g_rur)))",
            "g_rur",
            "g_rur.in_edges(6123)    # ulasan 6123: dua tetangga R-U-R dan dirinya sendiri",
            "g_rur.in_edges(5979)    # ulasan 5979 (palsu): tetap ada, satu-satunya edge adalah self-loop",
            "g_gab = dgl.add_self_loop(dgl.remove_self_loop(dgl.to_bidirected(g)))",
            "g_gab.num_nodes(), g_gab.num_edges()",
        ]),
    ]

    for nomor, nama, judul, perintah_list in daftar:
        baris = bagian(judul, perintah_list, ns, log)
        if not args.tanpa_gambar:
            gambar(judul, baris, os.path.join(args.out, f"bentuk_dataset_{nomor}_{nama}.png"))

    with open(os.path.join(args.out, "bentuk_dataset.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    print(f"Semua keluaran ada di folder: {args.out}")


if __name__ == "__main__":
    main()