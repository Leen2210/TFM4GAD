"""
Uji 3 (revisi pasca-sidang): ubah FDCompCN ke format GADBench yang dibaca pipeline.

Sumber: comp.dgl dari data/FDCompCN.zip di repo SplitGNN (github.com/split-gnn/splitgnn),
Wu et al. (2023), CIKM '23. File data tidak di-push ke repo skripsi.

Keputusan yang dikunci 11 Desember 2026 sebelum run:
  - 10 split semi-supervised acak, seed 0-9: train 20 fraud + 80 benign, validasi 20 fraud
    + 80 benign, test = sisanya. Disimpan di kolom mask 10-19, kolom yang dibaca pipeline.
  - Kolom mask 0-9 diisi split asli FDCompCN (fully-supervised) dan tidak dipakai.
  - Graf gabungan = gabungan ketiga relasi (tak berarah, tanpa duplikat, tanpa self-loop),
    lalu dibandingkan dengan etype 'homo' di comp.dgl.

Jalankan dari root repo di dalam container:
    python siapkan_fdcompcn.py --src datasets/FDCompCN/comp.dgl --data_dir datasets

Keluaran:
    <data_dir>/comp          graf homogen: feature, label, train_masks, val_masks, test_masks
    <data_dir>/hetero/comp   graf hetero, satu tipe node 'company', tiga relasi:
                             net_invest, net_provide, net_sale
Setelah disimpan, kedua file dibaca ulang dan dicek otomatis.
"""

import argparse
import os

import numpy as np

# (kunci relasi di pipeline, etype di comp.dgl, etype di file hetero keluaran)
RELASI = (
    ("invest", "invest_bc2bc", "net_invest"),
    ("provide", "provide_bc2bc", "net_provide"),
    ("sale", "sale_bc2bc", "net_sale"),
)
N_SPLIT = 10
N_FRAUD, N_BENIGN = 20, 80  # per train dan per validasi, sama dengan protokol YelpChi
N_KOLOM_MASK = 20           # kolom 0-9 fully-supervised, kolom 10-19 semi-supervised


# ---------------------------------------------------------------------------
# Inti (numpy saja)
# ---------------------------------------------------------------------------
def pasangan_unik(src, dst):
    """Pasangan tak berarah unik (u < v), tanpa self-loop."""
    src, dst = np.asarray(src, dtype=np.int64), np.asarray(dst, dtype=np.int64)
    bukan_loop = src != dst
    u = np.minimum(src[bukan_loop], dst[bukan_loop])
    v = np.maximum(src[bukan_loop], dst[bukan_loop])
    p = np.unique(np.stack([u, v], axis=1), axis=0)
    return p[:, 0], p[:, 1]


def dua_arah(u, v):
    return np.concatenate([u, v]), np.concatenate([v, u])


def buat_split(y, seed):
    rng = np.random.default_rng(seed)
    fraud = rng.permutation(np.flatnonzero(y == 1))
    benign = rng.permutation(np.flatnonzero(y == 0))
    tr = np.concatenate([fraud[:N_FRAUD], benign[:N_BENIGN]])
    va = np.concatenate([fraud[N_FRAUD:2 * N_FRAUD], benign[N_BENIGN:2 * N_BENIGN]])
    n = len(y)
    m_tr, m_va = np.zeros(n, bool), np.zeros(n, bool)
    m_tr[tr], m_va[va] = True, True
    return m_tr, m_va, ~(m_tr | m_va)


def bangun(data):
    """data: dict numpy dari muat_comp(). Mengembalikan semua isi file keluaran."""
    y = data["y"]
    n = len(y)
    rel = {k: pasangan_unik(*data["rel_mentah"][et]) for k, et, _ in RELASI}

    gab = np.unique(np.concatenate([np.stack(rel[k], axis=1) for k, _, _ in RELASI]), axis=0)
    homo_asli = pasangan_unik(*data["homo_mentah"]) if data["homo_mentah"] is not None else None

    train = np.zeros((n, N_KOLOM_MASK), dtype=np.uint8)
    val = np.zeros((n, N_KOLOM_MASK), dtype=np.uint8)
    test = np.zeros((n, N_KOLOM_MASK), dtype=np.uint8)
    if data["mask_asli"] is not None:
        a_tr, a_va, a_te = data["mask_asli"]
        train[:, :N_SPLIT], val[:, :N_SPLIT], test[:, :N_SPLIT] = a_tr[:, None], a_va[:, None], a_te[:, None]
    for j in range(N_SPLIT):
        m_tr, m_va, m_te = buat_split(y, seed=j)
        train[:, N_SPLIT + j], val[:, N_SPLIT + j], test[:, N_SPLIT + j] = m_tr, m_va, m_te

    return {"rel": rel, "gab": (gab[:, 0], gab[:, 1]), "homo_asli": homo_asli,
            "train": train, "val": val, "test": test}


def bandingkan_pasangan(a, b):
    """Jumlah pasangan yang hanya ada di a dan hanya ada di b."""
    sa = set(zip(a[0].tolist(), a[1].tolist()))
    sb = set(zip(b[0].tolist(), b[1].tolist()))
    return len(sa - sb), len(sb - sa)


# ---------------------------------------------------------------------------
# Baca dan tulis (DGL)
# ---------------------------------------------------------------------------
def muat_comp(path):
    from dgl.data.utils import load_graphs
    g = load_graphs(path)[0][0]
    print(f"[sumber] {path}")
    print(f"  tipe node: {g.ntypes}, jumlah node: {g.num_nodes()}")
    print(f"  ndata: {list(g.ndata.keys())}")
    for ce in g.canonical_etypes:
        print(f"  etype {ce[1]:16s} {g.num_edges(etype=ce):>7d} edge berarah di file")

    def ambil(*nama):
        for k in nama:
            if k in g.ndata:
                return g.ndata[k].numpy()
        return None

    x = ambil("feature", "feat", "x")
    y = ambil("label", "y")
    if x is None or y is None:
        raise SystemExit("Kolom fitur atau label tidak ditemukan. Lihat daftar ndata di atas.")
    m = [ambil(k) for k in ("train_mask", "valid_mask", "test_mask")]
    mask_asli = tuple(a.astype(bool).ravel() for a in m) if all(a is not None for a in m) else None
    if mask_asli is None:
        print("  [catatan] split asli tidak ditemukan, kolom mask 0-9 dibiarkan nol")
    etypes = [ce[1] for ce in g.canonical_etypes]
    rel_mentah = {}
    for _, et, _ in RELASI:
        if et not in etypes:
            raise SystemExit(f"Etype {et} tidak ada di file. Etype yang ada: {etypes}")
        s, d = g.edges(etype=et)
        rel_mentah[et] = (s.numpy(), d.numpy())
    homo_mentah = None
    if "homo" in etypes:
        s, d = g.edges(etype="homo")
        homo_mentah = (s.numpy(), d.numpy())
    return {"x": x.astype(np.float32), "y": y.astype(np.int64).ravel(), "mask_asli": mask_asli,
            "rel_mentah": rel_mentah, "homo_mentah": homo_mentah}


def simpan(data, hasil, data_dir):
    import dgl
    import torch
    from dgl.data.utils import save_graphs

    n = len(data["y"])
    x, y = torch.from_numpy(data["x"]), torch.from_numpy(data["y"])

    s, d = dua_arah(*hasil["gab"])
    g = dgl.graph((torch.from_numpy(s), torch.from_numpy(d)), num_nodes=n)
    g.ndata["feature"], g.ndata["label"] = x, y
    for k, kunci in (("train", "train_masks"), ("val", "val_masks"), ("test", "test_masks")):
        g.ndata[kunci] = torch.from_numpy(hasil[k])
    save_graphs(os.path.join(data_dir, "comp"), [g])

    rel = {}
    for k, _, et_baru in RELASI:
        s, d = dua_arah(*hasil["rel"][k])
        rel[("company", et_baru, "company")] = (torch.from_numpy(s), torch.from_numpy(d))
    gh = dgl.heterograph(rel, num_nodes_dict={"company": n})
    gh.ndata["feature"], gh.ndata["label"] = x, y
    os.makedirs(os.path.join(data_dir, "hetero"), exist_ok=True)
    save_graphs(os.path.join(data_dir, "hetero", "comp"), [gh])


def cek_ulang(data, hasil, data_dir):
    from dgl.data.utils import load_graphs

    g = load_graphs(os.path.join(data_dir, "comp"))[0][0]
    gh = load_graphs(os.path.join(data_dir, "hetero", "comp"))[0][0]
    y = g.ndata["label"].numpy()
    n = len(y)
    hasil_cek = []

    def cek(nama, lolos, ket=""):
        hasil_cek.append(bool(lolos))
        print(f"  [{'OK' if lolos else 'GAGAL'}] {nama} {ket}")

    print("\n[cek ulang setelah disimpan]")
    cek("jumlah node homo = hetero = sumber", g.num_nodes() == gh.num_nodes() == len(data["y"]), f"({n})")
    cek("label sama dengan sumber", np.array_equal(y, data["y"]), f"(fraud {int(y.sum())}, {100 * y.mean():.2f}%)")
    cek("label hetero = homo", np.array_equal(gh.ndata["label"].numpy(), y))
    cek("fitur sama dengan sumber", np.allclose(g.ndata["feature"].numpy(), data["x"]),
        f"(bentuk {tuple(g.ndata['feature'].shape)})")
    cek("fitur hetero = homo", np.allclose(gh.ndata["feature"].numpy(), g.ndata["feature"].numpy()))
    tr, va, te = (g.ndata[k].numpy().astype(bool) for k in ("train_masks", "val_masks", "test_masks"))
    ok = True
    for j in range(N_SPLIT, N_KOLOM_MASK):
        ok &= tr[:, j].sum() == N_FRAUD + N_BENIGN and y[tr[:, j]].sum() == N_FRAUD
        ok &= va[:, j].sum() == N_FRAUD + N_BENIGN and y[va[:, j]].sum() == N_FRAUD
        ok &= te[:, j].sum() == n - 2 * (N_FRAUD + N_BENIGN)
        ok &= not (tr[:, j] & va[:, j]).any() and not (tr[:, j] & te[:, j]).any() and not (va[:, j] & te[:, j]).any()
    cek("komposisi split kolom 10-19", ok,
        f"(train {N_FRAUD}+{N_BENIGN}, validasi {N_FRAUD}+{N_BENIGN}, test {n - 2 * (N_FRAUD + N_BENIGN)})")
    beda_split = sum(not np.array_equal(tr[:, a], tr[:, b])
                     for a in range(N_SPLIT, N_KOLOM_MASK) for b in range(a + 1, N_KOLOM_MASK))
    cek("kesepuluh split train berbeda satu sama lain", beda_split == 45)
    gab_tersimpan = pasangan_unik(*[t.numpy() for t in g.edges()])
    cek("graf gabungan tersimpan = gabungan tiga relasi", bandingkan_pasangan(gab_tersimpan, hasil["gab"]) == (0, 0),
        f"({len(hasil['gab'][0])} pasangan tak berarah)")
    for k, _, et_baru in RELASI:
        p = pasangan_unik(*[t.numpy() for t in gh.edges(etype=et_baru)])
        cek(f"relasi {k} tersimpan utuh", bandingkan_pasangan(p, hasil["rel"][k]) == (0, 0),
            f"({len(p[0])} pasangan tak berarah)")
    print(f"  -> semua cek lolos: {all(hasil_cek)}")
    return all(hasil_cek)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Uji 3: siapkan FDCompCN dalam format GADBench")
    ap.add_argument("--src", type=str, default="datasets/FDCompCN/comp.dgl")
    ap.add_argument("--data_dir", type=str, default="datasets")
    args = ap.parse_args(argv)

    data = muat_comp(args.src)
    hasil = bangun(data)
    n = len(data["y"])

    print("\n[ringkasan konversi]")
    print(f"  node {n}, fraud {int(data['y'].sum())} ({100 * data['y'].mean():.2f}%), fitur {data['x'].shape[1]}, "
          f"rentang fitur [{data['x'].min():.4f}; {data['x'].max():.4f}]")
    deg_semua = np.zeros(n, dtype=np.int64)
    for k, et, _ in RELASI:
        u, v = hasil["rel"][k]
        deg = np.bincount(np.concatenate([u, v]), minlength=n)
        deg_semua += deg
        print(f"  relasi {k:8s} (etype {et}): {len(data['rel_mentah'][et][0])} edge berarah di file -> "
              f"{len(u)} pasangan tak berarah tanpa duplikat dan self-loop; {int((deg > 0).sum())} node bertetangga")
    print(f"  graf gabungan: {len(hasil['gab'][0])} pasangan tak berarah; "
          f"{int((deg_semua == 0).sum())} node ({100 * (deg_semua == 0).mean():.1f}%) tanpa tetangga di relasi mana pun")
    if hasil["homo_asli"] is not None:
        hanya_gab, hanya_homo = bandingkan_pasangan(hasil["gab"], hasil["homo_asli"])
        print(f"  dibanding etype 'homo' di comp.dgl ({len(hasil['homo_asli'][0])} pasangan): "
              f"{hanya_gab} pasangan hanya di gabungan, {hanya_homo} hanya di 'homo'"
              f"{'  -> SAMA' if hanya_gab == hanya_homo == 0 else '  -> BERBEDA, dicatat'}")

    os.makedirs(args.data_dir, exist_ok=True)
    simpan(data, hasil, args.data_dir)
    print(f"\n[disimpan] {os.path.join(args.data_dir, 'comp')} dan {os.path.join(args.data_dir, 'hetero', 'comp')}")
    if not cek_ulang(data, hasil, args.data_dir):
        raise SystemExit("Ada cek yang GAGAL. Jangan jalankan eksperimen sebelum penyebabnya ditemukan.")


if __name__ == "__main__":
    main()