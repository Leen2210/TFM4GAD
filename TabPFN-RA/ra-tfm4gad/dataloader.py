"""
Menambahkan load_data_hetero() di samping load_data() milik baseline.
"""

import dgl
import torch
from dgl.data.utils import load_graphs

# Relasi per dataset: (kunci relasi, etype di file hetero), urutan = urutan blok xnbr
RELASI_DATASET = {
    "yelp": (("rur", "net_rur"), ("rtr", "net_rtr"), ("rsr", "net_rsr")),
    "comp": (("invest", "net_invest"), ("provide", "net_provide"), ("sale", "net_sale")),
}
# Nama lama tetap ada (YelpChi) untuk kode Eksperimen 4 dan 7
RELATION_ORDER = tuple(r for r, _ in RELASI_DATASET["yelp"])
RELATION_ETYPE = dict(RELASI_DATASET["yelp"])


def relasi_dataset(dataset):
    """Daftar (kunci relasi, etype) untuk satu dataset."""
    if dataset not in RELASI_DATASET:
        raise ValueError(f"Belum ada daftar relasi untuk {dataset}. Pilihan: {list(RELASI_DATASET)}")
    return RELASI_DATASET[dataset]


def standard_scale(x, dim=0, eps=1e-6):
    m = x.mean(dim, keepdim=True)
    s = x.std(dim, unbiased=False, keepdim=True) + eps
    x -= m
    x /= s
    return x


def load_data(dataset, root, n_anomalies=20, feat_trans='no'):
    g = load_graphs(f'{root}/{dataset}')[0][0]
    x = g.ndata.pop('feature')
    y = g.ndata.pop('label')
    if n_anomalies == 20:
        train_masks = g.ndata.pop('train_masks')[:, 10:].bool()
        val_masks = g.ndata.pop('val_masks')[:, 10:].bool()
        test_masks = g.ndata.pop('test_masks')[:, 10:].bool()
    else:
        train_masks = g.ndata.pop('train_masks')[:, :10].bool()
        val_masks = g.ndata.pop('val_masks')[:, :10].bool()
        test_masks = g.ndata.pop('test_masks')[:, :10].bool()

    g = dgl.to_bidirected(g)
    g = dgl.remove_self_loop(g)
    g = dgl.add_self_loop(g)
    g.name = dataset

    if feat_trans == 'l1':
        x = torch.nn.functional.normalize(x, dim=1, p=1)
    elif feat_trans == 'l2':
        x = torch.nn.functional.normalize(x, dim=1, p=2)
    elif feat_trans == 'sc':
        x = standard_scale(x)
    elif feat_trans == 'row':
        x = x.div_(x.sum(dim=-1, keepdim=True).clamp_(min=1.0))
    else:
        x = x

    return g, x, y, train_masks, val_masks, test_masks


def _build_relation_subgraph(gh, etype, num_nodes):
    """
    Bangun subgraf satu relasi dengan praproses identik baseline.

    num_nodes WAJIB eksplisit. Tanpa itu, node berindeks tinggi yang tidak
    muncul di daftar edge akan hilang dari graf.
    """
    src, dst = gh.edges(etype=etype) #ambil semua edges untuk 1 relasi dan simpan sebagai source n destination
    g_r = dgl.graph((src, dst), num_nodes=num_nodes) # bangun graf baru hanya untuk relasi itu dengan jumlah node 
    g_r = dgl.to_bidirected(g_r) #alur preprocess yg sama
    g_r = dgl.remove_self_loop(g_r)
    g_r = dgl.add_self_loop(g_r)
    return g_r


def load_data_hetero(dataset, root, n_anomalies=20, feat_trans='no',
                     relations=None, verbose_fn=print):
    """
    Returns
    -------
    g_homo      : graf homogen terpraproses (sumber xchar dan xlap), .name = dataset
    rel_graphs  : list[(nama_relasi, DGLGraph)] terurut sesuai `relations`
    x, y        : fitur dan label dari file HOMOGEN
    train/val/test_masks : mask dari file HOMOGEN
    """
    etype = dict(relasi_dataset(dataset))
    if relations is None:
        relations = tuple(etype)
    for r in relations:
        if r not in etype:
            raise ValueError(f"Relasi tidak dikenal untuk {dataset}: {r}. Pilihan: {list(etype)}")

    # ---------- 1. File homogen: sumber fitur, label, mask, xchar, xlap ----------
    g = load_graphs(f'{root}/{dataset}')[0][0]
    x = g.ndata.pop('feature') #ambil fitur (32 untuk YelpChi, 57 untuk FDCompCN)
    y = g.ndata.pop('label') #ambil label 
    if n_anomalies == 20:
        train_masks = g.ndata.pop('train_masks')[:, 10:].bool()
        val_masks = g.ndata.pop('val_masks')[:, 10:].bool()
        test_masks = g.ndata.pop('test_masks')[:, 10:].bool()
    else:
        # cabang ini adalah protokol FULLY-SUPERVISED (kolom 0-9),
        train_masks = g.ndata.pop('train_masks')[:, :10].bool()
        val_masks = g.ndata.pop('val_masks')[:, :10].bool()
        test_masks = g.ndata.pop('test_masks')[:, :10].bool()

    num_nodes = g.num_nodes()

    g = dgl.to_bidirected(g)
    g = dgl.remove_self_loop(g)
    g = dgl.add_self_loop(g)
    g.name = dataset  # menjaga nama cache xlap/PageRank identik dengan baseline

    # ---------- 2. File hetero: sumber struktur per relasi ----------
    gh = load_graphs(f'{root}/hetero/{dataset}')[0][0]

    # ---------- 3. Guard penjajaran node (murah, mencegah kegagalan senyap) ----------
    if gh.num_nodes() != num_nodes:
        raise RuntimeError(
            f"Jumlah node tidak sama: hetero={gh.num_nodes()} vs homo={num_nodes}")
    if not torch.equal(gh.ndata['label'].long().view(-1), y.long().view(-1)):
        raise RuntimeError(
            "Vektor label hetero dan homo BERBEDA sehingga urutan node tidak sejajar. ")
    if not torch.allclose(gh.ndata['feature'], x):
        raise RuntimeError(
            "Matriks fitur hetero dan homo BERBEDA sehingga urutan node tidak sejajar.")
    verbose_fn(f"[guard] penjajaran node hetero/homo OK (n={num_nodes})")

    # ---------- 4. Subgraf per relasi ----------
    rel_graphs = []
    for r in relations:
        g_r = _build_relation_subgraph(gh, etype[r], num_nodes)
        rel_graphs.append((r, g_r))
        verbose_fn(f"[relasi] {r:<4} ({etype[r]}): "
                   f"{g_r.num_edges()} edge setelah praproses")

    # ---------- 5. Transformasi fitur (identik baseline) ----------
    if feat_trans == 'l1':
        x = torch.nn.functional.normalize(x, dim=1, p=1)
    elif feat_trans == 'l2':
        x = torch.nn.functional.normalize(x, dim=1, p=2)
    elif feat_trans == 'sc':
        x = standard_scale(x)
    elif feat_trans == 'row':
        x = x.div_(x.sum(dim=-1, keepdim=True).clamp_(min=1.0))

    return g, rel_graphs, x, y, train_masks, val_masks, test_masks
# return nya graf gabungan homogen, list tuple (kode relasi, subgraf relasi), fitur, label, masks