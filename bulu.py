"""Bulu 3D: ribuan helai runcing yang tumbuh dari permukaan model (tanpa AI).

Helai ditanam merata di permukaan, condong mengikuti arah tumbuh, dan mengambil warna dari
tekstur tepat di akarnya. Pangkalnya sedikit lebih gelap daripada ujungnya supaya seratnya terlihat.
Helai disimpan terpisah dari badan: hanya ikut ke GLB, tidak ke berkas cetak (STL) atau OBJ.
"""

import numpy as np


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def helai(v, tri, normal, uv_tri, panjang, arah, idx, bobot, jumlah, lebar, benih=11):
    """Tanam `jumlah` helai.

    panjang, arah: nilai per verteks (panjang 0 = botak). uv_tri: UV per sudut segitiga (n, 3, 2).
    """
    rng = np.random.default_rng(benih)
    sisi_a, sisi_b = v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]]
    luas = np.linalg.norm(np.cross(sisi_a, sisi_b), axis=1) * (panjang[tri].mean(1) > 0)
    if luas.sum() <= 0:
        return None
    t = rng.choice(len(tri), int(jumlah), p=luas / luas.sum())
    a, b = rng.random(len(t)), rng.random(len(t))
    lipat = a + b > 1
    a[lipat], b[lipat] = 1 - a[lipat], 1 - b[lipat]
    w = np.stack([1 - a - b, a, b], 1)
    isi = lambda x: np.einsum("nk,nk...->n...", w, x[t])

    sudut = tri[t]
    akar = isi(v[tri])
    n = _unit(isi(normal[tri]))
    l = isi(panjang[tri]) * rng.uniform(0.65, 1.25, len(t))
    pakai = l > 0.2 * np.max(panjang) * 0.1
    d = isi(arah[tri])
    d = d - n * np.sum(d * n, 1, keepdims=True)                  # rebahkan ke permukaan
    d = _unit(d + rng.normal(0, 0.22, d.shape))
    naik = _unit(d + n * rng.uniform(0.35, 0.8, (len(t), 1)))
    samping = _unit(np.cross(n, d)) * (np.minimum(lebar, 0.3 * l) / 2)[:, None]
    pangkal = akar - n * (0.15 * lebar)
    titik = np.stack([pangkal - samping, pangkal + samping, pangkal + naik * l[:, None]], 1)

    uv = isi(uv_tri)
    utama = sudut[np.arange(len(t)), w.argmax(1)]
    terang = rng.uniform(0.9, 1.0, len(t))
    warna = np.stack([terang * 0.84, terang * 0.84, terang], 1)          # pangkal, pangkal, ujung
    nor = np.stack([n, n, _unit(n + 0.4 * d)], 1)

    titik, uv, utama, warna, nor = (x[pakai] for x in (titik, uv, utama, warna, nor))
    m = len(titik)
    muka = np.arange(3 * m).reshape(m, 3)
    return dict(
        v=titik.reshape(-1, 3), muka=np.concatenate([muka, muka[:, [1, 0, 2]]]),     # dua muka
        normal=nor.reshape(-1, 3), uv=np.repeat(uv, 3, axis=0),
        warna=np.repeat(warna.reshape(-1, 1), 3, axis=1),
        idx=np.repeat(idx[utama], 3, axis=0), bobot=np.repeat(bobot[utama], 3, axis=0), jumlah=m)
