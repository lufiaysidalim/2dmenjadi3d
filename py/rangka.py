"""Rangka tulang otomatis untuk objek humanoid dari siluet tampak depan.

Sisi "A" = sisi KIRI gambar, sisi "B" = sisi KANAN gambar.
Posisi sendi ditulis (u, v) dalam 0..1 terhadap potongan tampak depan.
"""

import cv2
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import dijkstra

SENDI = ["pinggul", "perut", "dada", "leher", "kepala",
         "bahuA", "sikuA", "tanganA", "bahuB", "sikuB", "tanganB",
         "pahaA", "lututA", "kakiA", "pahaB", "lututB", "kakiB"]
INDUK = {"perut": "pinggul", "dada": "perut", "leher": "dada", "kepala": "leher",
         "bahuA": "dada", "sikuA": "bahuA", "tanganA": "sikuA",
         "bahuB": "dada", "sikuB": "bahuB", "tanganB": "sikuB",
         "pahaA": "pinggul", "lututA": "pahaA", "kakiA": "lututA",
         "pahaB": "pinggul", "lututB": "pahaB", "kakiB": "lututB"}
# titik ujung tulang (menentukan arah tiap sendi)
UJUNG = {"pinggul": "perut", "perut": "dada", "dada": "leher", "leher": "kepala",
         "kepala": "kepala_atas",
         **{f"bahu{s}": f"siku{s}" for s in "AB"}, **{f"siku{s}": f"tangan{s}" for s in "AB"},
         **{f"tangan{s}": f"ujung_tangan{s}" for s in "AB"},
         **{f"paha{s}": f"lutut{s}" for s in "AB"}, **{f"lutut{s}": f"kaki{s}" for s in "AB"},
         **{f"kaki{s}": f"ujung_kaki{s}" for s in "AB"}}
TITIK = SENDI + ["kepala_atas", "ujung_tanganA", "ujung_tanganB", "ujung_kakiA", "ujung_kakiB"]


class _Graf:
    """Graf piksel di dalam siluet, untuk jarak yang mengikuti bentuk tubuh."""

    def __init__(self, mask, biaya=None):
        self.mask = mask
        self.no = np.full(mask.shape, -1)
        self.yx = np.argwhere(mask)
        self.no[mask] = np.arange(len(self.yx))
        baris, kolom, nilai = [], [], []
        H, W = mask.shape
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            y, x = self.yx[:, 0], self.yx[:, 1]
            y2, x2 = y + dy, x + dx
            ok = (y2 < H) & (x2 >= 0) & (x2 < W)
            a, b = self.no[y[ok], x[ok]], self.no[y2[ok], x2[ok]]
            ok2 = b >= 0
            a, b = a[ok2], b[ok2]
            w = np.full(len(a), np.hypot(dy, dx))
            if biaya is not None:
                w *= (biaya[self.yx[a, 0], self.yx[a, 1]] + biaya[self.yx[b, 0], self.yx[b, 1]]) / 2
            baris.append(a)
            kolom.append(b)
            nilai.append(w)
        self.A = sparse.csr_matrix(
            (np.concatenate(nilai), (np.concatenate(baris), np.concatenate(kolom))),
            shape=(len(self.yx), len(self.yx)))

    def dekat(self, x, y):
        d = np.hypot(self.yx[:, 0] - y, self.yx[:, 1] - x)
        return int(d.argmin())


def _deret(baris, x):
    """Rentang piksel terisi pada satu baris yang memuat (atau terdekat ke) x."""
    xs = np.flatnonzero(baris)
    if not len(xs):
        return int(x), int(x)
    x = int(xs[np.abs(xs - x).argmin()])
    a = b = x
    while a > 0 and baris[a - 1]:
        a -= 1
    while b < len(baris) - 1 and baris[b + 1]:
        b += 1
    return a, b


def sendi_otomatis(alpha):
    """Tebak posisi sendi. Hasil: {nama: [u, v]}."""
    asli = alpha > 127
    ys, xs = np.nonzero(asli)
    asli = asli[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    H = 400
    W = max(20, round(asli.shape[1] * H / asli.shape[0]))
    mask = cv2.resize(asli.astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_AREA) > 100
    label, n = ndimage.label(mask, np.ones((3, 3)))
    if n > 1:
        mask = label == 1 + np.argmax(np.bincount(label.ravel())[1:])
    dt = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]

    pita = dt.copy()
    pita[:int(0.2 * H)] = 0
    pita[int(0.42 * H):] = 0
    cy, cx = np.unravel_index(pita.argmax(), pita.shape)
    atas = int(np.flatnonzero(mask.any(1))[0])
    ux = float(np.nonzero(mask[atas:atas + int(0.05 * H) + 1])[1].mean())

    lebar = lambda y, x: (lambda a, b: b - a + 1)(*_deret(mask[y], x))
    lebar_kepala = max(lebar(y, ux) for y in range(atas + 2, atas + int(0.1 * H)))
    leher_y = int(0.18 * H)
    for y in range(atas + int(0.08 * H), int(0.32 * H)):
        if lebar(y, ux) > 1.6 * lebar_kepala:
            leher_y = y
            break

    # lengan terbentang (pose T/A): tinggi bahu dibaca dari batang lengan di samping badan
    bahu_y = None

    def batang_lengan(x):
        """Tengah batang tipis paling atas pada kolom x (lengan yang terbentang), atau None."""
        if not 0 <= x < W:
            return None
        ys_ = np.flatnonzero(mask[int(0.1 * H):int(0.5 * H), x]) + int(0.1 * H)
        if not len(ys_):
            return None
        putus = np.flatnonzero(np.diff(ys_) > 1)
        akhir = ys_[putus[0]] if len(putus) else ys_[-1]
        tebal = akhir - ys_[0] + 1
        return (ys_[0] + akhir) / 2 if tebal < 0.13 * H and akhir < 0.45 * H else None

    tinggi_lengan = []
    for tanda in (-1, 1):
        dekat, jauh = (batang_lengan(int(cx + tanda * f * H)) for f in (0.19, 0.28))
        # hanya lengan yang hampir mendatar (pose T), bukan pose A
        if dekat is not None and jauh is not None and abs(dekat - jauh) < 0.055 * H:
            tinggi_lengan.append(dekat)
    if len(tinggi_lengan) == 2:
        bahu_y = float(np.mean(tinggi_lengan)) + 0.01 * H
        leher_y = int(np.clip(bahu_y - 0.05 * H, 0.1 * H, 0.34 * H))

    # selangkangan: celah paling tinggi di bawah badan, dengan kaki di kiri dan kanannya
    calon = []
    jangkau, turun = int(0.16 * H), int(0.16 * H)
    for x in range(max(0, cx - int(0.06 * H)), min(W, cx + int(0.06 * H) + 1)):
        kiri, kanan = slice(max(0, x - jangkau), x), slice(x + 1, x + jangkau)
        for y in np.flatnonzero(~mask[int(0.46 * H):int(0.78 * H), x]) + int(0.46 * H):
            y = int(y)
            # celah sungguhan: ada kaki di kedua sisi, dan keduanya masih berlanjut jauh ke bawah
            if (mask[y, kiri].any() and mask[y, kanan].any()
                    and mask[y + turun:, kiri].any() and mask[y + turun:, kanan].any()):
                calon.append((y, x))
                break
    sel_y, sel_x = min(calon) if calon else (int(0.58 * H), cx)
    pinggul_y = int(np.clip(sel_y - 0.06 * H, 0.38 * H, 0.62 * H))
    px = int((cx + sel_x) / 2)
    # garis pemisah kaki kiri/kanan: dibaca di daerah kaki (badan bisa miring terhadap telapak)
    tengah_kaki, baris_kaki = [], []
    for y in range(int(0.74 * H), int(0.92 * H)):
        xs_ = np.flatnonzero(mask[y])
        if len(xs_):
            baris_kaki.append(y)
            putus = np.flatnonzero(np.diff(xs_) > 1)
            if len(putus):                       # dua kaki terpisah: tengah celah terlebar
                k = putus[np.argmax(np.diff(xs_)[putus])]
                tengah_kaki.append((xs_[k] + xs_[k + 1]) / 2)
            else:
                tengah_kaki.append((xs_[0] + xs_[-1]) / 2)
    if len(baris_kaki) > 8:                      # garis miring: kaki pada badan yang berputar
        miring, awal_x = np.polyfit(baris_kaki, tengah_kaki, 1)
    else:
        miring, awal_x = 0.0, float(sel_x)
    belah = np.clip(miring * np.arange(H) + awal_x, 0, W - 1)
    kolom = np.arange(W)[None, :]

    dada_y = leher_y + int(0.09 * H)
    a, b = _deret(mask[min(leher_y + int(0.07 * H), H - 1)], cx)
    setengah = min((b - a) / 2, 0.16 * H)
    t = {
        "kepala_atas": (ux, atas + 2),
        "kepala": (ux, max(atas + 0.06 * H, leher_y - 0.03 * H)),
        "leher": ((ux + cx) / 2, leher_y + 0.015 * H),
        "dada": (cx, dada_y),
        "perut": ((cx + px) / 2, (dada_y + pinggul_y) / 2),
        "pinggul": (px, pinggul_y),
    }

    # --- lengan: titik terjauh dari dada, dengan kaki diputus di pinggul ---
    tanpa_kaki = mask.copy()
    for y in range(pinggul_y - 2, pinggul_y + 3):
        i, j = _deret(mask[y], px)
        tanpa_kaki[y, i:j + 1] = False
    g = _Graf(tanpa_kaki)
    jarak = dijkstra(g.A, directed=False, indices=g.dekat(cx, dada_y))
    medial = _Graf(mask, 1.0 / (dt ** 1.5 + 0.5))

    def jalur(dari, ke, pecahan):
        mulai, akhir = medial.dekat(*dari), medial.dekat(*ke)
        _, pra = dijkstra(medial.A, directed=False, indices=mulai, return_predecessors=True)
        rute = [akhir]
        while pra[rute[-1]] >= 0:
            rute.append(pra[rute[-1]])
        p = medial.yx[rute[::-1]][:, ::-1].astype(float)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        return [(float(np.interp(f * s[-1], s, p[:, 0])), float(np.interp(f * s[-1], s, p[:, 1])))
                for f in pecahan]

    for s, tanda in (("A", -1), ("B", 1)):
        bahu = (cx + tanda * setengah * 0.78, leher_y + 0.06 * H if bahu_y is None else bahu_y)
        sisi = (np.sign(g.yx[:, 1] - cx) == tanda) & (g.yx[:, 0] < 0.82 * H) & np.isfinite(jarak)
        sisi &= np.abs(g.yx[:, 1] - cx) > setengah * 0.8
        if sisi.any():
            i = np.flatnonzero(sisi)[np.argmax(jarak[sisi])]
            ujung = (float(g.yx[i, 1]), float(g.yx[i, 0]))
        else:
            ujung = (cx + tanda * setengah * 1.6, 0.55 * H)
        if jarak[sisi].max(initial=0) < 0.18 * H:      # lengan menempel badan
            ujung = (cx + tanda * setengah * 1.3, 0.55 * H)
        t[f"bahu{s}"] = bahu
        t[f"ujung_tangan{s}"] = ujung
        t[f"siku{s}"], t[f"tangan{s}"] = jalur(bahu, ujung, (0.46, 0.8))

        # --- kaki: titik terendah di masing-masing sisi ---
        sisi_mask = mask & ((kolom - belah[:, None]) * tanda > 0)
        sisi_mask[:pinggul_y] = False
        yy, xx = np.nonzero(sisi_mask)
        if len(yy):
            bawah = yy >= yy.max() - int(0.015 * H)
            tip = (float(xx[bawah].mean()), float(yy[bawah].max()))
        else:
            tip = (px + tanda * setengah * 0.6, H - 1)
        i, j = _deret(mask[min(pinggul_y + 2, H - 1)], px)
        paha = (px + tanda * min((j - i) / 2, 0.14 * H) * 0.55, pinggul_y + 0.025 * H)
        t[f"paha{s}"] = paha
        t[f"ujung_kaki{s}"] = tip
        t[f"lutut{s}"], t[f"kaki{s}"] = jalur(paha, tip, (0.47, 0.88))

    return {k: [round(float(np.clip(t[k][0] / W, 0, 1)), 4),
                round(float(np.clip(t[k][1] / H, 0, 1)), 4)] for k in TITIK}


def lengan_menyatu(alpha, titik):
    """Benar bila lengan memeluk badan atau memegang benda, sehingga tidak bisa digerakkan:
    kedua tangan hasil tebakan tidak simetris dan salah satu lengan tidak terpisah dari badan."""
    m = alpha > 127
    ys, xs = np.nonzero(m)
    h, w = m.shape
    tinggi = (ys.max() - ys.min() + 1)
    a, b, dada = (np.array([titik[k][0] * w, titik[k][1] * h]) / tinggi
                  for k in ("ujung_tanganA", "ujung_tanganB", "dada"))
    if abs((a[0] - dada[0]) + (b[0] - dada[0])) < 0.1 and abs(a[1] - b[1]) < 0.12:
        return False
    m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    H = 400
    W = max(20, round(m.shape[1] * H / m.shape[0]))
    m = cv2.resize(m.astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_AREA) > 100
    cx = np.median(np.nonzero(m[int(0.2 * H):int(0.4 * H)])[1])
    baris = range(int(0.34 * H), int(0.6 * H))
    for tanda in (-1, 1):                      # seberapa sering ada batang lengan terpisah di sisi ini
        n = 0
        for y in baris:
            tepi = np.flatnonzero(np.diff(np.r_[0, m[y].astype(np.int8), 0])).reshape(-1, 2)
            n += any(((x0 + x1) / 2 - cx) * tanda > 0.13 * H and 0.015 * H < x1 - x0 < 0.13 * H
                     and not x0 <= cx < x1 for x0, x1 in tepi)
        if n / len(baris) < 0.4:
            return True
    return False


def _segmen(j):
    hasil = [(j, UJUNG[j])]
    if j == "pinggul":
        hasil += [(j, "pahaA"), (j, "pahaB")]
    if j == "dada":
        hasil += [(j, "bahuA"), (j, "bahuB")]
    return hasil


def bobot(v_px, mask, titik_px, muka, lengan=True):
    """Bobot kulit (skinning) untuk rangka humanoid. lengan=False: tulang lengan tidak dipakai
    (badan tanpa lengan, karena lengannya mesh tersendiri)."""
    segmen = [[] if not lengan and j.startswith(("bahu", "siku", "tangan")) else
              [(titik_px[a], titik_px[b]) for a, b in _segmen(j)] for j in SENDI]
    return bobot_umum(v_px, mask, segmen, muka)


def bobot_umum(v_px, mask, segmen, muka):
    """v_px: verteks (kolom, baris) pada peta mask. segmen: per sendi, daftar ruas (a, b).

    Jarak diukur DI DALAM siluet, jadi anggota gerak tidak ikut menarik badan.
    """
    sk = min(1.0, 260 / max(mask.shape))
    W, H = max(4, round(mask.shape[1] * sk)), max(4, round(mask.shape[0] * sk))
    m = cv2.resize(mask.astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_AREA) > 90
    g = _Graf(m)
    _, (iy, ix) = ndimage.distance_transform_edt(~m, return_indices=True)
    x = np.clip((v_px[:, 0] * sk).round().astype(int), 0, W - 1)
    y = np.clip((v_px[:, 1] * sk).round().astype(int), 0, H - 1)
    node = g.no[iy[y, x], ix[y, x]]

    D = np.full((len(v_px), len(segmen)), 1e4)
    for k, ruas in enumerate(segmen):
        sumber = set()
        for a, b in ruas:
            for f in np.linspace(0, 1, 40):
                p = (a * (1 - f) + b * f) * sk
                xi, yi = int(np.clip(p[0], 0, W - 1)), int(np.clip(p[1], 0, H - 1))
                sumber.add(int(g.no[iy[yi, xi], ix[yi, xi]]))
        if sumber:
            d = dijkstra(g.A, directed=False, indices=list(sumber), min_only=True)[node]
            D[:, k] = np.where(np.isfinite(d), d, 1e4)
    w = (D + 0.012 * max(W, H)) ** -5.0
    w /= w.sum(1, keepdims=True)

    # haluskan bobot di sepanjang permukaan agar lipatan sendi mulus
    i = muka.ravel()
    j = np.roll(muka, -1, axis=1).ravel()
    A = sparse.coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])),
                          shape=(len(v_px),) * 2).tocsr()
    A.data[:] = 1
    A = sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(6):
        w = 0.4 * w + 0.6 * (A @ w)
    return rapikan_bobot(w)


def rapikan_bobot(w):
    """Ambil 4 bobot terbesar, sesuai aturan GLB: jumlah tepat 1, slot kosong indeks 0."""
    if w.shape[1] < 4:
        w = np.c_[w, np.zeros((len(w), 4 - w.shape[1]))]
    idx = np.argsort(-w, axis=1)[:, :4]
    nilai = np.take_along_axis(w, idx, 1)
    nilai /= nilai.sum(1, keepdims=True)
    nilai[nilai < 1e-3] = 0
    nilai /= nilai.sum(1, keepdims=True)
    nilai = nilai.astype(np.float32)
    nilai[:, 0] = 1 - nilai[:, 1:].sum(1)
    idx[nilai == 0] = 0
    return idx.astype(np.uint8 if w.shape[1] < 256 else np.uint16), nilai
