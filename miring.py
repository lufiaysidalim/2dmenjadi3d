"""Tampak miring (3/4): cari sudut kameranya dari siluet, lalu pakai fotonya untuk
tekstur sisi yang tidak terlihat dari depan atau belakang.

Caranya analisis-lewat-sintesis, tanpa AI: model diputar ke ratusan sudut, siluetnya
dibandingkan dengan siluet foto, sudut yang paling cocok dipakai.
"""

import cv2
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components

import mesher

TINGGI = 144            # tinggi siluet pembanding


def rotasi(yaw, elevasi):
    """Matriks dunia -> kamera. yaw 0 = depan; positif = kamera bergeser ke kanan objek."""
    a, b = np.radians(yaw), np.radians(elevasi)
    Ry = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return Rx @ Ry


def _taruh(mask_kecil):
    kanvas = np.zeros((TINGGI, TINGGI * 3), bool)
    h, w = mask_kecil.shape
    w = min(w, TINGGI * 3)
    x = (TINGGI * 3 - w) // 2
    kanvas[:h, x:x + w] = mask_kecil[:, :w]
    return kanvas


def _siluet_foto(alpha):
    h, w = alpha.shape
    lebar = max(2, round(w * TINGGI / h))
    return _taruh(cv2.resize(alpha, (lebar, TINGGI), interpolation=cv2.INTER_AREA) > 127)


def _siluet_model(titik, R):
    p = titik @ R[:2].T
    lo, hi = p.min(0), p.max(0)
    skala = (TINGGI - 1) / max(hi[1] - lo[1], 1e-6)
    x = ((p[:, 0] - lo[0]) * skala).astype(np.int32)
    y = ((hi[1] - p[:, 1]) * skala).astype(np.int32)
    kanvas = np.zeros((TINGGI, int(x.max()) + 1), np.uint8)
    kanvas[y, x] = 1
    kanvas = cv2.morphologyEx(np.pad(kanvas, 4), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))[4:-4, 4:-4]
    return _taruh(kanvas > 0)


def _iou(a, b):
    gabung = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / gabung if gabung else 0.0


def cari_sudut(titik, alpha, elevasi, manual=None, lapor=lambda t: None):
    """(yaw, elevasi, kecocokan) terbaik. titik: awan titik rapat pada permukaan model."""
    foto = _siluet_foto(alpha)
    nilai = lambda y, e: _iou(foto, _siluet_model(titik, rotasi(y, e)))
    if manual is not None:
        e = max(elevasi, key=lambda e: nilai(manual, e))
        return float(manual), float(e), nilai(manual, e)
    kandidat = []
    sudut = [s * t for t in range(18, 165, 6) for s in (1, -1)]
    for k, y in enumerate(sudut):
        if k % 8 == 0:
            lapor(f"Mencari sudut tampak miring: {k} dari {len(sudut)}...")
        for e in elevasi:
            # sedikit memihak sisi depan dan kamera dari atas (paling lazim)
            kandidat.append((nilai(y, e) + (0.012 if abs(y) < 90 else 0.0) + (0.006 if e >= 0 else 0.0), y, e))
    _, y0, e0 = max(kandidat)
    terbaik = max((nilai(y, e), y, e) for y in range(y0 - 5, y0 + 6) for e in (e0 - 6, e0 - 3, e0, e0 + 3, e0 + 6))
    return float(terbaik[1]), float(terbaik[2]), float(terbaik[0])


def _cocok_warna(foto, w, q, warna_quad, yaw, elev):
    """Korelasi terang-gelap antara foto dan model (dengan tekstur sekarang) pada satu sudut."""
    kam = w @ rotasi(yaw, elev).T
    lo, hi = kam[:, :2].min(0), kam[:, :2].max(0)
    skala = (TINGGI - 1) / max(hi[1] - lo[1], 1e-6)
    xy = np.c_[(kam[:, 0] - lo[0]) * skala, (hi[1] - kam[:, 1]) * skala]
    lebar = int(xy[:, 0].max()) + 2
    model, isi = np.zeros((TINGGI, lebar), np.uint8), np.zeros((TINGGI, lebar), np.uint8)
    pts = np.round(xy[q]).astype(np.int32)
    for k in np.argsort(kam[q][..., 2].mean(1)):              # dari yang terjauh
        cv2.fillConvexPoly(model, pts[k], int(warna_quad[k]))
        cv2.fillConvexPoly(isi, pts[k], 1)
    rgb = cv2.resize(foto[..., :3], (lebar, TINGGI), interpolation=cv2.INTER_AREA)
    ada = (isi > 0) & (cv2.resize(foto[..., 3], (lebar, TINGGI), interpolation=cv2.INTER_AREA) > 127)
    if ada.sum() < 100:
        return 0.0
    abu = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (0, 0), 1.2)
    a, b = abu[ada].astype(float), cv2.GaussianBlur(model, (0, 0), 1.2)[ada].astype(float)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-9))


def _jauh_dari_penghalang(pusat, sel):
    """Tolak quad di dekat tepi bagian yang lebih depan: di situ foto mudah meleset."""
    iu = ((pusat[:, 0] - pusat[:, 0].min()) / sel).astype(int)
    iv = ((pusat[:, 1] - pusat[:, 1].min()) / sel).astype(int)
    buffer = np.full((iu.max() + 1, iv.max() + 1), -1e18)
    np.maximum.at(buffer, (iu, iv), pusat[:, 2])
    return pusat[:, 2] >= ndimage.maximum_filter(buffer, 5)[iu, iv] - 6 * sel


def _buang_pulau(pilih, q, terkecil):
    """Bercak kecil yang berdiri sendiri lebih mengganggu daripada membantu."""
    i = q.ravel()
    milik = np.repeat(np.arange(len(q)), 4)
    M = sparse.coo_matrix((np.ones(len(i)), (milik, i)), shape=(len(q), int(q.max()) + 1)).tocsr()
    M = M[pilih]
    if not M.shape[0]:
        return pilih
    _, label = connected_components(M @ M.T, directed=False)
    hasil = pilih.copy()
    hasil[np.flatnonzero(pilih)[np.bincount(label)[label] < terkecil]] = False
    return hasil


def _samakan_warna(rgb, mask, acuan, mask_acuan):
    """Samakan rata-rata dan kontras warna dengan foto utama supaya sambungan halus."""
    a, b = rgb[mask].astype(np.float32), acuan[mask_acuan].astype(np.float32)
    faktor = np.clip(b.std(0) / np.maximum(a.std(0), 1), 0.75, 1.3)
    return np.clip((rgb.astype(np.float32) - a.mean(0)) * faktor + b.mean(0), 0, 255).astype(np.uint8)


def pasang(v, q, uv, sisi, atlas, normal, fotos, p, rebah, lapor=lambda teks: None):
    """Tambahkan satu kolom petak di atlas untuk foto miring.

    v dalam satuan peta (sebelum direbahkan). fotos: daftar RGBA tampak miring.
    Hasil: uv, sisi, atlas, normal, laporan.
    """
    R0 = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]]) if rebah else np.eye(3)
    w = v @ R0.T
    w = w - (w.max(0) + w.min(0)) / 2
    sudut4 = w[q]
    pusat = sudut4.mean(1)
    n = np.cross(sudut4[:, 2] - sudut4[:, 0], sudut4[:, 3] - sudut4[:, 1])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    titik = np.concatenate([w, pusat, (sudut4 + np.roll(sudut4, -1, axis=1)).reshape(-1, 3) / 2])
    sel = 1.5 * np.linalg.norm(w[q[:, 1]] - w[q[:, 0]], axis=1).mean()

    T, pad = int(p["tekstur"]), 4
    isi = T - 2 * pad
    elevasi = (20, 35, 50, 65) if rebah else (-8, 0, 10, 20, 30)
    manual = p.get("sudut_miring")
    manual = float(manual) if manual not in (None, "") else None

    depan_mask = atlas[pad:T - pad, pad:T - pad]                  # petak foto utama
    acuan_mask = np.abs(depan_mask.astype(int) - depan_mask[0, 0]).sum(2) > 12
    pandangan, laporan = [], []
    tengah_uv = uv.mean(1)
    rgb_quad = atlas[np.clip((tengah_uv[:, 1] * atlas.shape[0]).astype(int), 0, atlas.shape[0] - 1),
                     np.clip((tengah_uv[:, 0] * atlas.shape[1]).astype(int), 0, atlas.shape[1] - 1)]
    warna_quad = cv2.cvtColor(rgb_quad[None], cv2.COLOR_RGB2GRAY)[0]
    for nomor, rgba in enumerate(fotos[:2]):
        rgba, _ = mesher.rapatkan(rgba)
        sudut_manual = manual if nomor == 0 else None
        yaw, elev, cocok = cari_sudut(titik, rgba[..., 3], elevasi, sudut_manual, lapor)
        if sudut_manual is None:
            # siluet kiri dan kanan sering sama persis (bentuk simetris depan-belakang):
            # warna yang menentukan arah mana yang benar
            lain = (-yaw, -elev)
            if _iou(_siluet_foto(rgba[..., 3]), _siluet_model(titik, rotasi(*lain))) > cocok - 0.03:
                if (_cocok_warna(rgba, w, q, warna_quad, *lain)
                        > _cocok_warna(rgba, w, q, warna_quad, yaw, elev) + 0.01):
                    yaw, elev = lain
        catatan = dict(sudut=round(yaw), elevasi=round(elev), kecocokan=round(100 * cocok), dipakai=0)
        laporan.append(catatan)
        if cocok < 0.6 and manual is None:
            continue                # pose atau objek di foto ini berbeda: lebih baik tidak dipakai
        warna = mesher.ubah_ukuran(mesher.rembes(rgba), isi, isi)
        alpha = mesher.ubah_ukuran(rgba[..., 3], isi, isi) > 127
        if acuan_mask.sum() > 500:
            warna = _samakan_warna(warna, alpha, depan_mask, acuan_mask)
        pandangan.append(dict(yaw=yaw, elev=elev, warna=warna, alpha=alpha, catatan=catatan))
    if len(pandangan) == 1 and len(fotos) == 1:
        # benda yang simetris kiri-kanan: cerminan foto mengisi sisi seberangnya
        a = pandangan[0]
        pandangan.append(dict(yaw=-a["yaw"], elev=a["elev"], warna=a["warna"][:, ::-1],
                              alpha=a["alpha"][:, ::-1], catatan=a["catatan"]))
    if not pandangan:
        return uv, sisi, atlas, normal, laporan

    # arah kamera tiap petak lama, untuk membandingkan siapa yang melihat quad paling tegak
    arah_lama = mesher.ARAH @ R0.T
    skor = np.clip((n * arah_lama[sisi]).sum(1), 0, 1)
    uv = uv.copy()
    uv[..., 0] *= 0.75                                  # atlas menjadi 4 kolom
    sisi = sisi.copy()
    atlas = np.concatenate([atlas, np.full((2 * T, T, 3), 128, np.uint8)], axis=1)
    netral = np.full((2 * T, T, 3), 0, np.uint8)
    netral[:] = (128, 128, 255)
    normal = np.concatenate([normal, netral], axis=1)

    for k, pd in enumerate(pandangan):
        R = rotasi(pd["yaw"], pd["elev"])
        d = R[2]                                        # arah menuju kamera
        s = n @ d
        kam = w @ R.T
        lo, hi = kam[:, :2].min(0), kam[:, :2].max(0)
        u = (kam[q][..., 0] - lo[0]) / max(hi[0] - lo[0], 1e-6)
        t = (hi[1] - kam[q][..., 1]) / max(hi[1] - lo[1], 1e-6)
        u, t = np.clip(u, 0, 1), np.clip(t, 0, 1)
        # tepi foto dikikis sedikit supaya latar tidak ikut menempel
        aman = cv2.erode(pd["alpha"].astype(np.uint8), np.ones((3, 3), np.uint8),
                         iterations=max(1, isi // 200)) > 0
        di_foto = aman[(t * (isi - 1)).astype(int), (u * (isi - 1)).astype(int)].all(1)
        kam_pusat = pusat @ R.T
        terlihat = mesher._terlihat(kam_pusat, 2, 1, sel) & _jauh_dari_penghalang(kam_pusat, sel)
        sampel = pd["warna"][(t.mean(1) * (isi - 1)).astype(int), (u.mean(1) * (isi - 1)).astype(int)]
        # warna yang bertolak belakang dengan tekstur sekarang tanda posisinya meleset
        mirip = np.linalg.norm(sampel.astype(float) - rgb_quad, axis=1) < 130
        pilih = (s > skor * 1.12 + 0.03) & (s > 0.5) & di_foto & terlihat & mirip
        pilih = _buang_pulau(pilih, q, max(20, len(q) // 250))
        y0, x0 = k * T, 3 * T
        atlas[y0:y0 + T, x0:x0 + T] = cv2.copyMakeBorder(pd["warna"], pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        uv[pilih, :, 0] = (x0 + pad + u[pilih] * isi) / (4 * T)
        uv[pilih, :, 1] = (y0 + pad + t[pilih] * isi) / (2 * T)
        sisi[pilih] = 6 + k
        skor[pilih] = s[pilih]
        pd["catatan"]["dipakai"] += int(pilih.sum())
    return uv, sisi, atlas, normal, laporan
