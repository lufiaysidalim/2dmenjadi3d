"""Memisahkan lembar gambar menjadi tampilan depan/belakang/kiri/kanan/atas/bawah."""

import cv2
import numpy as np
from scipy import ndimage


def latar_polos(rgba, isi_celah=False, toleransi=18):
    """Alpha untuk gambar berlatar polos. None jika latarnya tidak polos."""
    rgb = rgba[..., :3].astype(np.float32)
    tepi = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    latar = np.median(tepi, axis=0)
    if (np.linalg.norm(tepi - latar, axis=1) < toleransi).mean() < 0.94:
        return None
    jarak = np.linalg.norm(rgb - latar, axis=2)
    objek = cv2.morphologyEx((jarak > toleransi).astype(np.uint8), cv2.MORPH_OPEN,
                             np.ones((3, 3), np.uint8)) > 0
    # bayangan lantai: terang, hampir tanpa warna, di bagian bawah, menyambung ke latar
    baris = np.flatnonzero(objek.any(1))
    if len(baris) and latar.mean() > 170:
        bawah = int(baris[-1] - 0.14 * (baris[-1] - baris[0]))
        pucat = (jarak < 85) & (np.ptp(rgb, axis=2) < 16)
        label, _ = ndimage.label(pucat | ~objek)
        bayang = pucat & np.isin(label, np.unique(label[~objek]))
        bayang[:bawah] = False
        objek &= ~bayang
        objek = cv2.morphologyEx(objek.astype(np.uint8), cv2.MORPH_OPEN,
                                 np.ones((3, 3), np.uint8)) > 0

    # lubang kecil (kilap, garis putih) selalu ditutup; lubang besar hanya jika diminta
    lubang = ndimage.binary_fill_holes(objek) & ~objek
    if isi_celah:
        objek |= lubang
    else:
        label, n = ndimage.label(lubang)
        if n:
            luas = np.bincount(label.ravel())
            kecil = luas < 0.001 * objek.size
            kecil[0] = False
            objek |= kecil[label]
    if not 0.003 < objek.mean() < 0.97:
        return None
    return objek.astype(np.uint8) * 255


def deteksi(alpha, satukan=False):
    """Kotak tiap objek terpisah, diurutkan per baris lalu kiri ke kanan."""
    mask = (alpha > 127).astype(np.uint8)
    r = max(3, int(max(mask.shape) * 0.008)) | 1
    gabung = cv2.dilate(mask, np.ones((r, r), np.uint8))
    n, label = cv2.connectedComponents(gabung)
    kotak = []
    for i in range(1, n):
        ys, xs = np.nonzero((label == i) & (mask > 0))
        if len(xs):
            kotak.append((len(xs), int(xs.min()), int(ys.min()),
                          int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)))
    if not kotak:
        return []
    terbesar = max(k[0] for k in kotak)
    kotak = sorted((k for k in kotak if k[0] >= 0.05 * terbesar), key=lambda k: -k[0])[:6]
    kotak = [list(k[1:]) for k in kotak]

    if satukan:
        kotak = _satukan_tumpuk(kotak, 0.07 * mask.shape[0])

    # baris = kotak-kotak yang rentang vertikalnya saling tumpang tindih
    baris, batas = [], -1
    for k in sorted(kotak, key=lambda k: k[1]):
        if k[1] >= batas:
            baris.append([])
        baris[-1].append(k)
        batas = max(batas, k[1] + k[3])
    return [k for b in baris for k in sorted(b, key=lambda k: k[0])]


def _satukan_tumpuk(kotak, celah_maks):
    """Gabungkan pecahan satu objek yang terputus atas-bawah (hasil AI)."""
    kotak = sorted(kotak, key=lambda k: k[1])
    i = 0
    while i < len(kotak):
        x, y, w, h = kotak[i]
        for j in range(i + 1, len(kotak)):
            x2, y2, w2, h2 = kotak[j]
            tumpang = min(x + w, x2 + w2) - max(x, x2)
            if tumpang > 0.6 * min(w, w2) and y2 - (y + h) < celah_maks:
                nx, ny = min(x, x2), min(y, y2)
                kotak[i] = [nx, ny, max(x + w, x2 + w2) - nx, max(y + h, y2 + h2) - ny]
                del kotak[j]
                break
        else:
            i += 1
    return kotak


def tebak_label(kotak):
    """Tebakan awal nama tampilan. Pengguna selalu bisa mengubahnya."""
    n = len(kotak)
    if n == 0:
        return []
    label = [None] * n
    label[0] = "depan"
    w0, h0 = kotak[0][2], kotak[0][3]
    bebas = ["belakang", "kiri", "kanan", "atas", "bawah"]

    def ambil(*pilihan):
        for p in pilihan:
            if p in bebas:
                bebas.remove(p)
                return p
        return bebas.pop(0) if bebas else "abaikan"

    for i in range(1, n):
        w, h = kotak[i][2], kotak[i][3]
        sama_w = abs(w / w0 - 1) < 0.15
        sama_h = abs(h / h0 - 1) < 0.15
        if sama_w and sama_h:
            label[i] = ambil("belakang", "kiri", "kanan")
        elif sama_h:
            label[i] = ambil("kiri", "kanan")
        elif sama_w:
            label[i] = ambil("atas", "bawah")
        elif h < 0.6 * h0:          # jauh lebih pendek: kemungkinan tampak atas
            label[i] = ambil("atas", "bawah")
        else:
            label[i] = ambil()
    return label
