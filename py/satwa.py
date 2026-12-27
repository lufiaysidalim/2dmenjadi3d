"""Model hewan dari 6 tampak (depan, belakang, atas, kiri, kanan, bawah).

Cara membentuknya dipilih dari database data/satwa.json:
  rangka : irisan siluet depan, samping, dan atas, lalu penampang dibulatkan (hewan berkaki, ular)
  renang : siluet samping digembungkan selebar tampak atas, sirip tetap tipis (ikan, hiu)
  terbang: badan dari depan dan atas, sayap berupa lembaran tipis mengikuti lengkungnya
  laba   : denah dari tampak atas, kaki dilengkungkan naik-turun
Warna tiap titik dicampur dari semua foto yang melihat titik itu.

Koordinat kisi: x ke kiri hewan, y ke atas, z ke depan (hewan menghadap +z).
"""

import json
import os

import cv2
import numpy as np

import audit_geometri
from scipy import ndimage

import gerak
import anatomi
import cocokkan
import kepala_mata
import mesher
import templat
import reliabilitas

TEPI = 3                                   # voxel kosong di sekeliling kisi


# ---------------------------------------------------------------- menyiapkan tampak
def _rapat(img):
    ys, xs = np.nonzero(img[..., 3] > 127)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _tengahkan(img, batas=1.0):
    """Geser foto depan/atas sehingga sumbu simetri badan berada tepat di tengah (ekor atau kepala yang
    miring membuat kotak pembatasnya tidak berpusat pada badan)."""
    m = img[:int(batas * len(img)), :, 3] > 127
    w = m.shape[1]
    m = cv2.resize(m.astype(np.uint8), (200, 200), interpolation=cv2.INTER_NEAREST) > 0
    terbaik = (-1.0, 100)
    for c2 in range(130, 271):                                   # 2 x sumbu, 0.33 .. 0.67 lebar
        cermin = c2 - 1 - np.arange(200)
        sah = (cermin >= 0) & (cermin < 200)
        sama = (m[:, sah] & m[:, cermin[sah]]).sum()
        nilai = sama / max(1, m.sum())
        if nilai > terbaik[0]:
            terbaik = (nilai, c2 / 2)
    sumbu = int(round(terbaik[1] / 200 * w))
    kiri, kanan = max(0, w - 2 * sumbu), max(0, 2 * sumbu - w)
    return cv2.copyMakeBorder(img, 0, 0, kiri, kanan, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))


def _ukur(mask, w, h):
    return cv2.resize(mask.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_AREA) > 110


def _gabung(a, b, batas):
    """Satukan dua foto yang seharusnya sama bentuk; bila terlalu berbeda, pakai yang pertama."""
    if b is None:
        return a[..., 3] > 127
    h, w = a.shape[:2]
    ma, mb = a[..., 3] > 127, _ukur(b[..., 3] > 127, w, h)
    iou = (ma & mb).sum() / max(1, (ma | mb).sum())
    return ma | mb if iou > batas else ma


def _tanpa_lantai(mask):
    """Buang garis bayangan lantai: lapisan tipis dan lebar di bawah telapak."""
    h, w = mask.shape
    tegak = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN,
                             np.ones((max(3, int(0.045 * h)) | 1, 1), np.uint8)) > 0
    tipis = mask & ~tegak
    tipis[:int(0.86 * h)] = False
    n, label, st, _ = cv2.connectedComponentsWithStats(tipis.astype(np.uint8))
    hasil = mask.copy()
    for k in range(1, n):
        if st[k, 2] > 3 * st[k, 3] and st[k, 2] > 0.07 * w:
            hasil[label == k] = False
    # serpihan lepas (sisa bayangan) tidak ikut membentuk
    n, label, st, _ = cv2.connectedComponentsWithStats(hasil.astype(np.uint8))
    if n > 2:
        luas = st[1:, cv2.CC_STAT_AREA]
        lepas = 1 + np.flatnonzero((luas < 0.03 * luas.max()) | (st[1:, 3] < 0.06 * h))
        hasil &= ~np.isin(label, lepas[lepas != 1 + luas.argmax()])
    return hasil


def _warna_sisi(img, sumbu_atas=True, n=48):
    """Profil warna (Lab) sepanjang lebar foto, diambil dari bagian atas (atau bawah) tiap kolom."""
    lab = cv2.cvtColor(img[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    m = img[..., 3] > 127
    hasil = np.zeros((img.shape[1], 3), np.float32)
    ada = np.zeros(img.shape[1], bool)
    for x in range(img.shape[1]):
        y = np.flatnonzero(m[:, x])
        if len(y):
            k = max(1, len(y) // 3)
            hasil[x] = np.median(lab[y[:k] if sumbu_atas else y[-k:], x], axis=0)
            ada[x] = True
    i = np.arange(img.shape[1])
    hasil = np.stack([np.interp(i, i[ada], hasil[ada, c]) for c in range(3)], 1).astype(np.float32)
    return cv2.resize(hasil[None], (n, 1), interpolation=cv2.INTER_AREA)[0]


def _arahkan(img, rasio, samping, atas_foto):
    """Putar foto atas/bawah sehingga sumbu badan tegak dan warnanya cocok dengan foto samping.

    rasio = lebar / panjang badan. Hasil: tampak atas berkepala di bawah, tampak bawah berkepala di atas."""
    acuan = _warna_sisi(samping, atas_foto)                    # indeks 0 = ekor, akhir = kepala
    acuan = acuan - acuan.mean(0)
    pilihan = []
    for k in range(4):
        r = np.ascontiguousarray(np.rot90(img, k))
        bentuk = abs(np.log(r.shape[1] / r.shape[0] / rasio))
        profil = _warna_sisi(np.ascontiguousarray(np.rot90(r, 1)), True)      # kolom = baris dari atas
        # rot90(r, 1): baris paling atas r menjadi kolom paling kiri
        profil = profil - profil.mean(0)
        if not atas_foto:
            profil = profil[::-1]                              # tampak bawah: kepala di atas
        galat = np.abs(profil - acuan).mean()
        tinggi = (samping[..., 3] > 127).sum(0).astype(np.float32)          # per kolom: ekor .. kepala
        baris = (r[..., 3] > 127).sum(1).astype(np.float32)                 # tampak atas: ekor di atas
        if not atas_foto:
            baris = baris[::-1]
        a, b = (cv2.resize(t[None], (48, 1), interpolation=cv2.INTER_AREA)[0] for t in (tinggi, baris))
        galat += 40 * np.abs(a / a.max() - b / b.max()).mean()
        pilihan.append((bentuk * 60 + galat, k, r))
    return min(pilihan, key=lambda t: t[0])[2]


# ---------------------------------------------------------------- bahan bentuk
def _sdf(mask, lebih=0.8):
    mask = np.pad(mask, TEPI)
    luar = ndimage.distance_transform_edt(~mask)
    dalam = ndimage.distance_transform_edt(mask)
    return (np.where(mask, dalam - 0.5, 0.5 - luar) + lebih).astype(np.float32)


def _deret(M, sumbu):
    """Untuk tiap voxel: pusat dan setengah panjang deretan terisi sepanjang sumbu."""
    n = M.shape[sumbu]
    bentuk = [1] * M.ndim
    bentuk[sumbu] = n
    i = np.arange(n, dtype=np.int16).reshape(bentuk)
    awal = np.maximum.accumulate(np.where(M, np.int16(-1), i), axis=sumbu) + 1
    balik = np.where(np.flip(M, sumbu), np.int16(-1), i)
    akhir = n - 2 - np.flip(np.maximum.accumulate(balik, axis=sumbu), sumbu)
    return (awal + akhir).astype(np.float32) / 2, np.maximum(akhir - awal + 1, 1).astype(np.float32) / 2


def _bulatkan(F, sumbu_a, sumbu_b, p):
    """Penampang superelips: tiap irisan dibulatkan menurut lebar deretan pada dua arah."""
    M = F > 0
    jumlah, terkecil = 0.0, None
    for sumbu in (sumbu_a, sumbu_b):
        pusat, setengah = _deret(M, sumbu)
        bentuk = [1] * 3
        bentuk[sumbu] = M.shape[sumbu]
        i = np.arange(M.shape[sumbu], dtype=np.float32).reshape(bentuk)
        jumlah = jumlah + np.minimum(np.abs(i - pusat) / (setengah + 0.35), 1.2) ** p
        terkecil = setengah if terkecil is None else np.minimum(terkecil, setengah)
        del pusat
    G = (1 - jumlah ** (1 / p)) * terkecil + 0.9
    return np.where(M, np.minimum(F, G.astype(np.float32)), F)


def _irisan(fm=None, sm=None, tm=None, bentuk=None):
    """Volume dari siluet depan (y,x), samping (y,z), dan atas (z,x). bentuk = (nx, ny, nz)."""
    F = np.full(bentuk, 1e3, np.float32)
    if fm is not None:
        F = np.minimum(F, _sdf(fm).T[:, :, None])
    if sm is not None:
        F = np.minimum(F, _sdf(sm)[None, :, :])
    if tm is not None:
        F = np.minimum(F, _sdf(tm).T[:, None, :])
    return F


def _buang_serpih(F, batas=0.02):
    label, n = ndimage.label(F > 0)
    if n > 1:
        luas = np.bincount(label.ravel())
        luas[0] = 0
        buang = (label > 0) & (luas[label] < batas * luas.max())
        F[buang] = -1.0
    return F


def _sumbu_voxel(bentuk):
    nx, ny, nz = bentuk
    return (np.arange(nx, dtype=np.float32)[:, None, None],
            np.arange(ny, dtype=np.float32)[None, :, None],
            np.arange(nz, dtype=np.float32)[None, None, :])


def _bagian_tengah(mask_baris, cx):
    """Setengah lebar deretan yang memuat (atau terdekat dengan) kolom cx pada tiap baris."""
    hasil = np.zeros(len(mask_baris), np.float32)
    for j, baris in enumerate(mask_baris):
        tepi = np.flatnonzero(np.diff(np.r_[0, baris.astype(np.int8), 0])).reshape(-1, 2)
        if len(tepi):
            a, b = min(tepi, key=lambda t: 0 if t[0] <= cx < t[1] else min(abs(t[0] - cx), abs(t[1] - cx)))
            hasil[j] = (b - a) / 2
    return hasil


def _isi_kolom(mask):
    """Pusat dan setengah tinggi (baris) seluruh isi tiap kolom; kolom kosong diisi dari tetangganya."""
    ada = mask.any(0)
    awal = mask.argmax(0).astype(np.float32)
    akhir = (mask.shape[0] - 1 - mask[::-1].argmax(0)).astype(np.float32)
    i = np.arange(mask.shape[1])
    awal = np.interp(i, i[ada], awal[ada])
    akhir = np.interp(i, i[ada], akhir[ada])
    return ((awal + akhir) / 2).astype(np.float32), ((akhir - awal + 1) / 2).astype(np.float32)


# ---------------------------------------------------------------- cara membentuk
def _bentuk_rangka(fm, sm, tm, D, bentuk):
    F = _irisan(fm, sm, tm, bentuk)
    # tampak yang tidak cocok satu sama lain bisa menghapus bagian badan: longgarkan tampak atas
    terlihat = (F[TEPI:-TEPI, TEPI:-TEPI, TEPI:-TEPI] > 0).any(0)
    if (terlihat & sm).sum() < 0.82 * sm.sum():
        tm = cv2.dilate(tm.astype(np.uint8), np.ones((1, max(3, tm.shape[1] // 10)), np.uint8)) > 0
        F = _irisan(fm, sm, tm, bentuk)
    F = _bulatkan(F, 0, 1, float(D.get("pangkat", 2.6)))
    return _bulatkan(F, 0, 2, 3.5)


def _bentuk_berkaki(fm, sm, tm, D, bentuk):
    """Hewan berkaki: badan berpenampang bulat (tinggi dari samping, lebar dari atas), kaki dan ekor
    bawah dari irisan depan dan samping lalu dibulatkan seperti tabung."""
    nx, ny, nz = bentuk
    X, Y, Z = _sumbu_voxel(bentuk)
    cx = (nx - 1) / 2
    ny0, nz0 = sm.shape
    nx0 = fm.shape[1]
    # tinggi perut: batas bawah siluet samping di antara kaki depan dan belakang
    ada = sm.any(0)
    dasar = np.where(ada, sm.argmax(0), ny0).astype(float)              # baris 0 = tanah
    tengah = dasar[int(0.3 * nz0):int(0.7 * nz0)]
    perut = float(np.percentile(tengah[tengah < ny0], 85)) if (tengah < ny0).any() else 0.0
    # lebar badan: deretan tengah tampak atas (kaki dan kumis yang tipis dibuang dulu)
    k = max(3, int(float(D.get("batas_kaki", 0.2)) * nx0)) | 1
    inti = cv2.morphologyEx(tm.astype(np.uint8), cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    if inti.sum() < 0.35 * tm.sum():
        inti = tm
    lebar = _bagian_tengah(inti, (nx0 - 1) / 2)
    ekor = _bagian_tengah(tm, (nx0 - 1) / 2)
    lebar = np.where(lebar > 0, lebar, ekor)
    lebar = ndimage.gaussian_filter1d(np.pad(lebar, TEPI, mode="edge"), 0.025 * nz0 + 1)
    # tinggi penampang tiap irisan: dari perut sampai punggung
    atas = np.zeros(nz0)
    bawah = np.zeros(nz0)
    for z in range(nz0):
        y = np.flatnonzero(sm[:, z])
        if len(y):
            atas[z] = y[-1]
            y = y[y >= perut - 0.02 * ny0]
            bawah[z] = y[0] if len(y) else atas[z]
    atas = ndimage.gaussian_filter1d(np.pad(atas + TEPI, TEPI, mode="edge"), 1.2)
    bawah = ndimage.gaussian_filter1d(np.pad(bawah + TEPI, TEPI, mode="edge"), 2.0)
    yc = ((atas + bawah) / 2).astype(np.float32)[None, None, :]
    hy = (np.maximum(atas - bawah, 0) / 2 + 0.6).astype(np.float32)[None, None, :]
    hx = (lebar + 0.4).astype(np.float32)[None, None, :]
    p = float(D.get("pangkat", 2.5))
    norm = ((np.abs(X - cx) / hx) ** p + (np.abs(Y - yc) / hy) ** p) ** (1 / p)
    badan = ((1 - norm) * np.minimum(hx, hy) + 0.6).astype(np.float32)
    del norm
    longgar = max(1, int(0.015 * ny0))
    k3 = np.ones((3, 3), np.uint8)
    ff = _sdf(cv2.dilate(fm.astype(np.uint8), k3, iterations=longgar) > 0, 0.6)
    ff = cv2.GaussianBlur(ff, (0, 0), 0.02 * ny0 + 0.5).T[:, :, None]
    ss = _sdf(sm, 0.8)[None, :, :]
    badan = np.minimum(np.minimum(badan, ff), ss)
    # kaki, belalai, ujung ekor: hanya di irisan yang siluet sampingnya turun di bawah perut
    turun = ndimage.binary_dilation(ada & (dasar < perut - 0.025 * ny0), iterations=2)
    kaki = np.minimum(_sdf(fm, 0.8).T[:, :, None], ss)
    kaki = np.minimum(kaki, (perut + TEPI + 0.05 * ny0) - Y)
    kaki = np.minimum(kaki, np.where(np.pad(turun, TEPI), 8.0, -1.0).astype(np.float32)[None, None, :])
    tt = cv2.dilate(tm.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=2) > 0
    st = _sdf(tt, 0.8).T[:, None, :]
    kaki = np.minimum(kaki, st)
    if not D.get("kaki_samping"):                     # kaki di bawah badan, tidak melebar ke samping
        kaki = np.minimum(kaki, hx + 0.5 - np.abs(X - cx))
    kaki = _bulatkan(kaki.astype(np.float32), 0, 2, 2.2)
    F = np.maximum(badan, kaki)
    # kepala, telinga, dan tanduk yang menjulang di atas punggung: lebarnya dari tampak depan
    punggung = float(np.median(atas[TEPI + int(0.3 * nz0):TEPI + int(0.65 * nz0)]))
    if atas[TEPI + int(0.75 * nz0):].max() > punggung + 0.03 * ny0:
        kepala = np.minimum(np.minimum(_sdf(fm, 0.8).T[:, :, None], ss), st)
        kepala = np.minimum(kepala, Y - (punggung - 0.12 * ny0))
        kepala = np.minimum(kepala, Z - (TEPI + 0.62 * nz0))
        # ekor atau kaki yang tampak menjulur di foto depan tidak ikut menjadi bagian kepala
        kepala = np.minimum(kepala, 1.15 * float(lebar.max()) - np.abs(X - cx))
        kepala = _bulatkan(kepala.astype(np.float32), 0, 2, 2.3)
        F = np.maximum(F, _bulatkan(kepala, 0, 1, 2.6))
    return F


def _deret_1d(baris):
    """[(awal, akhir+1), ...] deretan terisi pada satu baris."""
    return np.flatnonzero(np.diff(np.r_[0, baris.astype(np.int8), 0])).reshape(-1, 2)


def _ukuran_kaki(fm, batas, lebar_badan):
    """Jarak kaki dari sumbu dan setengah lebarnya, dari sela kaki pada tampak depan."""
    ny0, nx0 = fm.shape
    jauh, lebar = [], []
    for y in range(max(1, int(0.03 * ny0)), max(2, int(batas))):
        r = [(a, b) for a, b in _deret_1d(fm[y]) if b - a >= 0.04 * nx0]
        if len(r) >= 2:
            (a1, b1), (a2, b2) = r[0], r[-1]
            jauh.append(((a2 + b2) - (a1 + b1)) / 4)
            lebar.append(((b1 - a1) + (b2 - a2)) / 4)
    if len(jauh) >= 3:
        xo, wx = float(np.median(jauh)), float(np.median(lebar))
    else:
        xo, wx = 0.55 * lebar_badan, 0.45 * lebar_badan
    xo = float(np.clip(xo, 0.45 * lebar_badan, 0.8 * lebar_badan))
    wx = float(np.clip(wx, 0.28 * lebar_badan, 0.55 * lebar_badan))
    return xo, min(wx, xo - 0.7)                       # selalu ada sela antara kaki kiri dan kanan


def _dua_lintasan(baris_, telapak=0):
    """Pisahkan deretan kaki pada foto samping menjadi dua kaki, diikuti dari atas (perut) ke bawah.

    Dua kaki yang berimpit mendapat deretan yang sama. Kaki yang terangkat berhenti di telapaknya: ia tidak
    disambung ke kaki yang menapak."""
    if not baris_:
        return {}, {}
    lazim = float(np.median([b - a for rr in baris_.values() for a, b, _ in rr]))
    hasil, lalu, habis = ({}, {}), [None, None], [False, False]
    for y in sorted(baris_, reverse=True):
        rr = []
        for a, b, k in sorted(baris_[y]):
            if b - a > 1.6 * lazim and y > telapak:             # dua kaki menempel menjadi satu deretan lebar
                rr += [(a, int(a + lazim + 0.5), k), (int(b - lazim), b, k)]
            else:
                rr.append((a, b, k))
        jeda = lambda t, i: max(t[0], lalu[i][0]) - min(t[1], lalu[i][1])       # negatif = berimpit
        if len(rr) > 1 and lalu[0] is not None and lalu[0] == lalu[1]:           # satu paha bercabang dua
            pilih = [rr[0], rr[-1]]
        elif lalu[0] is None:
            pilih = [rr[0], rr[-1]]
        else:
            dekat = [[t for t in rr if jeda(t, i) < 0.6 * lazim] for i in (0, 1)]
            pilih = [None, None]
            for i in (0, 1):
                if habis[i]:
                    continue
                if dekat[i]:
                    pilih[i] = min(dekat[i], key=lambda t: jeda(t, i))
                elif dekat[1 - i] and not habis[1 - i]:             # kaki ini terangkat: berhenti di telapaknya
                    habis[i] = True
                else:                                               # kedua lintasan bergeser: ambil yang terdekat
                    pilih[i] = min(rr, key=lambda t: jeda(t, i))
        for i in (0, 1):
            if pilih[i] is not None and not habis[i]:
                hasil[i][y] = pilih[i]
                lalu[i] = pilih[i][:2]
    return hasil


def _bentuk_kaki4(fm, sm, tm, D, bentuk):
    """Hewan berkaki empat: foto samping menjadi patokan. Badan dan kepala berpenampang bulat,
    tiap kaki dibuat sendiri sebagai tabung (kiri dan kanan terpisah), belalai dan ekor tunggal di tengah."""
    nx, ny, nz = bentuk
    X, Y, Z = _sumbu_voxel(bentuk)
    cx = (nx - 1) / 2
    ny0, nz0 = sm.shape
    nx0 = fm.shape[1]
    ada = sm.any(0)
    dasar = np.where(ada, sm.argmax(0), ny0).astype(float)              # baris 0 = tanah
    # berdiri = ada kolong: kolom-kolom di tengah badan yang perutnya tidak menyentuh tanah.
    # Hewan duduk, meringkuk, atau bertengger dibentuk dengan cara lain.
    tengah = dasar[int(0.25 * nz0):int(0.75 * nz0)]
    kolong = tengah[(tengah > 0.09 * ny0) & (tengah < 0.65 * ny0)]
    perut = float(min(np.percentile(kolong, 65), 0.6 * ny0)) if len(kolong) else 0.0
    if len(kolong) < float(D.get("kolong", 0.08)) * nz0 or perut < float(D.get("tinggi_kolong", 0.22)) * ny0:
        return CARA[D.get("duduk", "berkaki")](fm, sm, tm, dict(D, pangkat=2.4), bentuk)

    # lebar badan dari tampak atas
    k = max(3, int(float(D.get("batas_kaki", 0.2)) * nx0)) | 1
    inti = cv2.morphologyEx(tm.astype(np.uint8), cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    if inti.sum() < 0.35 * tm.sum():
        inti = tm
    lebar = _bagian_tengah(inti, (nx0 - 1) / 2)
    lebar = np.where(lebar > 0, lebar, _bagian_tengah(tm, (nx0 - 1) / 2))
    lebar = ndimage.gaussian_filter1d(lebar, 0.025 * nz0 + 1)
    lebar_badan = float(np.median(lebar[int(0.3 * nz0):int(0.7 * nz0)]))

    # badan + kepala: semua yang di atas garis perut
    atas, bawah = np.zeros(nz0), np.zeros(nz0)
    badan_ada = np.zeros(nz0, bool)
    for z in range(nz0):
        y = np.flatnonzero(sm[:, z])
        y = y[y >= perut - 1]
        if len(y):
            r = _deret_1d(sm[int(perut) - 1:, z])
            a, b = max(r, key=lambda t: t[1] - t[0])                    # deretan terpanjang: badan
            bawah[z], atas[z] = a + int(perut) - 1, b + int(perut) - 2
            badan_ada[z] = True
    i = np.arange(nz0)
    atas = np.where(badan_ada, atas, np.interp(i, i[badan_ada], atas[badan_ada]))
    bawah = np.where(badan_ada, bawah, np.interp(i, i[badan_ada], bawah[badan_ada]))
    atas = ndimage.gaussian_filter1d(atas, 1.0)
    bawah = ndimage.gaussian_filter1d(bawah, 1.5)
    yc = np.pad((atas + bawah) / 2 + TEPI, TEPI, mode="edge").astype(np.float32)
    hy = np.pad(np.maximum(atas - bawah, 0) / 2 + 0.6, TEPI, mode="edge").astype(np.float32)
    hx = np.pad(lebar + 0.4, TEPI, mode="edge").astype(np.float32)
    # lebar badan yang terlihat dari depan, di ketinggian antara perut dan dagu
    dari_depan = _bagian_tengah(fm[int(perut):int(perut + 0.18 * ny0) + 1], (nx0 - 1) / 2)
    dari_depan = float(np.median(dari_depan[dari_depan > 0])) if (dari_depan > 0).any() else 0.0
    batas_hx = np.clip(dari_depan, float(D.get("gemuk", 0.85)) * hy, 1.12 * hy)
    hx = np.minimum(hx, batas_hx + 0.8)                                  # tampak atas sering ikut memuat kaki
    batas_hx = float(np.median(batas_hx[int(0.3 * nz0) + TEPI:int(0.7 * nz0) + TEPI]))
    lebar_badan = min(lebar_badan, float(np.median(hx[TEPI + int(0.3 * nz0):TEPI + int(0.7 * nz0)])))
    p = float(D.get("pangkat", 2.2))
    norm = ((np.abs(X - cx) / hx[None, None, :]) ** p
            + (np.abs(Y - yc[None, None, :]) / hy[None, None, :]) ** p) ** (1 / p)
    badan = ((1 - norm) * np.minimum(hx, hy)[None, None, :] + 0.5).astype(np.float32)
    del norm
    badan = np.minimum(badan, np.where(np.pad(badan_ada, TEPI), 8.0, -1.0).astype(np.float32)[None, None, :])
    ss = _sdf(sm, 0.7)[None, :, :]
    badan = np.minimum(badan, ss)
    # kepala: lebar dan bentuk (termasuk telinga) dari tampak depan, panjangnya dari tampak samping
    z0 = float(D.get("mulai_kepala", 0.72)) * nz0
    tinggi_kepala = atas[int(z0):].max()
    leher = perut + float(D.get("dagu", 0.35)) * max(tinggi_kepala - perut, 1.0)
    if fm[int(leher):].any():
        kepala_fm = fm.copy()
        kepala_fm[:int(leher) - 2] = False
        # bahu, duri, atau lengan yang ikut terlihat dari depan bukan bagian kepala
        lebih = float(D.get("kepala_lebar", 1.2)) * float(np.max(batas_hx)) if np.ndim(batas_hx) else \
            float(D.get("kepala_lebar", 1.2)) * float(batas_hx)
        kepala_fm &= (np.abs(np.arange(nx0) - (nx0 - 1) / 2) <= lebih)[None, :]
        n_, label_, st_, pusat_ = cv2.connectedComponentsWithStats(kepala_fm.astype(np.uint8))
        if n_ > 1:                                                      # ujung ekor di samping tidak ikut
            tengah_ = [k for k in range(1, n_) if st_[k, 0] <= nx0 / 2 <= st_[k, 0] + st_[k, 2]]
            if tengah_:
                kepala_fm = label_ == max(tengah_, key=lambda k: st_[k, 4])
        # dagu menyempit ke arah leher, tidak berupa lantai rata
        puncak_ = int(np.flatnonzero(kepala_fm.any(1))[-1])
        pita = max(3.0, 0.4 * (puncak_ - leher))
        lebar_maks = float(kepala_fm.sum(1).max()) / 2 + 1
        jauh_x = np.abs(np.arange(nx0) - (nx0 - 1) / 2)
        for y in range(max(0, int(leher) - 2), min(ny0, int(leher + pita) + 1)):
            t = np.clip((y - leher) / pita, 0, 1)
            kepala_fm[y] &= jauh_x <= 0.75 * lebar_badan + np.sqrt(t) * max(lebar_maks - 0.75 * lebar_badan, 0)
        # digembungkan: bagian tengah muka setebal kepala, telinga dan pipi tipis membulat
        jarak = ndimage.distance_transform_edt(kepala_fm)
        r = max(2.0, float(np.percentile(jarak[kepala_fm], 92)))
        gembung = 0.22 + 0.78 * np.sqrt(np.clip(jarak / r, 0, 1) * (2 - np.clip(jarak / r, 0, 1)))
        zd, zb = np.zeros(ny0), np.zeros(ny0)
        isi_y = np.zeros(ny0, bool)
        for y in range(ny0):
            z = np.flatnonzero(sm[y, int(z0):])
            if len(z):
                zb[y], zd[y], isi_y[y] = z[0] + int(z0), z[-1] + int(z0), True
        j = np.arange(ny0)
        zd, zb = (ndimage.gaussian_filter1d(np.interp(j, j[isi_y], t[isi_y]), 1.0) for t in (zd, zb))
        zc = (zd + zb) / 2
        hz = (zd - zb) / 2 + 0.6
        g = np.pad(gembung, TEPI, mode="edge").astype(np.float32)          # (y, x)
        zc3 = np.pad(zc + TEPI, TEPI, mode="edge").astype(np.float32)
        hz3 = np.pad(hz, TEPI, mode="edge").astype(np.float32)
        tebal = (hz3[:, None] * g).T[:, :, None]
        kepala = np.minimum(_sdf(kepala_fm, 0.7).T[:, :, None], tebal - np.abs(Z - zc3[None, :, None]))
        kepala = np.minimum(kepala, ss + 0.3).astype(np.float32)
        # di daerah kepala, badan tidak boleh lebih lebar daripada kepala menurut tampak depan
        di_kepala = (Z > TEPI + z0 + 0.06 * nz0) & (Y > TEPI + leher + 0.3 * pita)
        badan = np.where(di_kepala, np.minimum(badan, np.minimum(_sdf(kepala_fm, 1.2).T[:, :, None], ss)), badan)
        badan = np.maximum(badan, kepala)
    D["_kepala"] = (z0 / nz0, leher / ny0)

    # kaki, belalai, ujung ekor: tiap deretan pada tiap ketinggian di bawah perut menjadi satu tabung
    anggota = sm.copy()
    anggota[int(perut) + 1:] = False
    n, label, st, pusat = cv2.connectedComponentsWithStats(anggota.astype(np.uint8), connectivity=4)
    xo, wx = _ukuran_kaki(fm, perut, lebar_badan)
    kaki = np.full(bentuk, -3.0, np.float32)
    xs = X[:, 0, 0]
    zs = np.arange(nz, dtype=np.float32) - TEPI
    naik = int(0.16 * ny0) + 2                        # pangkal kaki menyatu ke dalam badan
    gemuk_anggota = [0.0] + [float(np.median((label == c).sum(1)[(label == c).any(1)])) for c in range(1, n)]
    # pembanding "gemuk" hanya dari bagian yang berbentuk kaki: secuil garis perut setinggi 1-2 piksel
    # sangat lebar, dan dulu membuat kedua kaki asli dikira ekor lalu menyatu di tengah
    grup = {False: {}, True: {}}                      # kaki belakang, kaki depan: baris -> [(awal, akhir, skala)]

    def tabung_(y, zc, hz, hxx, xc, k_):
        hz, hxx = hz * k_, hxx * k_
        d = np.sqrt(((xs - xc) / hxx)[:, None] ** 2 + ((zs - zc) / hz)[None, :] ** 2)
        nilai = ((1 - d) * min(hxx, hz) + 0.5).astype(np.float32)
        j = y + TEPI
        kaki[:, j, :] = np.maximum(kaki[:, j, :], np.clip(nilai, -3, None))

    gemuk_maks = max([gemuk_anggota[c] for c in range(1, n) if st[c, 3] >= max(4, 0.4 * perut)]
                     or gemuk_anggota)
    for c in range(1, n):
        x0, y0, w, h, luas = st[c]
        if luas < 0.002 * sm.sum():
            continue
        berdiri = (y0 <= 0.09 * ny0 and 0.06 * nz0 < pusat[c][0] < 0.9 * nz0
                   and gemuk_anggota[c] >= 0.45 * gemuk_maks)
        baris_y = list(range(y0, y0 + h))
        deret = {y: _deret_1d(label[y] == c) for y in baris_y}
        if berdiri:                                    # deretan yang tiba-tiba lebar: ekor yang berimpit
            wajar = 1.35 * float(np.median([b - a for rr in deret.values() for a, b in rr] or [1]))
            depan_ = pusat[c][0] > 0.5 * nz0
            deret = {y: [((a, min(b, a + int(wajar))) if depan_ else (max(a, b - int(wajar)), b)) for a, b in rr]
                     for y, rr in deret.items()}
        if berdiri:
            telapak = [(a, b) for y in range(y0 + 1, min(y0 + h, y0 + int(0.1 * ny0) + 2))
                       for a, b in _deret_1d(label[y] == c) if b - a >= 3]
            if telapak:
                af, bf = np.median(np.array(telapak), 0)
                lf = bf - af
                lo_, hi_ = af - (0.35 if pusat[c][0] < 0.5 * nz0 else 0.7) * lf, bf + 0.7 * lf
                deret = {y: [(int(max(a, lo_)), int(min(b, hi_))) for a, b in rr if min(b, hi_) - max(a, lo_) >= 2]
                         for y, rr in deret.items()}
        kecil = {}
        if y0 + h - 1 >= perut - 2 and len(deret[y0 + h - 1]):
            panjang_ = naik if berdiri else naik // 3
            for i_, y in enumerate(range(y0 + h, min(ny0, y0 + h + panjang_))):
                deret[y], kecil[y] = deret[y0 + h - 1], 1 - 0.55 * (i_ + 1) / naik
        lazim = float(np.median([b - a for rr in deret.values() for a, b in rr] or [1]))
        for y, rr in deret.items():
            for a, b in rr:
                if berdiri and b - a >= 0.42 * lazim:      # kaki: kiri atau kanan ditentukan sesudah ini
                    grup[pusat[c][0] > 0.5 * nz0].setdefault(y, []).append((a, b, kecil.get(y, 1.0)))
                else:
                    batas_ = 0.55 if pusat[c][0] > 0.8 * nz0 else 0.3       # belalai lebih tebal daripada ekor
                    hz = max((b - a) / 2, 1.0)
                    tabung_(y, (a + b - 1) / 2, hz, max(1.2, min(hz, batas_ * lebar_badan)), cx, kecil.get(y, 1.0))
    # kaki depan dan belakang: hewan yang sedang melangkah memperlihatkan dua kaki yang berbeda di foto samping.
    # Masing-masing menjadi SATU kaki (kiri atau kanan), bukan digandakan, supaya kakinya tetap empat.
    for di_depan, baris_ in grup.items():
        for tanda, jejak in zip((1, -1) if di_depan else (-1, 1), _dua_lintasan(baris_, 0.1 * ny0)):
            for y, (a, b, k_) in jejak.items():
                hz = max((b - a) / 2, 1.0)
                tabung_(y, (a + b - 1) / 2, max(1.8, min(hz, 2.1 * wx)),
                        max(1.8, min(wx * (1.12 if y < 0.07 * ny0 else 1.0), 1.1 * hz)), cx + tanda * xo, k_)
    # tidak keluar dari garis luar samping; kaki tipis tidak boleh ikut terkikis pada ukuran poligon kecil
    kaki = np.minimum(kaki, (_sdf(sm, 0.5) + 0.4)[None, :, :])
    D["_perut"] = perut
    D["_kaki"] = (xo, wx)
    return np.maximum(badan, kaki)


def _bentuk_renang(fm, sm, tm, D, bentuk):
    nx, ny, nz = bentuk
    X, Y, Z = _sumbu_voxel(bentuk)
    nz0, nx0 = tm.shape
    cx = (nx - 1) / 2
    inti = cv2.morphologyEx(tm.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (max(3, int(0.22 * nx0)) | 1,) * 2)) > 0
    if inti.sum() < 0.2 * tm.sum():
        inti = tm
    lebar = np.pad(_bagian_tengah(inti, (nx0 - 1) / 2), TEPI, mode="edge")[None, None, :]
    lebar = ndimage.gaussian_filter1d(lebar, 2.0, axis=2)
    ss = _sdf(sm, 0.6)                                                      # (y, z)
    pusat, setengah = _isi_kolom(np.pad(sm, TEPI))
    v = np.minimum(np.abs(np.arange(ny)[:, None] - pusat[None, :]) / (setengah[None, :] + 0.5), 1.0)
    jarak = np.maximum(ss, 0)
    tipis = max(1.3, 0.012 * nz)
    # pangkal ekor sempit pada foto atas tetap setebal sirip; tanpa ini seluruh ekor hilang
    lebar = np.maximum(lebar, np.float32(tipis))
    # badan selebar tampak atas; sirip (bagian samping yang sempit) tetap tipis karena jaraknya kecil
    separuh = np.minimum(lebar[0] * np.sqrt(1 - v.astype(np.float32) ** float(D.get("pangkat", 2.0))),
                         np.maximum(tipis, 1.5 * jarak))
    F = np.minimum(separuh[None] - np.abs(X - cx), ss[None])
    # sirip samping: lembaran mendatar di bawah badan, bentuknya dari tampak atas
    st = _sdf(tm, 0.6).T                                                    # (x, z)
    tinggi = pusat - float(D.get("tinggi_sirip", 0.45)) * setengah
    sirip = np.minimum(st[:, None, :], tipis - np.abs(Y - tinggi[None, None, :]))
    sirip = np.minimum(sirip, np.abs(X - cx) - 0.45 * lebar)
    sirip = np.minimum(sirip, np.minimum(Z - (TEPI + 0.3 * nz), TEPI + 0.78 * nz - Z))
    return np.maximum(F, sirip)


def _bentuk_terbang(fm, sm, tm, D, bentuk):
    nx, ny, nz = bentuk
    X, Y, Z = _sumbu_voxel(bentuk)
    cx = (nx - 1) / 2
    b = float(D.get("badan", 0.11)) * nx
    nz0, nx0 = tm.shape
    ff, st = _sdf(fm, 0.6), _sdf(tm, 0.6).T                                 # (y,x) , (x,z)
    lebar = np.pad(np.minimum(_bagian_tengah(tm, (nx0 - 1) / 2), b), TEPI, mode="edge")
    lebar = ndimage.gaussian_filter1d(lebar, 2.0)
    pusat_y, tinggi_y = _isi_kolom(np.pad(fm, TEPI))                        # per kolom x
    tengah = slice(int(cx - b / 2), int(cx + b / 2) + 1)
    yb = float(np.median(pusat_y[tengah]))
    hb = float(np.percentile(tinggi_y[tengah], 40))
    hz = np.minimum(1.15 * lebar, max(hb, 0.6 * b))[None, None, :]
    lebar = lebar[None, None, :]
    u = (X - cx) / np.maximum(lebar, 0.5)
    v = (Y - yb) / np.maximum(hz, 0.5)
    badan = (1 - np.sqrt(u * u + v * v)) * np.minimum(lebar, hz)
    badan = np.minimum(badan, st[:, None, :])
    # ekor burung berupa kipas pipih: tipiskan bagian belakang
    zada = np.flatnonzero(np.pad(tm.any(1), TEPI))
    ekor = np.clip(0.25 + 0.75 * (np.arange(nz) - zada[0]) / (0.33 * (zada[-1] - zada[0])), 0.25, 1)
    pipih = (np.maximum(1.4, hz * ekor[None, None, :].astype(np.float32)) - np.abs(Y - yb))
    badan = np.minimum(badan, pipih)
    # kepala, dada, dan kaki seperti terlihat dari depan: hanya di sekitar tengah badan (lonjong,
    # supaya telinga, kaki, dan ujung ekor di foto depan tidak menjadi tiang)
    zk = np.pad(tm.any(1), TEPI)
    zmid = float(np.average(np.arange(nz), weights=np.maximum(lebar[0, 0], 0) * zk))
    ry = max(1.25 * hb, 0.8 * b)
    jari = np.sqrt(((X - cx) / (0.75 * b)) ** 2 + ((Y - yb) / min(ry, 1.3 * b)) ** 2
                   + ((Z - zmid) / (1.2 * b)) ** 2)
    depan = np.minimum(ff.T[:, :, None], (1 - jari) * 0.75 * b)
    # tampak atas dan samping ikut membatasi, supaya bagian tengah tidak menggelembung seperti bola
    depan = np.minimum(depan, st[:, None, :] + 1.0)
    ss = _sdf(sm, 0.6) if sm is not None else None                           # (y, z)
    if ss is not None and ss.shape == (ny, nz):
        depan = np.minimum(depan, ss[None, :, :] + 1.0)
        badan = np.minimum(badan, ss[None, :, :] + 1.5)
    F = np.maximum(badan, depan)
    # sayap: lembaran miring. Denahnya dari tampak atas, tinggi pita per kolom dari siluet depan
    # (tepi depan dan belakang sayap tidak setinggi), arah miringnya dipilih yang paling cocok dengan tampak samping
    tebal = max(1.6, float(D.get("tebal_sayap", 0.008)) * nx)
    ylo, yhi = _rentang(fm)
    zlo, zhi = _rentang(tm)
    jauh = np.abs(np.arange(fm.shape[1]) - (fm.shape[1] - 1) / 2)
    jauh_t = np.abs(np.arange(nx0) - (nx0 - 1) / 2)
    # di pangkal, siluet depan dan denah masih memuat seluruh badan: pakai ukuran pangkal sayap
    for deret, d_, lebar_ in ((ylo, jauh, fm.shape[1]), (yhi, jauh, fm.shape[1]), (zlo, jauh_t, nx0), (zhi, jauh_t, nx0)):
        for sisi in (np.arange(lebar_) < (lebar_ - 1) / 2, np.arange(lebar_) > (lebar_ - 1) / 2):
            luar = np.flatnonzero(sisi & (d_ > 1.5 * b))
            if len(luar):
                pangkal = luar[np.argmin(d_[luar])]
                deret[sisi & (d_ < d_[pangkal])] = deret[pangkal]
    ylo, yhi, zlo, zhi = (ndimage.gaussian_filter1d(np.pad(t + TEPI, TEPI, mode="edge"), 1.5).astype(np.float32)
                          for t in (ylo, yhi, zlo, zhi))
    y0 = np.minimum(ylo + tebal, (ylo + yhi) / 2)[:, None, None]
    y1 = np.maximum(yhi - tebal, (ylo + yhi) / 2)[:, None, None]
    zlo, zhi = zlo[:, None, None], zhi[:, None, None]
    t = np.clip((Z - zlo) / np.maximum(zhi - zlo, 1.0), 0, 1)
    # pangkal sayap turun menyatu ke badan, seperti bahu
    dx = np.abs(X - cx)
    bahu = np.clip((dx - 0.4 * lebar) / np.maximum(1.5 * b - 0.4 * lebar, 1.0), 0, 1)
    pilihan = []
    for arah in (t, 1 - t):                        # tepi depan lebih tinggi, atau tepi belakang lebih tinggi
        yc = yb + (y0 + arah * (y1 - y0) - yb) * bahu                        # (x, 1, z)
        gx, gz = np.gradient(yc[:, 0, :])
        tegak = np.minimum(np.sqrt(1 + gx ** 2 + gz ** 2), 4.0)[:, None, :]   # tebal diukur tegak lurus lembaran
        sayap = np.minimum(st[:, None, :], tebal - np.abs(Y - yc) / tegak)
        sayap = np.minimum(sayap, dx - 0.4 * lebar).astype(np.float32)
        nilai = 0.0
        if ss is not None:
            bayang = (np.maximum(F, sayap) > 0).any(0)                       # (y, z)
            acuan = ss > 0
            h, w = min(bayang.shape[0], acuan.shape[0]), min(bayang.shape[1], acuan.shape[1])
            nilai = (bayang[:h, :w] & acuan[:h, :w]).sum() / max(1, (bayang[:h, :w] | acuan[:h, :w]).sum())
        pilihan.append((nilai, sayap))
    return np.maximum(F, max(pilihan, key=lambda x: x[0])[1])


def _rentang(mask):
    """Baris pertama dan terakhir yang terisi pada tiap kolom; kolom kosong diisi dari tetangganya."""
    ada = mask.any(0)
    i = np.arange(mask.shape[1])
    awal = mask.argmax(0).astype(np.float32)
    akhir = (mask.shape[0] - 1 - mask[::-1].argmax(0)).astype(np.float32)
    return np.interp(i, i[ada], awal[ada]), np.interp(i, i[ada], akhir[ada])


def _bentuk_sayap_tegak(fm, sm, tm, D, bentuk):
    """Hewan berkaki yang merentangkan sayap (pegasus): badan seperti biasa, sayap dari tampak depan."""
    nx, ny, nz = bentuk
    X, Y, Z = _sumbu_voxel(bentuk)
    cx = (nx - 1) / 2
    b = float(D.get("badan", 0.16)) * nx
    ny0, nx0 = fm.shape
    kolom = np.abs(np.arange(nx0) - (nx0 - 1) / 2) < float(D.get("badan", 0.16)) * nx0
    badan_fm = fm & kolom[None, :]
    badan_tm = tm & kolom[None, :]
    k = max(3, int(0.03 * ny0)) | 1                 # bayangan lantai tipis di kaki depan
    badan_fm = cv2.morphologyEx(badan_fm.astype(np.uint8), cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    F = _bentuk_kaki4(badan_fm, sm, badan_tm, dict(D, pangkat=2.3, mulai_kepala=0.76, kepala_lebar=0.9), bentuk)
    # kepala: foto depan di ketinggian itu masih memuat sayap, jadi lebarnya dibatasi
    di_kepala = (Y > TEPI + 0.64 * ny0) & (Z > TEPI + 0.7 * (nz - 2 * TEPI))
    batas = float(D.get("lebar_kepala", 0.062)) * nx - np.abs(X - cx)
    F = np.where(di_kepala, np.minimum(F, batas), F)
    # sayap: bagian siluet depan di luar badan dan di atas kaki
    sayap = fm.copy()
    sayap[:int((1 - float(D.get("batas_sayap", 0.72))) * ny0)] = False       # baris 0 = tanah
    sf = _sdf(sayap, 0.6)[::1].T                                            # (x, y)
    # sayap adalah lembaran miring: tepi depannya di atas, ujung bulunya menjuntai ke belakang,
    # sehingga cocok dengan tampak depan dan tampak atas sekaligus
    ylo, yhi = _rentang(sayap)
    zlo, zhi = _rentang(tm)
    jauh = np.abs(np.arange(nx0) - (nx0 - 1) / 2)     # di pangkal, tampak atas berisi seluruh badan
    for sisi in (np.arange(nx0) < (nx0 - 1) / 2, np.arange(nx0) > (nx0 - 1) / 2):
        luar = np.flatnonzero(sisi & (jauh > 1.7 * float(D.get("badan", 0.16)) * nx0))
        if len(luar):
            pangkal = luar[np.argmin(jauh[luar])]
            dekat = sisi & (jauh < jauh[pangkal])
            for t in (zlo, zhi, ylo, yhi):
                t[dekat] = t[pangkal]
    ylo, yhi, zlo, zhi = (ndimage.gaussian_filter1d(np.pad(t + TEPI, TEPI, mode="edge"), 2.5).astype(np.float32)
                          for t in (ylo, yhi, zlo, zhi))
    miring = (zhi - zlo) / np.maximum(yhi - ylo, 1.0)
    miring = np.minimum(miring, 0.7)[:, None, None]
    zc = zhi[:, None, None] - np.maximum(yhi[:, None, None] - Y, 0) * miring
    tebal = np.maximum(2.6, float(D.get("tebal_sayap", 0.02)) * nx)        # cukup tebal untuk poligon sedikit
    lembar_ = np.minimum(sf[:, :, None], tebal * np.sqrt(1 + miring ** 2) - np.abs(Z - zc))
    # di bawah perut hanya bulu yang jauh dari kaki yang termasuk sayap
    lembar_ = np.minimum(lembar_, np.abs(X - cx) - np.where(Y > TEPI + 0.55 * ny0, 0.3 * b, 1.0 * b))
    punggung = np.flatnonzero(sm[:, int(0.3 * sm.shape[1]):int(0.6 * sm.shape[1])].any(1))
    if len(punggung):
        lembar_ = np.where((np.abs(X - cx) < 1.5 * b) & (Y > TEPI + punggung[-1] + 0.04 * ny0), -1.0, lembar_)
    return np.maximum(F, lembar_)


def _bentuk_laba(fm, sm, tm, D, bentuk):
    nx, ny, nz = bentuk
    X, Y, Z = _sumbu_voxel(bentuk)
    nz0, nx0 = tm.shape
    st = _sdf(tm, 0.7)                                                      # (z, x)
    T = st > 0
    k = max(3, int(float(D.get("batas_badan", 0.19)) * nx)) | 1
    badan = cv2.morphologyEx(T.astype(np.uint8), cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    jarak = ndimage.distance_transform_edt(~badan)
    jauh = float(np.percentile(jarak[T], 99.5))
    r = np.clip(jarak / max(jauh, 1), 0, 1)
    # kaki: dari pangkal setinggi badan, naik ke lutut, lalu turun sampai ujungnya menyentuh tanah.
    # Tinggi badan, tinggi lutut, dan tebalnya tidak ditebak: beberapa ukuran dicoba, dipakai yang bayangan
    # depan dan sampingnya paling cocok dengan gambar.
    dasar = TEPI + 0.04 * ny
    gemuk = ndimage.distance_transform_edt(badan)
    gemuk = np.sqrt(gemuk / max(1, gemuk.max()))
    acuan_d = np.pad(fm, TEPI).T                                            # (x, y)
    acuan_s = np.pad(sm, TEPI) if sm is not None else None                  # (y, z)
    Yk = Y.astype(np.float32)

    def bentuk_(tinggi, lutut, kaki, perut, ikut_x=Yk, atas=st):
        tinggi_badan = TEPI + tinggi * ny
        pusat = tinggi_badan * (1 - r ** 1.6) + dasar * 0.4 * r ** 1.6 + lutut * ny * np.sin(np.pi * np.minimum(r * 1.1, 1))
        pusat = np.where(badan, tinggi_badan, pusat).astype(np.float32)
        tebal = np.where(badan, np.maximum(perut * ny * gemuk, 2.0), np.clip(atas * kaki, 2.1, None)).astype(np.float32)
        F = tebal.T[:, None, :] - np.abs(ikut_x - pusat.T[:, None, :])
        return np.minimum(F, atas.T[:, None, :]).astype(np.float32)

    def iou(a, b):
        h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
        a, b = a[:h, :w], b[:h, :w]
        return (a & b).sum() / max(1, (a | b).sum())

    def cocok(ukur):
        isi = bentuk_(*ukur) > 0
        n = iou(isi.any(2), acuan_d)
        return n if acuan_s is None else n + iou(isi.any(0), acuan_s)

    ukur = [float(D.get("tinggi_badan", 0.5)), 0.42, 1.2, 0.27]
    terbaik = cocok(ukur)
    pilihan = ((0.3, 0.38, 0.46, 0.54, 0.62), (0.08, 0.16, 0.24, 0.32, 0.42), (1.2, 1.6, 2.0, 2.6), (0.2, 0.27, 0.34, 0.42))
    for putaran in range(2):                       # satu ukuran diubah tiap kali, dua putaran
        for i, nilai_ in enumerate(pilihan):
            for x in nilai_:
                calon = ukur[:i] + [x] + ukur[i + 1:]
                n = cocok(calon)
                if n > terbaik:
                    terbaik, ukur = n, calon
    return bentuk_(*ukur)


CARA = {"rangka": _bentuk_rangka, "kaki4": _bentuk_kaki4, "berkaki": _bentuk_berkaki, "renang": _bentuk_renang, "terbang": _bentuk_terbang,
        "sayap_tegak": _bentuk_sayap_tegak, "laba": _bentuk_laba}


# ---------------------------------------------------------------- tekstur
SISI_FOTO = {                  # arah kamera, lalu (u, v) foto dari posisi kisi ternormal 0..1
    "depan": ((0, 0, 1), lambda x, y, z: (x, 1 - y), 1.3),
    "belakang": ((0, 0, -1), lambda x, y, z: (1 - x, 1 - y), 1.15),
    "kiri": ((1, 0, 0), lambda x, y, z: (1 - z, 1 - y), 1.25),
    "kanan": ((-1, 0, 0), lambda x, y, z: (z, 1 - y), 1.25),
    "atas": ((0, 1, 0), lambda x, y, z: (x, z), 1.0),
    "bawah": ((0, -1, 0), lambda x, y, z: (x, 1 - z), 0.8),
}


def _peta_dalam(isi, arah):
    """Permukaan terdepan dilihat dari suatu arah: (peta, sumbu, tanda)."""
    sumbu = int(np.argmax(np.abs(arah)))
    tanda = int(np.sign(arah[sumbu]))
    n = isi.shape[sumbu]
    a = isi if tanda < 0 else np.flip(isi, sumbu)
    i = a.argmax(sumbu).astype(np.float32)
    i = np.where(a.any(sumbu), i, n)
    peta = i if tanda < 0 else n - 1 - i
    lunak = cv2.erode if tanda > 0 else cv2.dilate
    return lunak(peta.astype(np.float32), np.ones((3, 3), np.uint8)), sumbu, tanda


def _tanpa_sisa_latar(img, alfa):
    """Latar yang masih menempel di tepi atau terjebak di celah lengan dan kaki tidak boleh ikut melukis."""
    rgb = img[..., :3]
    luar = img[..., 3] < 128
    if luar.sum() < 200:
        return alfa
    latar = np.median(rgb[luar], 0)
    isi = rgb[alfa > 127]
    if not len(isi):
        return alfa
    gelap = latar.mean() - np.median(isi.mean(1))          # seberapa lebih gelap hewan daripada latar
    if gelap < 30:                                         # hewan putih atau pucat
        return alfa
    warna = rgb.max(2).astype(np.int16) - rgb.min(2)
    jauh = np.abs(rgb.astype(np.float32) - latar).max(2)
    mirip = ((jauh < 26) & (warna < 14)).astype(np.uint8)
    mirip = cv2.morphologyEx(mirip, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mirip = cv2.dilate(mirip, np.ones((5, 5), np.uint8)) > 0
    # pinggiran terang di sekeliling bulu gelap: campuran latar dan bulu, hanya di jalur tepi
    pita = max(5.0, 0.035 * max(alfa.shape))
    tepi = cv2.distanceTransform(np.pad((~luar).astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1] < pita
    mirip |= tepi & (rgb.mean(2) > latar.mean() - min(60.0, 0.55 * gelap)) & (warna < 26)
    if gelap > 90:                                         # hewan sangat gelap: latar menjalar dari luar
        jalar = (luar | ((jauh < 45) & (warna < 20))).astype(np.uint8)
        n, label = cv2.connectedComponents(jalar, connectivity=4)
        mirip |= np.isin(label, np.unique(label[luar & (jalar > 0)])) & ~luar
    return np.where(mirip, 0, alfa).astype(np.uint8)


def _isi_tersembunyi(warna, yakin, q, nv_, bobot4, kolom, s):
    """Bagian yang tidak terlihat di foto mana pun (sisi dalam kaki, ketiak, bawah ekor) diwarnai
    dengan rembesan warna kulit sekitarnya di sepanjang permukaan 3D, bukan tarikan tepi foto."""
    n = len(q)
    baris = int(np.ceil(n / kolom))
    jum = np.zeros((n, 4, 3), np.float32)       # rata-rata terbobot per sudut quad
    brt = np.zeros((n, 4), np.float32)
    b4 = bobot4.astype(np.float32)
    for j in range(baris):
        k = len(q[j * kolom:(j + 1) * kolom])
        w = warna[j * s:(j + 1) * s, :k * s].reshape(s, k, s, 3)
        y = yakin[j * s:(j + 1) * s, :k * s].reshape(s, k, s)
        y = np.where(y > 0.6, y, 0)             # tepi foto yang meragukan tidak ikut merembes
        brt[j * kolom:j * kolom + k] = np.einsum("aqb,abc->qc", y, b4)
        jum[j * kolom:j * kolom + k] = np.einsum("aqb,aqbd,abc->qcd", y, w, b4, optimize=True)
    total = np.zeros(nv_, np.float32)
    isi = np.zeros((nv_, 3), np.float32)
    np.add.at(total, q.ravel(), brt.ravel())
    np.add.at(isi, q.ravel(), jum.reshape(-1, 3))
    tahu = total > 0.15 * np.median(brt[brt > 0]) if (brt > 0).any() else total > 0
    if not tahu.any():
        return warna
    isi /= np.maximum(total, 1e-6)[:, None]
    a = np.concatenate([q.ravel(), np.roll(q, -1, axis=1).ravel()])
    b = np.concatenate([np.roll(q, -1, axis=1).ravel(), q.ravel()])
    ada = tahu.copy()
    for putaran in range(400):                  # sebarkan ke simpul yang belum berwarna
        baru = np.flatnonzero(~ada[a] & ada[b])
        if not len(baru):
            break
        jml = np.bincount(a[baru], minlength=nv_)
        kena = jml > 0
        for c in range(3):
            isi[kena, c] = np.bincount(a[baru], isi[b[baru], c], minlength=nv_)[kena] / jml[kena]
        ada |= kena
    derajat = np.maximum(np.bincount(a, minlength=nv_), 1)
    for putaran in range(30):                   # haluskan hanya bagian isian
        for c in range(3):
            rata = np.bincount(a, isi[b, c], minlength=nv_) / derajat
            isi[~tahu, c] = rata[~tahu]
    hasil = warna.copy()
    for j in range(baris):
        potong = q[j * kolom:(j + 1) * kolom]
        k = len(potong)
        blok = np.einsum("abc,qcd->qabd", b4, isi[potong], optimize=True)
        blok = blok.transpose(1, 0, 2, 3).reshape(s, k * s, 3)
        t = np.clip((yakin[j * s:(j + 1) * s, :k * s] - 0.1) * 2.5, 0, 1)[..., None]
        hasil[j * s:(j + 1) * s, :k * s] = warna[j * s:(j + 1) * s, :k * s] * t + blok * (1 - t)
    return hasil


def _panggang(v, q, nv, isi, foto, batas, petak_bahan, p, utama=None, muka=None, dominan="seimbang"):
    """Atlas tersendiri: tiap quad mendapat petak kecil, warnanya campuran semua foto yang melihatnya."""
    T = 2048
    n = len(q)
    kolom = int(np.ceil(np.sqrt(n)))
    s = T // kolom
    baris = int(np.ceil(n / kolom))
    # posisi tiap piksel di dalam petak, 0..1 pada quad (piksel tepi = bantalan)
    a = np.clip((np.arange(s) + 0.5 - 1) / (s - 2), 0, 1).astype(np.float32)
    bu, bv = a[None, :], a[:, None]
    bobot4 = np.stack([(1 - bu) * (1 - bv), bu * (1 - bv), bu * bv, (1 - bu) * bv], -1)    # (s, s, 4)
    P = np.zeros((baris * s, kolom * s, 3), np.float32)
    N = np.zeros_like(P)
    for j in range(baris):
        potong = q[j * kolom:(j + 1) * kolom]
        for sumber, tujuan in ((v, P), (nv, N)):
            blok = np.einsum("abk,qkc->qabc", bobot4, sumber[potong].astype(np.float32))
            tujuan[j * s:(j + 1) * s, :len(potong) * s] = blok.transpose(1, 0, 2, 3).reshape(s, len(potong) * s, 3)
    N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-6)

    lo, hi = batas
    Q = np.clip((P - lo) / (hi - lo), 0, 1)
    jumlah = np.zeros(P.shape, np.float32)
    berat = np.zeros(P.shape[:2], np.float32)
    cadangan = np.zeros_like(jumlah)
    berat_cadangan = np.zeros_like(berat)
    yakin = np.zeros_like(berat)                # seberapa pasti warna piksel ini berasal dari foto
    def rata(img):
        return np.median(img[..., :3][img[..., 3] > 200], 0)
    sisi_ = [rata(foto[n_]) for n_ in ("kiri", "kanan") if n_ in foto]
    acuan_warna = np.mean(sisi_, 0) if sisi_ else None
    for nama, img in foto.items():
        arah, uv, kali = SISI_FOTO[nama]
        kali_warna = 1.0
        if acuan_warna is not None and nama not in ("kiri", "kanan"):      # terang-gelap antarfoto disamakan
            kali_warna = np.clip((acuan_warna.mean() + 8) / (rata(img).mean() + 8), 0.84, 1.15)
        d = np.array(arah, np.float32)
        hadap = np.clip(N @ d, 0, 1)
        peta, sumbu, tanda = _peta_dalam(isi, arah)
        lain = [k for k in range(3) if k != sumbu]
        ia = np.clip(np.round(P[..., lain[0]]).astype(int), 0, isi.shape[lain[0]] - 1)
        ib = np.clip(np.round(P[..., lain[1]]).astype(int), 0, isi.shape[lain[1]] - 1)
        terlihat = (P[..., sumbu] - peta[ia, ib]) * tanda > -3.5
        u, w = uv(Q[..., 0], Q[..., 1], Q[..., 2])
        h0, w0 = img.shape[:2]
        mx = (u * (w0 - 1)).astype(np.float32)
        my = (w * (h0 - 1)).astype(np.float32)
        # tepi potongan masih membawa sedikit latar terang: warnai hanya dari bagian dalamnya
        r = max(3, int(round(0.012 * max(h0, w0)))) | 1
        dalam = cv2.erode(img[..., 3], np.ones((r, r), np.uint8))
        if np.count_nonzero(dalam > 127) < 0.55 * np.count_nonzero(img[..., 3] > 127):
            dalam = cv2.erode(img[..., 3], np.ones((3, 3), np.uint8))     # hewan berbagian tipis
        dalam = _tanpa_sisa_latar(img, dalam)
        # isian di luar garis luar diambil lebih dalam lagi: ujung bulu yang tercampur latar membuat bercak pucat
        r2 = max(3, int(round(0.03 * max(h0, w0)))) | 1
        inti = cv2.erode(dalam, np.ones((r2, r2), np.uint8))
        if np.count_nonzero(inti > 127) < 0.55 * np.count_nonzero(dalam > 127):
            inti = dalam
        warna = cv2.remap(mesher.rembes(np.dstack([img[..., :3], inti])), mx, my, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
        kali_muka = None
        if utama is not None and nama == "depan" and "kanan" in foto:
            def kepala_(im, kanan_):
                a_ = im[..., 3] > 200
                if kanan_:                                           # kepala di kanan gambar
                    a_ = a_ & (np.arange(a_.shape[1]) > 0.75 * a_.shape[1])[None, :]
                a_ = a_ & (np.arange(a_.shape[0]) < (1 - utama[1]) * a_.shape[0])[:, None]
                return im[..., :3][a_].mean(0) if a_.sum() > 100 else None
            d_, k_ = kepala_(img, False), kepala_(foto["kanan"], True)
            if d_ is not None and k_ is not None:
                # disamakan per warna, supaya muka dari depan tidak tampak seperti topeng di kepala samping
                rasio_ = np.clip((k_ + 8) / (d_ + 8), 0.68, 1.15)
                kali_muka = 0.2 + 0.8 * rasio_
        if kali_muka is not None:
            warna = np.clip(warna * kali_muka.astype(np.float32), 0, 255).astype(np.uint8)
        elif kali_warna != 1.0:
            warna = cv2.convertScaleAbs(warna, alpha=float(kali_warna))
        alfa = cv2.remap(dalam, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) / 255.0
        # acuan utama mewarnai juga permukaan yang agak miring; pelengkap hanya yang benar-benar menghadapnya
        if dominan not in KELOMPOK:
            pilih, lebih = np.clip((hadap - 0.25) / 0.75, 0, 1) ** 6, 1.0
        elif nama in KELOMPOK[dominan]:
            pilih, lebih = 2.0 * np.clip((hadap - 0.12) / 0.88, 0, 1) ** 4, 3.0
        else:
            pilih, lebih = np.clip((hadap - 0.55) / 0.45, 0, 1) ** 4, 1.0
        if dominan == "atas" and utama is None and muka is None:
            tajam = np.clip((hadap - 0.25) / 0.75, 0, 1) ** 6
            if nama == "atas":                       # mata di tepi foto atas tidak ikut ke pipi
                tajam = np.clip((hadap - 0.8) / 0.2, 0, 1)
            pilih = np.where(Q[..., 2] > 0.7, tajam, pilih)
        g = (pilih * terlihat * kali * mesher.bobot_tampak(p, nama) * (0.03 + 0.97 * alfa)).astype(np.float32)
        if utama is not None:                     # muka: foto depan menang mutlak, supaya tidak ada wajah ganda
            muka_ = ((Q[..., 2] > utama[0]) & (Q[..., 1] > utama[1])
                     & (N[..., 2] > 0.22)).astype(np.float32)
            muka_ *= np.clip((N[..., 2] - 0.45) / 0.3, 0, 1)
            g = g * (1 - 0.97 * muka_) if nama != "depan" else g + 4.0 * muka_ * terlihat * alfa.astype(np.float32)
        if muka is not None and nama == "bawah":     # foto bawah ikut memuat muka: jangan dilukis di dagu
            g = g * (P[..., 2] < muka[0]["ez"] - 1.6 * muka[0]["a"])
        if utama is not None and nama == "bawah":
            g = g * ((Q[..., 2] < utama[0] - 0.06) | (Q[..., 1] < utama[1] - 0.12))
        jumlah += warna * g[..., None]
        berat += g
        yakin = np.maximum(yakin, (alfa * terlihat * np.clip((hadap - 0.15) / 0.3, 0, 1)).astype(np.float32))
        gc = ((hadap ** 2 + 0.02) * (0.03 + 0.97 * alfa) * kali * lebih).astype(np.float32)
        if muka is not None and nama == "bawah":
            gc = gc * np.where(P[..., 2] < muka[0]["ez"] - 1.6 * muka[0]["a"], 1.0, 0.02).astype(np.float32)
        if utama is not None and nama == "bawah":
            gc = gc * np.where((Q[..., 2] < utama[0] - 0.06) | (Q[..., 1] < utama[1] - 0.12), 1.0, 0.02).astype(np.float32)
        cadangan += warna * gc[..., None]
        berat_cadangan += gc
    warna = np.where((berat > 2e-3)[..., None], jumlah / np.maximum(berat, 1e-6)[..., None],
                     cadangan / np.maximum(berat_cadangan, 1e-6)[..., None])

    warna = _isi_tersembunyi(warna, yakin, q, len(v), bobot4, kolom, s)
    if muka is not None:                                      # kepala yang dipatok pada mata
        warna = kepala_mata.lukis(warna, P, N, muka[0], muka[1], muka[3], muka[2], isi.shape, TEPI, mesher.rembes)

    # corak halus bulu/sisik dari close-up, ditempel menurut posisi 3D (tanpa sambungan)
    kuat = float(p.get("corak_kuat", 0.5))
    if petak_bahan is not None and kuat > 0:
        g = cv2.cvtColor(petak_bahan, cv2.COLOR_RGB2GRAY).astype(np.float32)
        g = cv2.resize(g, (256, 256), interpolation=cv2.INTER_AREA)
        g = g - cv2.GaussianBlur(g, (0, 0), 7)
        g = (g / max(1.0, float(g.std())) * 9).astype(np.float32)
        # petak disambung mulus dengan salinannya yang digeser setengah: pinggirnya tidak pernah terlihat
        jendela = (np.sin(np.pi * (np.arange(256, dtype=np.float32) + 0.5) / 256) ** 2).astype(np.float32)
        for sumbu_ in (1, 0):                      # mendatar lalu tegak: tiap langkah benar-benar tanpa sambungan
            w_ = jendela[None, :] if sumbu_ else jendela[:, None]
            g = ((g * w_ + np.roll(g, 128, sumbu_) * (1 - w_)) / np.sqrt(w_ ** 2 + (1 - w_) ** 2)).astype(np.float32)
        ulang = 256 / (0.22 * float(max(isi.shape)))
        bobot = N ** 2
        bobot /= np.maximum(bobot.sum(2, keepdims=True), 1e-6)
        detail = 0
        for sumbu, (i, j) in enumerate(((2, 1), (0, 2), (0, 1))):
            mx = (P[..., i] * ulang).astype(np.float32)
            my = (P[..., j] * ulang).astype(np.float32)
            detail = detail + cv2.remap(g, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) * bobot[..., sumbu]
        warna = warna + (detail * kuat)[..., None]

    atlas = np.zeros((T, T, 3), np.uint8)
    atlas[:baris * s, :kolom * s] = np.clip(warna, 0, 255).astype(np.uint8)
    # petak-petak atlas tidak bersambungan, jadi peta relief dari atlas akan menimbulkan garis
    normal = np.empty_like(atlas)
    normal[:] = (128, 128, 255)
    nomor = np.arange(n)
    x0 = (nomor % kolom) * s
    y0 = (nomor // kolom) * s
    sudut = np.array([[1, 1], [s - 1, 1], [s - 1, s - 1], [1, s - 1]], np.float32)
    uv = (np.stack([x0, y0], 1)[:, None, :] + sudut[None]) / T
    return atlas, normal, uv.astype(np.float32)


# ---------------------------------------------------------------- rangka
def _susun(templat_nama):
    contoh = templat.RANTAI[templat_nama][0]({})
    nama, induk_nama, ujung_nama, rantai = ["akar"], [None], ["akar"], []
    for r in contoh:
        n = len(r["titik"]) - 1
        sendi = []
        for i in range(n):
            sendi.append(len(nama))
            nama.append(f"{r['nama']}{i}")
            induk_nama.append(f"{r['nama']}{i - 1}" if i else r["induk"])
            ujung_nama.append(f"{r['nama']}{i + 1}" if i < n - 1 else f"{r['nama']}_ujung")
        rantai.append(dict(r, sendi=sendi))
    induk = [-1 if x is None else nama.index(x) for x in induk_nama]
    return nama, induk, rantai


def _jalur(titik, n):
    """n + 1 titik berjarak sama sepanjang garis patah."""
    titik = np.asarray(titik, float)
    jarak = np.r_[0, np.cumsum(np.linalg.norm(np.diff(titik, axis=0), axis=1))]
    t = np.linspace(0, jarak[-1], n + 1)
    return np.stack([np.interp(t, jarak, titik[:, k]) for k in range(3)], 1)


def _irisan_z(v, z, lebar):
    pilih = np.abs(v[:, 2] - z) < lebar
    if pilih.sum() < 4:
        pilih = np.argsort(np.abs(v[:, 2] - z))[:30]
    bagian = v[pilih]
    return np.array([np.median(bagian[:, 0]), (bagian[:, 1].min() + bagian[:, 1].max()) / 2, z])


def _posisi_rantai(nama_templat, r, v):
    """Titik-titik (pangkal sampai ujung) satu rantai, dicari dari bentuk model."""
    lo, hi = v.min(0), v.max(0)
    uk = hi - lo
    cx = float(np.median(v[:, 0]))
    z = lambda t: lo[2] + t * uk[2]                        # 0 = ekor, 1 = kepala
    di = lambda t: _irisan_z(v, z(t), 0.04 * uk[2])
    peran, sisi = r["peran"], r["sisi"]
    nama = r["nama"]
    if nama_templat == "laba":
        if peran == "kaki":
            sudut = np.radians((35, 70, 110, 148)[r["urut"]])
            arah = np.array([sisi * np.sin(sudut), 0, np.cos(sudut)])
            tengah = np.array([cx, lo[1] + 0.45 * uk[1], (lo[2] + hi[2]) / 2])
            d = v - tengah
            panjang = np.hypot(d[:, 0], d[:, 2])
            cocok = (d[:, 0] * arah[0] + d[:, 2] * arah[2]) / np.maximum(panjang, 1e-6) > np.cos(np.radians(22))
            ujung = v[cocok][np.argmax(panjang[cocok])] if cocok.any() else tengah + arah * 0.4 * uk.max()
            pangkal = tengah + (ujung - tengah) * 0.2
            lutut = tengah + (ujung - tengah) * 0.6
            lutut[1] = hi[1] - 0.12 * uk[1]
            return [pangkal, lutut, ujung]
        return [di(0.45), di(0.2), di(0.02)]
    if peran == "kaki":
        depan = r["urut"] == 0 if nama_templat != "burung" else True
        if nama_templat in ("burung", "burung_darat"):
            pilih = (v[:, 1] < lo[1] + 0.3 * uk[1]) & ((v[:, 0] - cx) * sisi >= 0)
        else:
            tengah_z = float(np.median(v[v[:, 1] < lo[1] + 0.25 * uk[1], 2])) if nama_templat != "katak" else z(0.5)
            tengah_z = 0.5 * (tengah_z + z(0.5))
            datar = uk[1] < 0.45 * uk[2]                   # hewan melata: kaki menjulur ke samping
            sisi_z = v[:, 2] > tengah_z if depan else v[:, 2] <= tengah_z
            if datar:
                pilih = sisi_z & ((v[:, 0] - cx) * sisi > 0.16 * uk[0])
            else:
                pilih = sisi_z & ((v[:, 0] - cx) * sisi > 0) & (v[:, 1] < lo[1] + 0.3 * uk[1])
        if pilih.sum() < 8:
            kaki = np.array([cx + sisi * 0.25 * uk[0], lo[1], z(0.75 if depan else 0.25)])
        else:
            b = v[pilih]
            if uk[1] < 0.45 * uk[2] and nama_templat not in ("burung", "burung_darat"):
                jauh = (b[:, 0] - cx) * sisi
                kaki = b[jauh >= np.percentile(jauh, 85)].mean(0)
            else:
                kaki = b[b[:, 1] <= np.percentile(b[:, 1], 15)].mean(0)
        pinggul = np.array([cx + (kaki[0] - cx) * 0.55, lo[1] + 0.5 * uk[1], kaki[2]])
        lutut = pinggul * 0.45 + kaki * 0.55
        lutut[0] = cx + (kaki[0] - cx) * 0.9
        jalur = [pinggul, lutut, kaki + [0, 0.02 * uk[1], 0]]
        return jalur
    if peran == "tulang":
        return [di(0.38), di(0.52), di(0.66)]
    if peran == "leher":
        depan = v[v[:, 2] > z(0.86)]
        kepala = depan.mean(0) if len(depan) else di(0.9)
        ujung = v[np.argmax(v[:, 2])]
        pangkal = di(0.62 if nama_templat != "ikan" else 0.55)
        return [pangkal, (pangkal + kepala) / 2, kepala, ujung]
    if peran == "ekor":
        if nama_templat == "belut":
            return [di(t) for t in (0.5, 0.4, 0.3, 0.2, 0.1, 0.02)]
        mulai = 0.5 if nama_templat == "ikan" else 0.3
        return [di(mulai), di(mulai * 0.6), di(mulai * 0.3), v[np.argmin(v[:, 2])]]
    if peran == "sayap":
        bagian = v[(v[:, 0] - cx) * sisi > 0]
        ujung = bagian[np.argmax((bagian[:, 0] - cx) * sisi)]
        bahu = di(0.55) + [sisi * 0.07 * uk[0], 0.06 * uk[1], 0]
        if abs(ujung[0] - cx) < 0.22 * uk[0] or nama_templat == "burung_darat":      # sayap terlipat
            return [bahu, di(0.45) + [sisi * 0.2 * uk[0], 0, 0], di(0.3) + [sisi * 0.12 * uk[0], 0, 0]]
        siku = bahu + (ujung - bahu) * 0.35
        return [bahu, siku, bahu + (ujung - bahu) * 0.68, ujung]
    if peran == "sirip":
        pangkal = di(0.55)
        atas = v[(np.abs(v[:, 2] - z(0.5)) < 0.12 * uk[2])]
        ujung = atas[np.argmax(atas[:, 1] * sisi)] if len(atas) else pangkal + [0, sisi * 0.3 * uk[1], 0]
        return [pangkal, ujung]
    return [di(0.5), di(0.6)]


def _bobot_padat(indeks, bobot, jumlah_bone):
    """Konversi skinning sparse top-4 ke matriks padat hanya untuk audit."""
    indeks = np.asarray(indeks, dtype=np.int64)
    bobot = np.asarray(bobot, dtype=np.float32)
    hasil = np.zeros((len(indeks), int(jumlah_bone)), dtype=np.float32)
    baris = np.repeat(np.arange(len(indeks)), indeks.shape[1])
    np.add.at(hasil, (baris, indeks.reshape(-1)), bobot.reshape(-1))
    return hasil


def _rangka(nama_templat, kel, v, daftar):
    """Sendi, bobot, dan klip gerakan. v dalam satuan akhir (meter)."""
    nama, induk, rantai = _susun(nama_templat)
    J = len(nama)
    pos = np.zeros((J, 3))
    ujung = np.zeros((J, 3))
    lo, hi = v.min(0), v.max(0)
    pos[0] = [np.median(v[:, 0]), lo[1] + 0.5 * (hi[1] - lo[1]), (lo[2] + hi[2]) / 2]
    ujung[0] = pos[0] + [0, 0.02 * (hi - lo).max(), 0]
    for r in rantai:
        n = len(r["sendi"])
        titik = _jalur(_posisi_rantai(nama_templat, r, v), n)
        for i, j in enumerate(r["sendi"]):
            pos[j], ujung[j] = titik[i], titik[i + 1]

    # bobot: jarak ke tulang; kaki dan sayap hanya boleh menarik sisinya sendiri
    S = float((hi - lo).max())
    cx = pos[0][0]
    jarak = np.full((len(v), J), 1e9, np.float32)
    for j in range(J):
        a, b = pos[j], ujung[j]
        d = b - a
        t = np.clip((v - a) @ d / max(float(d @ d), 1e-12), 0, 1)
        jarak[:, j] = np.linalg.norm(v - (a + t[:, None] * d), axis=1)
    jarak[:, 0] *= 1.6
    for r in rantai:
        if r["peran"] in ("kaki", "sayap", "sirip") and r["sisi"]:
            sumbu = 1 if r["peran"] == "sirip" else 0
            salah = (v[:, sumbu] - (cx if sumbu == 0 else pos[0][1])) * r["sisi"] < -0.01 * S
            for j in r["sendi"]:
                jarak[salah, j] += S
        if r["peran"] == "kaki" and nama_templat != "laba":
            tinggi = v[:, 1] > pos[r["sendi"][0], 1]
            for j in r["sendi"]:
                jarak[tinggi, j] += 0.3 * S
    urut = np.argsort(jarak, axis=1)[:, :4]
    d = np.take_along_axis(jarak, urut, 1) / S + 0.012
    w = d ** -5.0
    w /= w.sum(1, keepdims=True)
    w[w < 0.02] = 0
    w /= w.sum(1, keepdims=True)

    # Audit menerima matriks bobot padat [vertex, bone], sedangkan runtime
    # menyimpan skinning hemat memori sebagai empat indeks + empat bobot.
    # Ubah sementara ke representasi padat untuk validasi; runtime tetap sparse.
    bobot_padat = _bobot_padat(urut, w, J)
    audit_rig = templat.audit_hasil_penempatan_rangka(nama, induk, pos, ujung, bobot_padat, v)
    if audit_rig["status"] != "valid":
        raise ValueError("Hasil penempatan rangka tidak valid: " + ", ".join(audit_rig["issues"]))
    k = gerak.Kerangka(nama, induk, pos, ujung, rantai, v, urut, w, (0, 0, 1))
    klip = gerak.klip_hewan(k, kel, [g for g in daftar if g in gerak.G])
    return dict(nama=nama, induk=induk, pos=pos, idx=urut, bobot=w.astype(np.float32), klip=klip, properti={})


# ---------------------------------------------------------------- pipa utama
KELOMPOK = {"samping": ("kiri", "kanan"), "depan": ("depan", "belakang"), "atas": ("atas", "bawah")}


def pindai_pasangan(foto, samping, lebar, panjang):
    """Luas badan yang diperlihatkan tiap pasangan tampak, dalam satuan yang sama (tinggi hewan = 1)."""
    def isi(img):                                  # bagian kotak pembatas yang tertutup badan
        a = img[..., 3] > 127
        if not a.any():
            return 0.0
        y, x = np.flatnonzero(a.any(1)), np.flatnonzero(a.any(0))
        return float(a.sum()) / ((y[-1] - y[0] + 1) * (x[-1] - x[0] + 1))
    def rata(gambar, ukuran):
        nilai = [isi(g) for g in gambar if g is not None]
        return float(np.mean(nilai)) * ukuran if nilai else 0.0
    def dari_atas(img):                            # lebarnya menurut foto atas itu sendiri, panjangnya = badan
        a = img[..., 3] > 127
        y = np.flatnonzero(a.any(1))
        return float(a.sum()) / (y[-1] - y[0] + 1) ** 2 * panjang ** 2 if len(y) else 0.0
    atas_bawah = [dari_atas(foto[n]) for n in ("atas", "bawah") if foto.get(n) is not None]
    return {"depan": rata([foto.get("depan"), foto.get("belakang")], lebar),
            "samping": rata([samping, foto.get("kiri") if foto.get("kanan") is not None else None], panjang),
            "atas": float(np.mean(atas_bawah)) if atas_bawah else 0.0}


def nilai_diagnostik_pasangan(foto, luas):
    """Gabungkan dominansi geometris dan reliabilitas mask untuk tiap pasangan."""
    return reliabilitas.nilai_pasangan(foto, luas)


def kelompok_utama(D, luas, diagnostik=None):
    """Pilih pasangan dominan; override eksplisit tetap dihormati.

    Bila dua skor terkoreksi berdekatan (selisih <= 6%), hasil dinyatakan
    seimbang sehingga mesin tidak memaksakan satu pasangan secara berlebihan.
    """
    if D.get("dominan") in KELOMPOK:
        return D["dominan"]
    skor = (diagnostik or {}).get("pair_scores")
    data = {k: v.get("score", 0.0) for k, v in skor.items()} if skor else luas
    urut = sorted(data, key=data.get, reverse=True)
    if not urut or data[urut[0]] <= 0:
        return "seimbang"
    return urut[0] if data[urut[0]] >= 1.06 * data[urut[1]] else "seimbang"


def patok_garis_atas(F, tm, sm, tepi):
    """Acuan utama atas-bawah: garis luar model dari atas = garis luar foto atas. Tampak samping memberi
    tinggi (letak lantai), dan tebal bagian kecil (kaki, jari, ekor) mengikuti lebarnya.
    tm: (z, x); sm: (y, z) dengan baris 0 = bawah."""
    T = np.asarray(tm) > 0
    nz, nx = T.shape
    ny = sm.shape[0]
    kini = (F[tepi:-tepi, :, tepi:-tepi] > 0).any(1).T
    cocok = (kini & T).sum() / max((kini | T).sum(), 1)
    if cocok >= 0.79:                                   # sudah mengikuti: jangan dirusak
        return F
    d = max(5, int(0.22 * min(nx, nz))) | 1
    badan = cv2.morphologyEx(np.pad(T.astype(np.uint8), d), cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))[d:-d, d:-d] > 0
    tipis = T & ~badan
    jarak = cv2.distanceTransform(np.pad(T.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    # setengah tebal setempat = jarak terbesar di sekitarnya (pada bagian kecil = setengah lebarnya)
    tebal = cv2.dilate(jarak, np.ones((5, 5), np.uint8))
    s2 = (jarak - cv2.distanceTransform(np.pad((~T).astype(np.uint8), 1, constant_values=1),
                                        cv2.DIST_L2, 5)[1:-1, 1:-1])
    s2 = np.where(T, s2 - 0.5, s2 + 0.5).astype(np.float32)
    ada = sm.any(0)
    lantai = np.where(ada, sm.argmax(0), 0).astype(float)
    lantai = ndimage.gaussian_filter1d(np.where(ada, lantai, np.interp(np.arange(nz), np.flatnonzero(ada),
                                                                         lantai[ada])), 2.0)
    Y = (np.arange(ny + 2 * tepi, dtype=np.float32) - tepi)[None, :, None]           # (1, y, 1)
    pad2 = lambda a, isi: np.pad(a, tepi, constant_values=isi).T[:, None, :].astype(np.float32)   # (x, 1, z)
    garis = pad2(s2, -3.0)
    dasar = np.pad(lantai, tepi, mode="edge").astype(np.float32)[None, None, :]
    tinggi = pad2(np.maximum(2.0 * tebal, 3.0), 3.0)
    # 1) buang yang keluar dari garis luar; bagian kecil tidak boleh lebih tebal daripada lebarnya
    F = np.minimum(F, garis + 1.4)
    samping_ = np.abs(np.arange(nx) - (nx - 1) / 2) > 0.2 * nx          # hanya anggota di samping badan
    kecil = pad2((tipis & samping_[None, :]).astype(np.float32), 0.0)
    F = np.where(kecil > 0.5, np.minimum(F, dasar + 1.35 * tinggi - Y), F)
    # 2) tambahkan bagian yang tampak dari atas tetapi belum ada (jari, ujung kaki, ekor)
    isi_ = (F > 0).any(1)                                                             # (x, z)
    kurang = T & ~np.pad(isi_, 0)[tepi:-tepi, tepi:-tepi].T
    if kurang.any():
        daerah = (cv2.dilate(kurang.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & T
        # bagian tambahan menempel setinggi alas badan terdekat, tidak menggantung sebagai juntai
        alas = np.argmax(F > 0, axis=1).astype(np.float32) - tepi                       # (x, z)
        _, (ix, iz) = ndimage.distance_transform_edt(~isi_, return_indices=True)
        alas = alas[ix, iz][:, None, :]
        alas = np.where(alas - dasar <= 0.15 * ny, dasar, alas)        # dekat tanah: jari dan tapak menapak
        tambah = np.minimum(np.minimum(garis + 0.6, Y - alas + 0.6), alas + tinggi - Y)
        halus_ = ndimage.gaussian_filter(np.clip(np.maximum(F, tambah), -3, 3), 0.8)     # sambungan dilembutkan
        F = np.where(pad2(daerah.astype(np.float32), 0.0) > 0.5, np.maximum(F, halus_), F)
    return F.astype(np.float32)


def _skor_mata(img):
    """Kekuatan bercak mata (inti gelap, titik pantul) di ujung kiri dan kanan foto samping."""
    k = 400 / max(img.shape[:2])
    c = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    a = c[..., 3] > 127
    g = cv2.cvtColor(np.ascontiguousarray(c[..., :3]), cv2.COLOR_RGB2GRAY).astype(np.float32)
    dalam = cv2.erode(a.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    xs = np.flatnonzero(a.any(0))
    lebar = xs[-1] - xs[0]
    hasil = [0.0, 0.0]
    for r in (4, 6, 9):
        yy, xx = np.mgrid[-r * 2:r * 2 + 1, -r * 2:r * 2 + 1]
        rr = np.hypot(xx, yy)
        inti = (rr <= r * 0.8).astype(np.float32)
        cincin = ((rr > r * 1.1) & (rr <= r * 1.9)).astype(np.float32)
        mi = cv2.filter2D(g, -1, inti / inti.sum())
        mc = cv2.filter2D(g, -1, cincin / cincin.sum())
        maks = cv2.dilate(g, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        gelap = np.clip(mc - mi, 0, None)
        nilai = (gelap + 0.35 * np.clip(maks - mi - 40, 0, 120)) * (gelap > 12) * (mi < 110) * dalam
        for i, lo in enumerate((xs[0], xs[-1] - 0.33 * lebar)):
            sub = nilai[:int(0.85 * len(nilai)), int(lo):int(lo + 0.33 * lebar) + 1]
            if sub.size:
                hasil[i] = max(hasil[i], float(sub.max()))
    return hasil


def _warna_ujung(img, dari, sampai):
    a = img[:, int(dari * img.shape[1]):int(sampai * img.shape[1])]
    px = cv2.cvtColor(np.ascontiguousarray(a[..., :3]), cv2.COLOR_RGB2LAB)[a[..., 3] > 127]
    h = np.histogramdd(px.astype(float), bins=(8, 12, 12), range=((0, 256), (80, 180), (80, 190)))[0]
    return h / max(h.sum(), 1)


def skor_hadap(img, depan, belakang, cara="rangka"):
    """Positif bila kepala pada foto samping ada di kanan gambar.

    Ujung kepala warnanya lebih mirip foto depan daripada foto belakang, punya mata, dan biasanya lebih
    tinggi. Untuk hewan bersayap terbuka warnanya menyesatkan: dipakai mata di separuh bawah saja."""
    if cara == "terbang":
        bawah = img.copy()
        bawah[:len(img) // 2, :, 3] = 0
        kiri, kanan = _skor_mata(bawah)
        return float((kanan - kiri) / max(kanan + kiri, 1))
    a = img[..., 3] > 127
    h, w = a.shape
    atas = np.where(a.any(0), h - a.argmax(0), 0) / h
    n = max(1, int(0.3 * w))
    nilai = 0.3 * float(atas[-n:].max() - atas[:n].max())
    kiri, kanan = _skor_mata(img)
    nilai += 0.25 * (kanan - kiri) / max(kanan + kiri, 1)
    if belakang is not None:
        f, b = _warna_ujung(depan, 0, 1), _warna_ujung(belakang, 0, 1)
        u, p = _warna_ujung(img, 0.7, 1), _warna_ujung(img, 0, 0.3)
        sama = lambda x, y: float(np.minimum(x, y).sum())
        nilai += (sama(u, f) - sama(u, b)) - (sama(p, f) - sama(p, b))
    return float(nilai)


def arahkan_samping(foto, cara="rangka"):
    """Susun foto samping menurut arah kepala yang terbaca dari gambarnya (bukan dari nama kotaknya):
    "kanan" = kepala di kanan gambar, "kiri" = kepala di kiri gambar.

    Mengembalikan (foto baru, foto "kiri" asal ternyata berkepala di kanan)."""
    nama = [n for n in ("kiri", "kanan") if n in foto]
    if not nama:
        return foto, False
    satu = foto[nama[0]]
    sama = [satu]
    if len(nama) == 2:                                   # samakan arah kedua foto
        lain = foto[nama[1]]
        kecil = lambda v: cv2.resize(v, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
        acuan = kecil(satu)
        sama.append(min((lain, lain[:, ::-1]), key=lambda v: np.abs(kecil(v) - acuan).mean()))
    skor = sum(skor_hadap(np.ascontiguousarray(c), foto["depan"], foto.get("belakang"), cara) for c in sama)
    ke_kanan = [np.ascontiguousarray(c if skor >= 0 else c[:, ::-1]) for c in sama]
    hasil = dict(foto)
    hasil["kanan"] = ke_kanan[0]
    if len(nama) == 2:
        hasil["kiri"] = np.ascontiguousarray(ke_kanan[1][:, ::-1])
    else:
        hasil.pop("kiri", None)
    return hasil, skor >= 0


def _siapkan(tampilan, D):
    """Ukuran kisi (perbandingan) dan foto-foto yang sudah diarahkan."""
    foto = {n: _rapat(tampilan[n]) for n in SISI_FOTO if n in tampilan}
    cara = D.get("cara", "rangka")
    if cara != "rangka":                                       # ular melingkar tidak punya sumbu simetri
        for n, batas in (("depan", 0.75), ("belakang", 0.75)):
            if n in foto:
                foto[n] = _tengahkan(foto[n], batas)
    depan = foto["depan"]
    foto, _ = arahkan_samping(foto, "terbang" if cara == "terbang" else "rangka")
    samping = foto["kanan"]                              # selalu berkepala di kanan gambar
    lebar = depan.shape[1] / depan.shape[0]
    panjang = samping.shape[1] / samping.shape[0]
    atas, bawah = foto.get("atas"), foto.get("bawah")
    if atas is not None:
        rasio = lebar / panjang
        if cara in ("terbang", "laba") or D.get("atas_tegak"):
            # sayap/kaki melebar: tampak atas sudah berkepala di atas pada lembar acuan
            atas = np.ascontiguousarray(np.rot90(atas, 2))
        else:
            atas = _arahkan(atas, rasio, samping, True)
        if cara != "rangka":
            atas = _tengahkan(atas)
        if cara in ("terbang", "laba"):
            panjang = lebar * atas.shape[0] / atas.shape[1]
        foto["atas"] = atas
    elif cara in ("renang", "terbang", "laba"):
        raise ValueError("Hewan jenis ini memerlukan foto tampak atas.")
    if bawah is not None:
        if cara in ("terbang", "laba") or D.get("atas_tegak"):
            foto["bawah"] = bawah
        else:
            foto["bawah"] = _arahkan(bawah, lebar / panjang if cara != "laba" else 1.0, samping, False)
        if cara != "rangka":
            foto["bawah"] = _tengahkan(foto["bawah"])
    if cara == "renang":
        lebar = panjang * atas.shape[1] / atas.shape[0]
    return foto, samping, lebar, panjang


def konfigurasi(jenis_id, keluarga):
    """Cara membentuk untuk suatu klasifikasi (data/satwa.json); None bila bukan hewan."""
    di_sini = os.path.dirname(os.path.abspath(__file__))
    for jalur in ("satwa.json", os.path.join(di_sini, "..", "data", "satwa.json")):
        if os.path.exists(jalur):
            with open(jalur, encoding="utf-8") as f:
                data = json.load(f)
            dasar = data["keluarga"].get(keluarga)
            return None if dasar is None else dict(dasar, **data.get("jenis", {}).get(jenis_id, {}))
    return None


def bangun(tampilan, p, lapor=lambda teks, persen: None):
    D = dict(p.get("satwa") or {})
    if D.get("cara") == "terbang":
        d = _rapat(tampilan["depan"])
        if d.shape[1] < 1.6 * d.shape[0]:           # sayap terlipat: burung yang sedang berdiri
            D.update(cara="rangka", rangka="burung_darat")
    cara = D.get("cara", "rangka")
    lapor("Membaca bentuk dari semua tampak...", 8)
    foto, samping, lebar, panjang = _siapkan(tampilan, D)
    luas_pasangan = pindai_pasangan(foto, samping, lebar, panjang)
    diagnostik_pasangan = nilai_diagnostik_pasangan(foto, luas_pasangan)
    dominan = kelompok_utama(D, luas_pasangan, diagnostik_pasangan)
    dipilih = set(p.get("acuan_utama") or ())
    if dipilih:                        # pasangan dengan pilihan terbanyak; seri: ikut pilihan otomatis
        jumlah = {k: len(dipilih & set(v)) for k, v in KELOMPOK.items()}
        terbanyak = [k for k in jumlah if jumlah[k] == max(jumlah.values()) and jumlah[k]]
        if terbanyak:
            dominan = dominan if dominan in terbanyak else terbanyak[0]
    kiri = foto.get("kiri")
    fm0 = _gabung(foto["depan"], None if foto.get("belakang") is None else foto["belakang"][:, ::-1], 0.72)
    bawah_ = int(0.6 * len(fm0))                    # sela antarkaki: hanya menurut foto depan
    fm0[bawah_:] = foto["depan"][bawah_:, :, 3] > 127
    fm0 = _tanpa_lantai(fm0)
    lain = kiri[:, ::-1] if (kiri is not None and foto.get("kanan") is not None) else None
    sm0 = _tanpa_lantai(_gabung(samping, lain, 0.78))
    tm0 = None if foto.get("atas") is None else foto["atas"][..., 3] > 127
    garis_atas = dominan == "atas" and tm0 is not None and cara not in ("terbang", "laba", "rangka")
    if garis_atas:                                  # foto atas menentukan lebar; depan melengkapi
        if foto.get("bawah") is not None:
            tm0 = _gabung(foto["atas"], foto["bawah"][::-1], 0.8)
        lebar = panjang * tm0.shape[1] / tm0.shape[0]

    wajah = None
    if cara in ("kaki4", "sayap_tegak") and kiri is not None:
        titik_wajah = p.get("titik_wajah")
        if titik_wajah and titik_wajah.get("mata_samping") and "kiri" in tampilan:
            # titik diklik pada foto "kiri" asal; bila foto itu berkepala di kanan, cerminkan
            asal = {n: _rapat(tampilan[n]) for n in ("depan", "belakang", "kiri", "kanan") if n in tampilan}
            if arahkan_samping(asal, "terbang" if cara == "terbang" else "rangka")[1]:
                x, y = titik_wajah["mata_samping"]
                titik_wajah = dict(titik_wajah, mata_samping=(1 - x, y))
        wajah = kepala_mata.cari_wajah(foto["depan"], p.get("wajah_dekat"), titik_wajah)
    tri_mode = p["topologi"] == "tri"
    target = int(np.clip(p["poligon"], 2000, 50000)) // (2 if tri_mode else 1)
    # Bentuk selalu dihitung pada resolusi tinggi (bagian tipis seperti kaki tidak hilang);
    # jumlah poligon diatur belakangan dengan mencuplik ulang volumenya.
    terbesar = 140.0
    lapor("Membentuk volume 3D...", 22)
    skala = terbesar / max(lebar, 1.0, panjang)
    nx, ny, nz = (max(14, int(round(a * skala))) for a in (lebar, 1.0, panjang))
    fm = _ukur(fm0, nx, ny)[::1]
    sm = _ukur(sm0, nz, ny)
    tm = None if tm0 is None else _ukur(tm0, nx, nz)
    bentuk = (nx + 2 * TEPI, ny + 2 * TEPI, nz + 2 * TEPI)
    # siluet depan/samping dibalik tegak supaya baris 0 = bawah (y = 0)
    muka = bagian_tubuh = None
    if wajah is not None and D.get("anatomi", True) and cara == "kaki4" and p.get("keluarga") != "primata" \
            and not D.get("telinga_lebar"):
        bagian_tubuh = anatomi.bentuk_hewan(sm[::-1], foto, wajah, bentuk, TEPI, D)
    if bagian_tubuh is not None:                       # berdiri: badan, kepala, kaki, ekor dibuat sendiri
        F, info = bagian_tubuh
        muka = info
    else:
        F = CARA[cara](fm[::-1], sm[::-1], tm, D, bentuk).astype(np.float32)
        if garis_atas:
            F = patok_garis_atas(F, tm, sm[::-1], TEPI)
        if wajah is not None:
            F, muka = kepala_mata.bentuk_kepala(F, sm[::-1], wajah, foto["depan"], bentuk, TEPI, D,
                                               p.get("wajah_dekat"))
    if cara in ("renang", "laba"):                  # gerigi antar-irisan dan ruas kaki yang patah
        F = ndimage.gaussian_filter(np.clip(F, -3, 3), 1.1 if cara == "renang" else 0.6)
    if cara in ("berkaki", "rangka", "sayap_tegak", "kaki4"):
        F = ndimage.gaussian_filter(np.clip(F, -3, 3), 0.65 if bagian_tubuh is not None else
                                    float(D.get("perata", 0.8 if cara == "kaki4" else 1.0)))
    for t in (0, -1):
        F[t, :, :] = F[:, t, :] = F[:, :, t] = -1
    F = _buang_serpih(F)
    skala_jaring = float(np.sqrt(target / 17000.0))
    hasil = None
    for putaran in range(4):
        lapor(f"Menyusun jaring poligon (putaran {putaran + 1})...", 36 + putaran * 7)
        s_ = float(np.clip(skala_jaring, 0.3, 1.9))
        halus_ = ndimage.gaussian_filter(F, 0.45 / s_) if s_ < 0.8 else F
        titik = np.meshgrid(*(np.arange(int((m - 1) * s_) + 1, dtype=np.float32) / s_ for m in F.shape),
                            indexing="ij")
        G = ndimage.map_coordinates(halus_, titik, order=1, mode="constant", cval=-1).astype(np.float32)
        for t in (0, -1):
            G[t, :, :] = G[:, t, :] = G[:, :, t] = -1
        v, q = mesher.surface_nets(G)
        if not len(q):
            raise ValueError("Bentuk hewan tidak terbaca dari foto.")
        hasil = (F, v / s_, q, (nx, ny, nz))
        if abs(len(q) - target) / target < 0.12 or s_ != skala_jaring:
            break
        skala_jaring = s_ * float(np.sqrt(target / len(q)))
    F, v, q, (nx, ny, nz) = hasil
    v = mesher.haluskan(v, q, int(p["halus"]) + 2)

    lapor("Melukis warna dari semua foto...", 66)
    tri = mesher.segitigakan(v, q)
    nv = mesher.normal_verteks(v, tri)
    batas = (np.array([TEPI - 0.5] * 3, np.float32),
             np.array([TEPI + nx - 0.5, TEPI + ny - 0.5, TEPI + nz - 0.5], np.float32))
    pakai = dict(foto)
    if muka is not None and not D.get("telinga_lebar"):      # belalai pada foto depan tetap dipakai
        pakai["depan"] = kepala_mata.tanpa_wajah(foto["depan"], wajah)
    if cara in ("terbang", "laba"):
        pakai.pop("kiri", None)                 # pose sayap/kaki di foto samping berbeda
        pakai.pop("kanan", None)
    kepala_dipatok = muka is not None
    utama = None if muka is not None or "_kepala" not in D else (D["_kepala"][0] + 0.06, D["_kepala"][1])
    atlas, normal, uv = _panggang(v, q, nv, F > 0, pakai, batas, p.get("petak_bahan"), p, utama,
                                None if muka is None else (muka, wajah, p.get("wajah_dekat"), foto), dominan=dominan)

    kemiripan = None
    if p.get("cocokkan", True):                  # potret enam sisi, bandingkan dengan acuan, perbaiki berulang
        lapor("Mencocokkan model dengan gambar acuan...", 70)
        v, atlas, kemiripan = cocokkan.berulang(
            v, q, atlas, foto, F.shape, dominan, None if muka is None else muka,
            [n for n in pakai], lapor=lapor, pilihan=p)
        tri = mesher.segitigakan(v, q)
        nv = mesher.normal_verteks(v, tri)

    # satuan akhir: meter, alas di y = 0
    lo, hi = v.min(0), v.max(0)
    ukuran = hi - lo
    acuan = ukuran[1] if ukuran[1] > 0.5 * ukuran.max() else ukuran.max()
    pusat = (lo + hi) / 2
    pusat[1] = lo[1]
    v = (v - pusat) * (float(p["tinggi_cm"]) / 100 / acuan)

    rig = None
    if p.get("gerak", True) and D.get("rangka"):
        lapor("Memasang rangka dan gerakan...", 80)
        # hanya gerakan yang dikenal mesin; berayun (Swing) primata diwakili menggantung (Hang)
        daftar = [{"Swing": "Hang"}.get(n, n) for n in (p.get("gerakan") if p.get("gerakan") is not None
                                                        else D.get("gerakan") or ["Idle"])]
        rig = _rangka(D["rangka"], p.get("keluarga", "kaki4"), v, [n for n in dict.fromkeys(daftar) if n in gerak.G])

    if tri_mode:
        induk = np.repeat(np.arange(len(q)), 2)
        muka = mesher.segitigakan(v, q)
        cocok = q[induk][:, None, :] == muka[:, :, None]
        uv_muka = uv[induk[:, None], cocok.argmax(axis=2)]
    else:
        muka, uv_muka = q, uv
    sisi_tepi = np.sort(np.stack([muka, np.roll(muka, -1, axis=1)], -1).reshape(-1, 2), axis=1)
    tepi, jumlah = np.unique(sisi_tepi, axis=0, return_counts=True)
    audit_mesh = audit_geometri.audit_mesh(
        v, muka, jumlah, [s for s in mesher.SISI if s in foto]
    )
    return dict(
        v=v, muka=muka, uv=uv_muka, sisi=np.zeros(len(muka), int), normal=nv, atlas=atlas,
        peta_normal=normal, tepi=tepi, param=p, rig=rig, tanpa_mip=True,
        statistik=dict(
            polygon=len(muka), jenis="triangle" if tri_mode else "quad",
            verteks=len(v), segitiga_glb=len(muka) if tri_mode else 2 * len(muka),
            tertutup_rapat=bool((jumlah == 2).all()),
            ukuran_cm=[round(float(a) * 100, 1) for a in np.ptp(v, axis=0)],
            tampilan=[s for s in mesher.SISI if s in foto],
            bagian=1, tulang=0 if rig is None else len(rig["nama"]),
            gerakan=0 if rig is None else len(rig["klip"]) - 1,
            siluet=None, miring=[], kepala_mata=kepala_dipatok, kemiripan=kemiripan, acuan=dominan,
            pindaian={k: int(round(100 * n / max(max(luas_pasangan.values()), 1e-6))) for k, n in luas_pasangan.items()},
            kualitas_tampilan=diagnostik_pasangan["view_quality"],
            skor_pasangan=diagnostik_pasangan["pair_scores"],
            keyakinan_acuan=diagnostik_pasangan["confidence"],
            sumber_acuan="manual" if dipilih or D.get("dominan") in KELOMPOK else "otomatis",
            status_referensi=("perlu_review" if diagnostik_pasangan["pair_scores"].get(
                dominan, {}).get("quality", 0.0) < 0.60 else "memadai"),
            audit_geometri=audit_mesh,
            evaluasi_enam_tampilan=(
                (kemiripan.get("evaluasi_enam_tampilan") or {
                    "status": "belum_tersedia", "jumlah_dinilai": 0,
                    "jumlah_diharapkan": 6, "cakupan_persen": 0.0,
                    "lengkap": False, "semua_lolos_target": False,
                    "tampilan_belum_dinilai": ["depan", "belakang", "kiri", "kanan", "atas", "bawah"],
                    "catatan": "Laporan evaluasi tidak tersedia pada jalur pencocokan ini."
                }) if kemiripan is not None else {
                    "status": "tidak_dijalankan", "jumlah_dinilai": 0,
                    "jumlah_diharapkan": 6, "cakupan_persen": 0.0,
                    "lengkap": False, "semua_lolos_target": False,
                    "tampilan_belum_dinilai": ["depan", "belakang", "kiri", "kanan", "atas", "bawah"],
                    "catatan": "Pencocokan dimatikan; skor enam tampilan tidak dihitung."
                })))
