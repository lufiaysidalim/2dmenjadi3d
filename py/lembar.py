"""Lembar acuan 12 kotak (4 kolom x 3 baris): kenali dan potong tiap kotak tanpa label judulnya."""

import cv2
import numpy as np

import wajah
from scipy import ndimage

ISI = ["depan", "belakang", "atas", "kiri", "kanan", "bawah", "wajah_depan", "wajah_kiri",
       "kulit", "bahan", "pose_kiri", "pose_kanan"]


def _bawah_judul(abu):
    """Baris terbawah tulisan judul di bagian atas kotak; None bila tidak ada tulisan."""
    h, w = abu.shape
    atas = abu[:int(0.24 * h)]
    # huruf = goresan gelap tipis di atas dasar yang terang
    dasar = cv2.morphologyEx(atas, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    gores = ((dasar.astype(int) - atas > 70) & (dasar > 150)).astype(np.uint8)
    n, _, s, _ = cv2.connectedComponentsWithStats(gores)
    huruf = [(s[i, 1], s[i, 1] + s[i, 3]) for i in range(1, n)
             if 0.012 * h <= s[i, 3] <= 0.045 * h and s[i, 2] <= 0.09 * w]
    if not huruf:
        return None
    # tulisan selalu berderet: minimal 6 huruf yang kakinya sejajar
    kaki = np.array([b for _, b in huruf])
    baris = [b for b in kaki if (np.abs(kaki - b) <= 3).sum() >= 6]
    return int(max(baris)) if baris else None


def _rapikan(rgb, x0, y0, x1, y1):
    """Geser tepi ke dalam sampai tidak lagi memotong bingkai atau pinggiran putih lembar."""
    w, h = x1 - x0, y1 - y0

    def rata(garis):
        med = np.median(garis, axis=0)
        return med, (np.abs(garis - med).max(1) > 14).mean() < 0.06

    def geser(ambil, batas):
        for k in range(batas):
            med, polos = rata(ambil(k))
            dalam, _ = rata(ambil(k + 9))
            if polos and np.abs(med - dalam).max() < 7:
                return k
        return 0

    a = rgb[y0:y1, x0:x1].astype(np.int16)
    kiri = geser(lambda k: a[int(0.2 * h):int(0.8 * h), k], int(0.1 * w))
    kanan = geser(lambda k: a[int(0.2 * h):int(0.8 * h), w - 1 - k], int(0.1 * w))
    atas = geser(lambda k: a[k, int(0.1 * w):int(0.9 * w)], int(0.08 * h))
    bawah = geser(lambda k: a[h - 1 - k, int(0.1 * w):int(0.9 * w)], int(0.1 * h))
    return x0 + kiri, y0 + atas, x1 - kanan, y1 - bawah


def kotak(rgba, paksa=False):
    """Daftar 12 kotak (x, y, w, h) sesuai urutan ISI, atau None bila gambar bukan lembar 12 kotak.

    paksa: pengguna menyatakan ini lembar 12 kotak, walau judul kotaknya tidak terbaca."""
    H, W = rgba.shape[:2]
    if not paksa and (not 1.2 <= W / H <= 1.45 or W < 800):
        return None
    rgb = rgba[..., :3]
    abu = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    cw, ch = W / 4, H / 3
    judul = []
    for j in range(3):
        for i in range(4):
            x0, y0 = int(i * cw), int(j * ch)
            judul.append(_bawah_judul(abu[y0:int(y0 + ch), x0:int(x0 + cw)]))
    ada = [b for b in judul if b is not None]
    if len(ada) < 10 and not paksa:
        return None
    umum = int(np.median(ada)) if ada else int(0.11 * ch)
    hasil = []
    for n, b in enumerate(judul):
        i, j = n % 4, n // 4
        bawah_judul = umum if b is None or abs(b - umum) > 0.05 * ch else b
        x0, x1 = int(i * cw + 0.035 * cw), int((i + 1) * cw - 0.035 * cw)
        y0, y1 = int(j * ch + bawah_judul + 0.03 * ch), int((j + 1) * ch - 0.025 * ch)
        x0, y0, x1, y1 = _rapikan(rgb, x0, y0, x1, y1)
        hasil.append((x0, y0, x1 - x0, y1 - y0))
    return hasil


def _warna_latar(rgb, latar):
    """Tebakan warna latar di setiap piksel: gradasi studio dicocokkan sebagai bidang lengkung."""
    h, w = latar.shape
    y, x = np.nonzero(latar)
    if len(x) < 200:
        return None
    y, x = y[::7], x[::7]

    def basis(x, y):
        u, v = x.astype(np.float32) / w, y.astype(np.float32) / h
        return np.stack([np.ones_like(u), u, v, u * u, v * v, u * v, v ** 3, u * u * v, v ** 4], -1)

    A, V = basis(x, y), rgb[y, x].astype(np.float32)
    bobot = np.ones((len(x), 1), np.float32)
    for _ in range(5):                                  # bayangan dan garis tidak ikut menentukan
        k = np.linalg.lstsq(A * bobot, V * bobot, rcond=None)[0]
        bobot = 1 / np.maximum(1, np.abs(A @ k - V).max(1, keepdims=True) / 4)
    yy, xx = np.mgrid[0:h, 0:w]
    return (basis(xx, yy) @ k).astype(np.float32)


def _bersihkan(rgb, obj, latar, asli, kisi):
    """Buang sisa latar yang terjepit (ketiak, ekor, kaki), pinggiran putih, garis bingkai, bayangan."""
    pred = _warna_latar(rgb, latar & ~cv2.dilate(obj.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool))
    if pred is None:
        return obj
    h, w = obj.shape
    abu = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    warni = rgb.max(2).astype(np.int16) - rgb.min(2)
    beda = np.abs(cv2.GaussianBlur(rgb, (3, 3), 0) - pred).max(2)
    gx = cv2.Sobel(abu.astype(np.float32), cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(abu.astype(np.float32), cv2.CV_32F, 0, 1)
    ramai = cv2.blur(cv2.magnitude(gx, gy), (3, 3))

    ys, xs = np.nonzero(obj)
    y0, tinggi = ys.min(), ys.max() - ys.min() + 1
    cx = np.median(xs[ys < y0 + 0.2 * tinggi])
    tengah = (np.abs(np.arange(w)[None, :] - cx) < 0.085 * tinggi) \
        & (np.arange(h)[:, None] < y0 + 0.6 * tinggi)           # perut / dada putih dibiarkan

    # sisa garis kisi yang melintas di celah lengan atau kaki
    a_abu = cv2.cvtColor(asli, cv2.COLOR_RGB2GRAY)
    jalur = cv2.dilate(kisi, np.ones((5, 5), np.uint8)) > 0
    mendatar = (kisi > 0).mean(1) > 0.25                  # hanya garis mendatar yang menyekat celah
    dekat_garis = cv2.dilate(mendatar.astype(np.uint8)[:, None], np.ones((41, 1), np.uint8))[:, 0] > 0
    garis = obj & jalur & ~tengah & (a_abu > pred.mean(2) - 34) & (asli.max(2).astype(np.int16) - asli.min(2) < 18)
    # hanya yang tersambung ke latar di luar: belang atau bulu putih di dalam objek tidak dilubangi
    _, label = cv2.connectedComponents(garis.astype(np.uint8))
    luar = cv2.dilate((~obj).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    obj = obj & ~(np.isin(label, np.unique(label[luar & garis])) & garis)

    # 1. kantong latar di dalam objek
    calon = obj & ~tengah & (beda < 11) & (warni < 20) & (ramai < 34)
    calon = cv2.morphologyEx(calon.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, label, st, _ = cv2.connectedComponentsWithStats(calon, connectivity=4)
    # latar asli itu licin; bulu atau belang putih berserat, jadi tiap kantong diperiksa utuh
    buang = []
    for j in 1 + np.flatnonzero(st[1:, cv2.CC_STAT_AREA] >= max(12, 0.00012 * h * w)):
        x0, y1_, lb, tg = st[j, :4]
        isi = label[y1_:y1_ + tg, x0:x0 + lb] == j
        r = np.median(ramai[y1_:y1_ + tg, x0:x0 + lb][isi])
        d = np.median(beda[y1_:y1_ + tg, x0:x0 + lb][isi])
        if (r < 14.5 and d < 9) or (r < 17 and d < 4.5):
            buang.append(j)
    obj = obj & ~np.isin(label, buang)

    # celah kecil di sela jari dan ibu jari: persis warna latar dan dikelilingi kulit / warna lain
    kolom_x, baris_y = np.arange(w)[None, :], np.arange(h)[:, None]
    sela = obj & (np.abs(asli - pred).max(2) < 18) & (asli.max(2).astype(np.int16) - asli.min(2) < 22) \
        & (np.abs(kolom_x - cx) > 0.11 * tinggi) & (baris_y > y0 + 0.3 * tinggi)
    n, label, st, _ = cv2.connectedComponentsWithStats(sela.astype(np.uint8))
    berwarna = asli.max(2).astype(np.int16) - asli.min(2)
    for j in 1 + np.flatnonzero((st[1:, cv2.CC_STAT_AREA] >= 4) & (st[1:, cv2.CC_STAT_AREA] < 0.0012 * h * w)):
        x_, y_, lb, tg = st[j, :4]
        daerah = np.s_[max(y_ - 2, 0):y_ + tg + 2, max(x_ - 2, 0):x_ + lb + 2]
        ini = (label[daerah] == j).astype(np.uint8)
        cincin = (cv2.dilate(ini, np.ones((5, 5), np.uint8)) > ini) & obj[daerah]
        if cincin.sum() > 4 and np.median(berwarna[daerah][cincin]) > 30:
            obj[daerah] &= ini == 0

    # 2. kikis pinggiran yang masih sewarna latar; di dekat lantai juga bayangan pucat
    bawah = np.arange(h)[:, None] > y0 + 0.86 * tinggi
    pucat = (beda < 24) & (warni < 24)
    bayang = bawah & (warni < 18) & (abu > np.maximum(pred.mean(2) - 40, 135)) & (ramai < 30)
    silang = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    # celah yang menyempit (puncak ketiak) dikikis terus selama warnanya persis latar
    persis = (np.abs(rgb - pred).max(2) < 26) & (warni < 18) & ~tengah & dekat_garis[:, None]
    baris = np.arange(h)[:, None]
    baji = (np.abs(asli - pred).max(2) < 14) & (warni < 18) & (np.abs(np.arange(w)[None, :] - cx) < 0.035 * tinggi) \
        & (baris > y0 + 0.45 * tinggi) & (baris < y0 + 0.68 * tinggi)
    for i in range(24):
        tepi = obj & cv2.dilate((~obj).astype(np.uint8), silang).astype(bool)
        lepas = tepi & (baji | (persis if i < 20 else False) | (bayang if i < 14 else False)
                        | (pucat if i < 5 else False))
        if not lepas.any():
            break
        obj = obj & ~lepas

    # bayangan lantai di sela kedua kaki
    sela_kaki = obj & (baris > y0 + 0.88 * tinggi) & (np.abs(np.arange(w)[None, :] - cx) < 0.06 * tinggi) \
        & (warni < 24) & (abu > max(pred.mean() - 75, 120)) & (ramai < 45)
    _, label = cv2.connectedComponents(sela_kaki.astype(np.uint8))
    luar = cv2.dilate((~obj).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    obj = obj & ~(np.isin(label, np.unique(label[luar & sela_kaki])) & sela_kaki)

    # serpihan pucat yang terkurung di dekat garis mendatar (puncak ketiak, ujung garis)
    serpih = obj & ~tengah & dekat_garis[:, None] & (np.abs(asli - pred).max(2) < 30) & (warni < 18)
    n, label, st, _ = cv2.connectedComponentsWithStats(serpih.astype(np.uint8))
    obj = obj & ~np.isin(label, 1 + np.flatnonzero(st[1:, cv2.CC_STAT_AREA] < 0.0012 * h * w))

    # kilatan penajaman di celah sempit: lebih terang daripada latar, kecil, dan dekat tepi
    terang = obj & ~tengah & dekat_garis[:, None] & (a_abu >= pred.mean(2) - 4) & (asli.max(2).astype(np.int16) - asli.min(2) < 45)
    n, label, st, _ = cv2.connectedComponentsWithStats(terang.astype(np.uint8))
    dekat_luar = cv2.dilate((~obj).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    kecil = np.flatnonzero(st[:, cv2.CC_STAT_AREA] < 0.0012 * h * w)
    kena = np.intersect1d(np.unique(label[terang & dekat_luar]), kecil)
    kena = kena[kena > 0]
    obj = obj & ~(cv2.dilate(np.isin(label, kena).astype(np.uint8), silang) > 0)

    # pendar terang hasil penajaman di sekeliling siluet: seterang latar atau lebih, padahal
    # tepat di sebelah dalamnya jauh lebih gelap (benda putih polos tidak terkena)
    latar_abu = pred.mean(2)
    gelap_dekat = cv2.erode(a_abu, np.ones((9, 9), np.uint8))
    pendar = (a_abu >= latar_abu - 9) & (gelap_dekat < latar_abu - 30)
    for _ in range(4):
        lepas = obj & pendar & cv2.dilate((~obj).astype(np.uint8), silang).astype(bool)
        if not lepas.any():
            break
        obj = obj & ~lepas

    # 3. garis tipis pucat (bingkai panel, tali bayangan)
    tipis = obj & ~cv2.morphologyEx(obj.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)).astype(bool)
    obj = obj & ~(tipis & (warni < 24) & (abu > 150))
    # potongan garis kisi yang menempel di siluet (di depan hidung, di ubun-ubun, di tengkuk):
    # tipis, pucat seperti latar, dan berada di jalur garis
    jalur = np.zeros_like(obj)
    jalur[(kisi > 0).mean(1) > 0.25, :] = True
    jalur[:, (kisi > 0).mean(0) > 0.25] = True
    jalur = cv2.dilate(jalur.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    pangkal = cv2.morphologyEx(obj.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)) > 0
    mirip = (np.abs(asli - pred).max(2) < 42) & (asli.max(2).astype(np.int16) - asli.min(2) < 22)
    obj = obj & ~(jalur & ~pangkal & mirip)

    n, label, st, _ = cv2.connectedComponentsWithStats(obj.astype(np.uint8))
    if n < 2:
        return obj
    luas = st[1:, cv2.CC_STAT_AREA]
    return np.isin(label, 1 + np.flatnonzero(luas >= 0.01 * luas.max()))


def _rapikan_tepi(c):
    """Warna 2 piksel terluar diganti warna bagian dalam, supaya tidak ada lis putih di model."""
    a = c[..., 3] > 127
    dalam = cv2.erode(a.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if dalam.sum() < 50:
        return c
    _, (iy, ix) = ndimage.distance_transform_edt(~dalam, return_indices=True)
    pinggir = a & ~dalam
    dekat = np.hypot(iy - np.arange(c.shape[0])[:, None], ix - np.arange(c.shape[1])[None, :]) <= 4
    ganti = pinggir & dekat                              # bagian yang sangat tipis (antena) dibiarkan
    c[..., :3][ganti] = c[..., :3][iy[ganti], ix[ganti]]
    return c


def _isi_foto(rgb):
    """Bagian dalam kotak setelah bingkai putih / garis tepi dibuang: (x0, y0, x1, y1)."""
    abu = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = abu.shape

    def potong(profil, batas):
        # loncatan warna tajam di dekat pinggir = batas bingkai
        beda = np.abs(profil[3:batas + 3] - profil[:batas])
        k = np.flatnonzero(beda > 9)
        return int(k[-1]) + 4 if len(k) else 0

    kolom = np.median(abu[int(0.15 * h):int(0.7 * h)], axis=0)
    baris = np.median(abu[:, int(0.05 * w):int(0.95 * w)], axis=1)
    x0, x1 = potong(kolom, w // 8), w - potong(kolom[::-1], w // 8)
    y0, y1 = potong(baris, h // 12), h - potong(baris[::-1], h // 14)
    return x0, y0, x1, y1


def _garis_kisi(abu, warni):
    """Garis pemisah kotak yang menyeberangi latar (dan terpotong-potong oleh badan).

    Dikenali dari pinggir kotak, tempat hanya ada latar, lalu dihapus sepanjang jalurnya."""
    mask = np.zeros(abu.shape, np.uint8)
    for putar in (False, True):                          # garis mendatar, lalu tegak
        g = abu.T if putar else abu
        wn = warni.T if putar else warni
        h, w = g.shape
        tepi = max(4, w // 14)
        nilai = [np.median(g[:, :tepi].astype(np.float32), axis=1),
                 np.median(g[:, -tepi:].astype(np.float32), axis=1)]
        baris = np.zeros(h, bool)
        acuan = np.zeros(h, np.float32)
        for profil in nilai:
            sekitar = ndimage.median_filter(profil, size=15, mode="nearest")
            beda = (np.abs(profil - sekitar) > 6) & (profil > 110)
            acuan[beda & ~baris] = profil[beda & ~baris]
            baris |= beda
        baris[:3] = baris[-3:] = False
        # hanya piksel yang memang berupa garis tipis; bulu pucat yang dilewatinya tidak ikut
        tipis = np.abs(g.astype(np.int16) - ndimage.median_filter(g, size=(9, 1)).astype(np.int16)) > 5
        jalur = np.zeros((h, w), bool)
        for y in np.flatnonzero(baris):
            jalur[y] = (np.abs(g[y].astype(np.float32) - acuan[y]) < 22) & (wn[y] < 16) & tipis[y]
        jalur = cv2.dilate(jalur.astype(np.uint8), np.ones((3, 1), np.uint8))
        mask |= (jalur.T if putar else jalur) * 255
    return mask


def alpha(rgba):
    """Pisahkan objek pada kotak lembar: latar studio bergradasi halus, kadang ada garis kisi.

    Latar "dibanjiri" dari tepi kotak selama warnanya berubah sedikit demi sedikit; pinggiran objek
    yang tajam menghentikannya. Jadi bagian kostum yang putih (perut, belang) tidak ikut terbuang."""
    penuh = np.zeros(rgba.shape[:2], np.uint8)
    rgb = cv2.cvtColor(rgba, cv2.COLOR_RGBA2RGB)
    kiri, atas, kanan, bawah = _isi_foto(rgb)
    rgb = np.ascontiguousarray(rgb[atas:bawah, kiri:kanan])
    h, w = rgb.shape[:2]
    abu = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    warni = rgb.max(2).astype(np.int16) - rgb.min(2)

    # hapus garis kisi (lurus, panjang) supaya tidak membendung banjir
    garis = np.zeros((h, w), np.uint8)
    lurus = cv2.HoughLinesP(cv2.Canny(abu, 5, 15), 1, np.pi / 360, 60, minLineLength=w // 6, maxLineGap=6)
    for x1, y1, x2, y2 in ([] if lurus is None else lurus.reshape(-1, 4).tolist()):
        if min(abs(x2 - x1), abs(y2 - y1)) <= 0.02 * max(abs(x2 - x1), abs(y2 - y1)):
            cv2.line(garis, (x1, y1), (x2, y2), 255, 5)
    garis[warni >= 16] = 0                               # garis kisi abu-abu; bulu dan kain tidak
    kisi = _garis_kisi(abu, warni)
    garis |= kisi
    rata = cv2.inpaint(rgb, garis, 4, cv2.INPAINT_TELEA)
    halus = cv2.GaussianBlur(rata, (3, 3), 0)

    banjir = np.zeros((h + 2, w + 2), np.uint8)
    bibit = [(x, y) for x in range(2, w - 2, 12) for y in (2, h - 3)] + \
        [(x, y) for y in range(2, h - 2, 12) for x in (2, w - 3)]
    for x, y in bibit:
        if banjir[y + 1, x + 1] or warni[y, x] > 25 or abu[y, x] < 120:
            continue
        cv2.floodFill(halus, banjir, (x, y), 0, (2, 2, 2), (2, 2, 2),
                      4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY)
    latar = banjir[1:-1, 1:-1] > 0
    hasil = cv2.morphologyEx((~latar).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, label, st, _ = cv2.connectedComponentsWithStats(hasil)
    if n < 2:
        return None
    luas = st[1:, cv2.CC_STAT_AREA]
    hasil = np.isin(label, 1 + np.flatnonzero(luas >= 0.04 * luas.max()))
    if not 0.02 < hasil.mean() < 0.9:
        return None

    # celah tertutup (antara dua kaki, lengan dan badan): sewarna latar sebaris, halus, di luar badan tengah
    bg = np.where(latar[..., None], halus, 0).astype(np.float32).sum(1)
    jumlah = latar.sum(1)
    baris = np.flatnonzero(jumlah > 8)
    if len(baris) > 8:
        warna = bg[baris] / jumlah[baris, None]
        warna = np.stack([np.interp(np.arange(h), baris, warna[:, k]) for k in range(3)], axis=1)
        ys, xs = np.nonzero(hasil)
        tinggi = ys.max() - ys.min() + 1
        cx = np.median(xs[ys < ys.min() + 0.2 * tinggi])
        gx = cv2.Sobel(abu.astype(np.float32), cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(abu.astype(np.float32), cv2.CV_32F, 0, 1)
        calon = hasil & (warni < 14) & (np.abs(halus - warna[:, None, :]).max(2) < 14) \
            & (cv2.blur(np.hypot(gx, gy), (5, 5)) < 22)
        tengah = (np.abs(np.arange(w)[None, :] - cx) < 0.09 * tinggi) \
            & (np.arange(h)[:, None] < ys.min() + 0.6 * tinggi)
        calon = cv2.morphologyEx((calon & ~tengah).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, label, st, _ = cv2.connectedComponentsWithStats(calon, connectivity=4)
        buang = 1 + np.flatnonzero(st[1:, cv2.CC_STAT_AREA] > 0.0004 * h * w)
        hasil &= ~np.isin(label, buang)

        # celah di antara dua kaki / ekor: lantai studio berbayang, pucat netral dan memanjang tegak
        calon = hasil & (warni < 14) & (abu > 150) & (cv2.blur(np.hypot(gx, gy), (5, 5)) < 45)
        calon[:int(ys.min() + 0.62 * tinggi)] = False
        calon = cv2.morphologyEx(calon.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 5), np.uint8))
        n, label, st, _ = cv2.connectedComponentsWithStats(calon, connectivity=4)
        buang = 1 + np.flatnonzero((st[1:, cv2.CC_STAT_AREA] > 0.0004 * h * w)
                                   & (st[1:, cv2.CC_STAT_HEIGHT] > 0.04 * tinggi)
                                   & (st[1:, cv2.CC_STAT_HEIGHT] > 0.8 * st[1:, cv2.CC_STAT_WIDTH])
                                   # celah menjulur sampai dekat lantai; kain putih di selangkangan tidak
                                   & (st[1:, cv2.CC_STAT_TOP] + st[1:, cv2.CC_STAT_HEIGHT] > ys.min() + 0.8 * tinggi))
        hasil &= ~np.isin(label, buang)
    hasil = _bersihkan(rata, hasil.astype(bool), latar, rgb, kisi)
    penuh[atas:bawah, kiri:kanan] = hasil.astype(np.uint8) * 255
    return penuh


def alpha_licin(rgba):
    """Jalur untuk objek pucat (kulit putih di depan latar abu muda): latar studio itu sangat licin,
    sedangkan kulit dan kain berserat. Dipakai hanya bila alpha() biasa melubangi objek."""
    rgb0 = cv2.cvtColor(rgba, cv2.COLOR_RGBA2RGB)
    x0, y0, x1, y1 = _isi_foto(rgb0)
    rgb = np.ascontiguousarray(rgb0[y0:y1, x0:x1])
    abu = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    warni = rgb.max(2).astype(np.int16) - rgb.min(2)
    rata = cv2.inpaint(rgb, _garis_kisi(abu, warni), 4, cv2.INPAINT_TELEA)
    h, w = abu.shape
    lembut = cv2.GaussianBlur(rata, (3, 3), 0)
    g = cv2.cvtColor(lembut, cv2.COLOR_RGB2GRAY).astype(np.float32)
    m = cv2.blur(g, (5, 5))
    sd = np.sqrt(np.maximum(cv2.blur(g * g, (5, 5)) - m * m, 0))        # "serat" di tiap piksel
    tepi = np.zeros((h, w), bool)
    tepi[:, :w // 12] = tepi[:, -w // 12:] = True
    tepi[:h // 25] = True
    pred = _warna_latar(rata, tepi)
    if pred is None:
        return None
    halus = lembut.astype(np.float32)
    beda = np.abs(halus - pred).max(2)
    for s in (24, 12):                      # latar ditaksir ulang dari sekitarnya: lantai berbayang ikut
        bobot = ((sd < 1.6) & (beda < 14)).astype(np.float32)
        jumlah = cv2.GaussianBlur(bobot, (0, 0), s)
        lokal = cv2.GaussianBlur(halus * bobot[..., None], (0, 0), s) / np.maximum(jumlah, 1e-6)[..., None]
        beda = np.abs(halus - np.where(jumlah[..., None] > 0.02, lokal, pred)).max(2)
    rona = cv2.cvtColor(lembut, cv2.COLOR_RGB2LAB)[..., 1:].astype(np.float32)
    bobot = ((sd < 1.6) & (beda < 8)).astype(np.float32)
    jumlah = np.maximum(cv2.GaussianBlur(bobot, (0, 0), 24), 1e-6)
    ab = np.abs(rona - cv2.GaussianBlur(rona * bobot[..., None], (0, 0), 24) / jumlah[..., None]).max(2)

    obj = ~(((sd < 2.0) & (beda < 10) & (ab < 2.5)) | ((beda < 7) & (ab < 1.8) & (sd < 6)))
    obj = cv2.morphologyEx(obj.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, label, st, _ = cv2.connectedComponentsWithStats(obj)
    if n < 2:
        return None
    obj = label == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    o = obj.astype(np.uint8)
    inti = cv2.erode(o, np.ones((9, 9), np.uint8)) > 0
    mk = np.where(obj, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    mk[inti & (beda > 14)] = cv2.GC_FGD
    mk[cv2.dilate(o, np.ones((5, 5), np.uint8)) == 0] = cv2.GC_BGD
    mk[(beda < 4) & (ab < 1.2) & (sd < 3)] = cv2.GC_BGD
    if not (mk == cv2.GC_FGD).any():
        return None
    cv2.setRNGSeed(0)
    cv2.grabCut(rata, mk, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    a = np.isin(mk, (cv2.GC_FGD, cv2.GC_PR_FGD)) & ~((beda < 5) & (ab < 1.5) & (sd < 4))
    a = cv2.morphologyEx(a.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, label, st, _ = cv2.connectedComponentsWithStats(a)
    if n < 2:
        return None
    a = label == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    # lubang tertutup: celah sungguhan bertepi tegas (lengan, kaki); kulit sewarna latar bertepi lembut
    n, label, st, _ = cv2.connectedComponentsWithStats((~a).astype(np.uint8), connectivity=4)
    for j in range(1, n):
        x, y, lb, tg, luas = st[j]
        if x > 0 and y > 0 and x + lb < w and y + tg < h:
            d = np.s_[max(y - 7, 0):y + tg + 7, max(x - 7, 0):x + lb + 7]
            ini = (label[d] == j).astype(np.uint8)
            cincin = (cv2.dilate(ini, np.ones((11, 11), np.uint8)) > 0) & (ini == 0)
            if luas < 0.0002 * h * w or np.percentile(beda[d][cincin], 70) < 28:
                a[d][ini > 0] = True
    # pinggiran sewarna latar (lingkar putih di sekitar rambut) dikupas beberapa piksel
    pudar = (beda < 14) & (ab < 4)
    for _ in range(4):
        dalam = cv2.erode(a.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        a &= ~(~dalam & pudar)
    penuh = np.zeros(rgba.shape[:2], np.uint8)
    penuh[y0:y1, x0:x1] = a.astype(np.uint8) * 255
    return penuh


def _bagian_hilang(c, lama, baru):
    """Seberapa banyak bagian dalam objek yang berserat (kulit, kain, bulu) dibuang alpha() biasa.
    Bayangan lantai licin dan bagian terbawah tidak dihitung."""
    g = cv2.GaussianBlur(cv2.cvtColor(c[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32), (3, 3), 0)
    m = cv2.blur(g, (5, 5))
    sd = np.sqrt(np.maximum(cv2.blur(g * g, (5, 5)) - m * m, 0))
    dalam = cv2.erode((baru > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    ys = np.flatnonzero(dalam.any(1))
    if not len(ys):
        return 0.0
    dalam[int(ys[0] + 0.85 * (ys[-1] - ys[0])):] = False
    hilang = dalam & (sd > 4) & (True if lama is None else lama == 0)
    return float(hilang.sum() / max(dalam.sum(), 1))


def _bukti_depan(c):
    """Positif bila objek pada foto samping menghadap ke kanan gambar."""
    rgb, a = c[..., :3].astype(np.int16), c[..., 3] > 127
    pucat = (np.ptp(rgb, axis=2) < 14) & (rgb.min(2) > 140)          # sisa bayangan lantai
    ys = np.flatnonzero(a.any(1))
    y0, t = ys[0], ys[-1] - ys[0] + 1

    def rentang(dari, sampai, m):
        x = np.nonzero(m[y0 + int(dari * t):y0 + int(sampai * t)])[1]
        return (np.percentile(x, 2), np.percentile(x, 98)) if len(x) else (0, 0)

    # telapak menjorok ke depan jauh lebih panjang daripada tumit ke belakang
    k0, k1 = rentang(0.955, 1.0, a & ~pucat)
    m0, m1 = rentang(0.885, 0.915, a & ~pucat)
    kaki = ((k1 - m1) - (m0 - k0)) / t
    # kulit wajah ada di sisi depan kepala
    atas = slice(y0, y0 + int(0.2 * t))
    ycc = cv2.cvtColor(c[atas][..., :3], cv2.COLOR_RGB2YCrCb)
    kulit = (ycc[..., 1] > 140) & (ycc[..., 1] < 172) & (ycc[..., 2] > 92) & (ycc[..., 2] < 125) \
        & (ycc[..., 0] > 90) & a[atas]
    wajah = 0.0
    if 30 < kulit.sum() < 0.35 * a[atas].sum():
        k0, k1 = rentang(0.0, 0.2, a)
        wajah = (float(np.median(np.nonzero(kulit)[1])) - (k0 + k1) / 2) / t
    # kepala orang berdiri sedikit di depan pergelangan kaki (moncong dan belalai menambahnya)
    k0, k1 = rentang(0.0, 0.16, a)
    m0, m1 = rentang(0.86, 0.93, a)
    condong = ((k0 + k1) - (m0 + m1)) / 2 / t
    return float(2 * kaki + wajah + 6 * condong)


def _beda(x, y):
    kecil = [cv2.resize(v, (128, 256), interpolation=cv2.INTER_AREA).astype(np.float32) for v in (x, y)]
    m = [k[..., 3] > 127 for k in kecil]
    bersama = m[0] & m[1]
    iou = bersama.sum() / max((m[0] | m[1]).sum(), 1)
    warna = np.abs(kecil[0][..., :3] - kecil[1][..., :3])[bersama].mean() if bersama.any() else 255
    return (1 - iou) + warna / 255


def arahkan(samping):
    """Susun foto samping: "kiri" menghadap ke kanan gambar, "kanan" menghadap ke kiri.

    Pembuat gambar sering salah arah, jadi arah dibaca dari gambarnya, bukan dari judul kotak."""
    nama = list(samping)
    sama = [samping[nama[0]]]
    for n in nama[1:]:                                  # samakan dulu arah semua foto samping
        c = samping[n]
        sama.append(min((c, c[:, ::-1]), key=lambda v: _beda(sama[0], v)))
    if sum(_bukti_depan(np.ascontiguousarray(c)) for c in sama) < 0:
        sama = [c[:, ::-1] for c in sama]
    return {n: np.ascontiguousarray(c if n == "kiri" else c[:, ::-1]) for n, c in zip(nama, sama)}


# Keenam proyeksi ortografis wajib dipertahankan. Sebelumnya tampak atas
# dan bawah terpotong dari pipeline meskipun sudah tersedia pada template 12 kotak.
PAKAI = {"depan": 0, "belakang": 1, "atas": 2, "kiri": 3, "kanan": 4, "bawah": 5}


def tampilan(rgba, paksa=False):
    """Lembar 12 kotak -> dict tampilan RGBA rapat (depan, belakang, kiri, kanan); None bila bukan lembar."""
    k = kotak(rgba, paksa)
    if k is None:
        return None
    hasil = {}
    petak = {nama: rgba[y:y + h, x:x + w].copy() for nama, (x, y, w, h) in ((n, k[i]) for n, i in PAKAI.items())}
    mask = {nama: alpha(c) for nama, c in petak.items()}
    # objek pucat dilubangi cara biasa: bila terbukti di salah satu tampak, semua pakai jalur licin
    lain = {n: alpha_licin(petak[n]) for n in ("depan", "belakang", "kiri", "kanan")}
    if any(m is not None and _bagian_hilang(petak[n], mask[n], m) > 0.07 for n, m in lain.items()):
        for nama, c in petak.items():
            m = lain[nama] if nama in lain else alpha_licin(c)
            if m is not None:
                mask[nama] = m
    for nama, c in petak.items():
        a = mask[nama]
        if a is None:
            continue
        # bagian yang sangat tipis (antena, sungut, kumis) ditebalkan sedikit supaya tidak putus di 3D
        tipis = a & ~cv2.morphologyEx(a, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        a = a | cv2.dilate(tipis, np.ones((3, 3), np.uint8))
        c[..., 3] = a
        ys, xs = np.nonzero(a)
        hasil[nama] = _rapikan_tepi(c[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    samping = {n: hasil[n] for n in ("kiri", "kanan") if n in hasil}
    if samping:
        hasil.update(arahkan(samping))
    if "depan" in hasil:                                    # close-up wajah (kotak 7)
        x, y, w, h = k[ISI.index("wajah_depan")]
        dekat = rgba[y:y + h, x:x + w].copy()
        dekat[..., 3] = 255
        if wajah.cari_dekat(dekat) is not None:
            hasil["wajah_dekat"] = dekat

    # Panel tambahan: jangan membuang detail tekstur, profil wajah, anggota badan,
    # dan pose hanya karena bukan salah satu dari enam siluet ortografis.
    def panel(nama, buang_header=True):
        x, y, w, h = k[ISI.index(nama)]
        c = rgba[y:y + h, x:x + w].copy()
        if buang_header:
            c = c[int(h * 0.19):, int(w * 0.035):int(w * 0.965)]
        return c

    def rapat_rgb(c):
        a = alpha(c)
        if a is None:
            return c[..., :3].copy()
        ys, xs = np.nonzero(a)
        if len(xs) < 32:
            return c[..., :3].copy()
        return c[ys.min():ys.max()+1, xs.min():xs.max()+1, :3].copy()

    # Panel bahan dipakai langsung oleh mesin satwa untuk relief mikro tekstur.
    hasil["petak_bahan"] = rapat_rgb(panel("bahan"))
    # Panel detail kaki, profil wajah, dan pose saat ini belum menjadi kendala
    # geometri; jangan menyamarkannya seolah-olah sudah diproses oleh mesin.
    return hasil


# ---------------------------------------------------------------- corak bahan dari database foto
def pasang_corak(m, petak, kuat=0.6, sasaran="bahan"):
    """Tambahkan relief bahan (sisik, bulu, kerutan ...) dari petak foto ke seluruh permukaan model.

    Warna model tetap dari foto pengguna; yang dipinjam dari petak hanya pola terang-gelapnya.
    sasaran "kulit": corak (pori-pori) hanya pada kulit; "bahan": pada semuanya kecuali kulit halus."""
    atlas = m["atlas"]
    H, W = atlas.shape[:2]
    sisi = max(48, max(H, W) // 16)
    g = cv2.resize(cv2.cvtColor(petak[..., :3], cv2.COLOR_RGB2GRAY), (sisi, sisi), interpolation=cv2.INTER_AREA)
    g = g.astype(np.float32)
    unit = np.hstack([g, g[:, ::-1]])
    unit = np.vstack([unit, unit[::-1]])                 # dicerminkan supaya sambungan tidak terlihat
    ubin = np.tile(unit, (H // unit.shape[0] + 1, W // unit.shape[1] + 1))[:H, :W]
    # untuk kulit hanya butiran halus (pori) yang dipinjam; garis kerutan dan bayangan petak dibuang
    ubin -= cv2.GaussianBlur(ubin, (0, 0), sisi / 48 if sasaran == "kulit" else sisi / 10)
    ubin = np.clip(ubin / max(2.5 * float(ubin.std()), 1.0), -1, 1)

    # kulit wajah dan tangan yang halus tidak diberi corak
    ycc = cv2.cvtColor(atlas, cv2.COLOR_RGB2YCrCb)
    kulit = cv2.inRange(ycc, (90, 140, 92), (255, 172, 125))
    if sasaran == "kulit":
        bobot = cv2.GaussianBlur(kulit, (0, 0), 3).astype(np.float32) / 255
    else:
        abu = ycc[..., 0].astype(np.float32)
        kasar = cv2.blur(np.abs(abu - cv2.GaussianBlur(abu, (0, 0), 2)), (9, 9))
        kulit[kasar > 5] = 0
        bobot = 1 - cv2.GaussianBlur(kulit, (0, 0), 3).astype(np.float32) / 255
    ubin *= bobot * float(np.clip(kuat, 0, 1.5))

    # pori kulit dibuat halus: kalau kuat, di sisi badan tertarik menjadi garis-garis
    timbul, warnai = (0.8, 0.03) if sasaran == "kulit" else (2.2, 0.08)
    n = m.get("peta_normal")
    if n is None or n.shape[:2] != (H, W):
        n = np.full((H, W, 3), (128, 128, 255), np.uint8)
    v = n.astype(np.float32) / 127.5 - 1
    v[..., 0] -= cv2.Sobel(ubin, cv2.CV_32F, 1, 0, scale=1 / 8) * timbul
    v[..., 1] += cv2.Sobel(ubin, cv2.CV_32F, 0, 1, scale=1 / 8) * timbul
    v /= np.maximum(np.linalg.norm(v, axis=2, keepdims=True), 1e-6)
    m["peta_normal"] = np.clip(v * 127.5 + 127.5, 0, 255).astype(np.uint8)
    m["atlas"] = np.clip(atlas * (1 + warnai * ubin[..., None]), 0, 255).astype(np.uint8)
    return m
