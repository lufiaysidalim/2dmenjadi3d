"""Memisahkan hewan dari latar studio pada tiap kotak lembar 12 kotak.

Latar lembar hewan polos bergradasi, sering bergaris kisi, kadang ada bayangan lantai atau pelat kaca
(tampak bawah). Urutan kerjanya: hapus garis kisi, tebak warna latar, pilih piksel yang berbeda, buang
bayangan, rapikan dengan GrabCut. Hewan putih diikuti dari garis tepinya. Dahan tempat bertengger
dianggap bagian dari foto dan dipertahankan.
"""

import cv2
import numpy as np

import lembar


def _latar(rgb, dalam=None, luar=None):
    """Perkiraan warna latar tiap piksel. Awalnya dicocokkan dari pinggir kotak; bila daerah latar
    sudah diketahui (luar), warnanya dirata-rata setempat sehingga cahaya melingkar studio ikut."""
    h, w = rgb.shape[:2]
    cincin = np.ones((h, w), bool)
    tepi = max(4, int(0.05 * min(h, w)))
    cincin[tepi:-tepi, tepi:-tepi] = False
    if dalam is not None:
        cincin = dalam & ~(cv2.erode(dalam.astype(np.uint8), np.ones((2 * tepi + 1,) * 2, np.uint8)) > 0)
    bg = lembar._warna_latar(rgb, cincin)
    if bg is None:
        bg = np.full(rgb.shape, np.median(rgb[cincin], 0), np.float32)
    if luar is None:
        return bg
    # latar yang jauh lebih terang daripada perkiraan berarti bulu putih yang "bocor": jangan dipakai
    pakai = luar & (np.abs(rgb - bg).max(2) < 45) & ((rgb - bg).mean(2) < 12)
    pakai = (cv2.erode(pakai.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0).astype(np.float32)
    kecil = (w // 4, h // 4)
    atas = cv2.resize((rgb - bg) * pakai[..., None], kecil, interpolation=cv2.INTER_AREA)
    bawah = cv2.resize(pakai, kecil, interpolation=cv2.INTER_AREA)
    atas = cv2.GaussianBlur(atas, (0, 0), 6)
    bawah = cv2.GaussianBlur(bawah, (0, 0), 6)
    sisa = atas / np.maximum(bawah, 1e-3)[..., None] * np.clip(bawah / 0.05, 0, 1)[..., None]
    return bg + cv2.resize(sisa, (w, h))


def _tanpa_kisi(rgb):
    """Hapus garis kisi tipis latar: baris/kolom yang lebih gelap dari tetangganya sampai ke pinggir."""
    rgb = rgb.copy()
    for sumbu in (0, 1):
        a = rgb if sumbu == 0 else rgb.transpose(1, 0, 2)
        abu = np.ascontiguousarray(a).astype(np.float32).mean(2)
        h, w = abu.shape
        gelap = cv2.morphologyEx(abu, cv2.MORPH_CLOSE, np.ones((7, 1), np.uint8)) - abu
        tepi = max(12, int(0.07 * w))
        garis = np.zeros(h, bool)
        for kolom in (slice(10, 10 + tepi), slice(w - 10 - tepi, w - 10)):
            garis |= (gelap[:, kolom] > 2.0).mean(1) > 0.85
        for y in np.flatnonzero(garis):
            if not 4 <= y < h - 4:
                continue
            isi = (a[y - 4].astype(np.int16) + a[y + 4]) // 2
            samar = np.abs(a[y].astype(np.int16) - isi).max(1) < 45
            a[y][samar] = isi[samar]
    return rgb


def _bingkai_bulat(rgb, r=22):
    """Daerah di dalam bingkai kotak bersudut bulat (garis bingkai yang tersisa di pinggir dibuang)."""
    h, w = rgb.shape[:2]
    abu = rgb.astype(np.float32).mean(2)
    batas = []
    for a in (abu.T, abu.T[::-1], abu, abu[::-1]):             # kiri, kanan, atas, bawah
        jauh = int(0.07 * a.shape[0])
        garis = (np.abs(a[2:jauh + 2] - (a[:jauh] + a[4:jauh + 4]) / 2) > 2.5).mean(1)
        k = np.flatnonzero(garis > 0.6)
        batas.append(max(7, int(k.max()) + 7) if len(k) else 7)
    x0, x1, y0, y1 = batas[0], w - 1 - batas[1], batas[2], h - 1 - batas[3]
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (x0 + r, y0), (x1 - r, y1), 1, -1)
    cv2.rectangle(m, (x0, y0 + r), (x1, y1 - r), 1, -1)
    for x in (x0 + r, x1 - r):
        for y in (y0 + r, y1 - r):
            cv2.circle(m, (x, y), r, 1, -1)
    return m > 0


def _dalam_garis_tepi(rgb, dalam, ambang=60, rapat=1):
    """Semua yang tidak bisa dicapai dari pinggir tanpa melewati garis tepi (untuk hewan putih)."""
    g = cv2.GaussianBlur(rgb, (5, 5), 1.0)
    tajam = np.max([cv2.magnitude(cv2.Scharr(g[..., i], cv2.CV_32F, 1, 0),
                                  cv2.Scharr(g[..., i], cv2.CV_32F, 0, 1)) for i in range(3)], 0)
    pagar = ((tajam >= ambang) & dalam).astype(np.uint8)
    if rapat > 1:
        pagar = cv2.morphologyEx(pagar, cv2.MORPH_CLOSE, np.ones((rapat, rapat), np.uint8))
    bebas = 1 - pagar
    _, label = cv2.connectedComponents(bebas, connectivity=4)
    luar = np.isin(label, np.unique(np.concatenate([label[0], label[-1], label[:, 0], label[:, -1]])))
    luar &= bebas > 0
    hasil = (~luar).astype(np.uint8)
    hasil = cv2.erode(hasil, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(hasil, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0


def _sifat(rgb):
    """(terang, warna): seberapa terang isi garis tepi dibanding latar, dan sepekat apa warnanya."""
    rgb = _tanpa_kisi(rgb)
    dalam = _bingkai_bulat(rgb)
    utuh = _bagian_besar(_dalam_garis_tepi(rgb, dalam, 40, 5), 0.05)
    if utuh.sum() < 500:
        return -100.0, 100.0
    halus = cv2.GaussianBlur(rgb, (3, 3), 0).astype(np.float32)
    beda = halus - _latar(halus, dalam)
    return float(np.median(beda.mean(2)[utuh])), float(np.median((halus.max(2) - halus.min(2))[utuh]))


def _hewan_putih(rgb, dalam):
    """Hewan putih di latar abu-abu: warnanya hampir sama, jadi bentuknya diikuti dari garis tepi."""
    utuh = _bagian_besar(_dalam_garis_tepi(rgb, dalam, 40, 5), 0.05)
    if utuh.sum() < 500:
        return None
    halus = cv2.GaussianBlur(rgb, (3, 3), 0).astype(np.float32)
    bg = _latar(halus, dalam, dalam & ~(cv2.dilate(utuh.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0))
    beda = halus - bg
    terang = beda.mean(2)
    warna = halus.max(2) - halus.min(2)
    abu = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ramai = cv2.blur(cv2.magnitude(cv2.Sobel(abu, cv2.CV_32F, 1, 0), cv2.Sobel(abu, cv2.CV_32F, 0, 1)), (7, 7))
    # pecah isi garis tepi menjadi daerah-daerah; daerah yang tidak lebih terang daripada latar di
    # bagian bawah adalah lantai, bayangan, atau latar di sela kaki (bulu putih selalu lebih terang)
    g = cv2.GaussianBlur(rgb, (5, 5), 1.0)
    tajam = np.max([cv2.magnitude(cv2.Scharr(g[..., i], cv2.CV_32F, 1, 0),
                                  cv2.Scharr(g[..., i], cv2.CV_32F, 0, 1)) for i in range(3)], 0)
    pagar = cv2.morphologyEx((tajam >= 40).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, label, st, pusat = cv2.connectedComponentsWithStats((utuh & (pagar == 0)).astype(np.uint8),
                                                           connectivity=4)
    ys = np.nonzero(utuh)[0]
    tengah = ys.min() + 0.55 * (ys.max() - ys.min())
    buang = np.zeros_like(utuh)
    for k in range(1, n):
        x, y, w, h, luas = st[k]
        if luas > 120 and pusat[k][1] > tengah:
            isi = label[y:y + h, x:x + w] == k
            datar = luas > 600 and np.median(ramai[y:y + h, x:x + w][isi]) < 11     # licin sama sekali
            gelap = np.median(terang[y:y + h, x:x + w][isi]) < (10 if datar else 3)
            if gelap and np.median(warna[y:y + h, x:x + w][isi]) < 18:
                buang[y:y + h, x:x + w] |= isi
    buang = cv2.dilate(buang.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    hasil = utuh & ~(buang & ((pagar == 0) | (terang < 3)))
    # sisa garis bayangan di bawah telapak
    telapak = ys.max() - 0.07 * (ys.max() - ys.min())
    hasil &= ~((np.arange(len(hasil))[:, None] > telapak) & (terang < 2) & (warna < 14))
    hasil = cv2.morphologyEx(hasil.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    return _bagian_besar(hasil > 0, 0.03)


def _bagian_putih(garis, terang, ramai):
    """Dari daerah yang dibatasi garis tepi, pilih yang memang hewan: sebagian besar lebih terang
    daripada latar atau bertekstur. Kotak-kotak di antara garis kisi latar tidak lolos."""
    n, label = cv2.connectedComponents(garis.astype(np.uint8), connectivity=4)
    tanda = ((terang > 7) | (ramai > 30)).astype(np.float64)
    luas = np.bincount(label.ravel(), minlength=n)
    porsi = np.bincount(label.ravel(), weights=tanda.ravel(), minlength=n) / np.maximum(luas, 1)
    pilih = porsi > 0.45
    pilih[0] = False
    return pilih[label]


def topeng(rgb, kaca=False, putih_saja=False):
    """Topeng hewan (bool) dari satu kotak foto RGB. kaca: ada pelat kaca, hanya warna yang jelas beda."""
    h, w = rgb.shape[:2]
    rgb = _tanpa_kisi(rgb)
    dalam = _bingkai_bulat(rgb)
    halus = cv2.GaussianBlur(rgb, (3, 3), 0).astype(np.float32)
    tertutup = _dalam_garis_tepi(rgb, dalam)
    bg = _latar(halus, dalam, dalam & ~(cv2.dilate(tertutup.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0))
    beda = halus - bg
    jauh = np.abs(beda).max(2)
    terang = beda.mean(2)
    warna = np.abs(beda - terang[..., None]).max(2)                 # beda warna, lepas dari terang-gelap
    if putih_saja and not kaca:
        putih_utuh = _hewan_putih(rgb, dalam)
        if putih_utuh is not None:
            return putih_utuh
    abu = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ramai = cv2.blur(cv2.magnitude(cv2.Sobel(abu, cv2.CV_32F, 1, 0), cv2.Sobel(abu, cv2.CV_32F, 0, 1)), (7, 7))

    awal = (jauh > 20) | ((ramai > 34) & (jauh > 8))
    if kaca:
        awal = (jauh > 34) | ((ramai > 60) & (jauh > 18))
    # bayangan lantai: lebih gelap daripada latar, warnanya sama, dan licin
    bayang = (terang < -6) & (terang > -85) & (warna < 9) & (ramai < 22)
    awal &= ~bayang & dalam
    awal = awal.astype(np.uint8)
    awal = cv2.morphologyEx(awal, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))       # garis kisi tipis
    awal = cv2.morphologyEx(awal, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    putih = _bagian_putih(tertutup, terang, ramai) & (not kaca)
    awal = awal | putih
    awal = _bagian_besar(awal > 0, 0.015)
    if awal.sum() < 0.002 * h * w:
        return awal

    m = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    m[awal] = cv2.GC_PR_FGD
    lebar = cv2.dilate(awal.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
    m[~lebar] = cv2.GC_BGD
    inti = (cv2.erode(awal.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & (jauh > 34)
    m[inti] = cv2.GC_FGD
    if inti.sum() > 50 and (m == cv2.GC_BGD).sum() > 50:
        cv2.setRNGSeed(1)
        cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), m, None, np.zeros((1, 65)), np.zeros((1, 65)),
                    3, cv2.GC_INIT_WITH_MASK)
        hasil = (m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)
    else:
        hasil = awal
    # GrabCut kadang menarik bayangan dan latar kembali
    hasil &= ~(bayang & ~(cv2.dilate(inti.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0))
    hasil &= ~((jauh < 9) & (ramai < 14))
    # bagian putih yang warnanya hampir sama dengan latar: ikuti garis tepinya, asal bukan bayangan
    hasil |= putih & ((jauh > 16) | (ramai > 26))
    hasil &= dalam
    hasil &= ~((jauh < 13) & (ramai < 13))
    # lubang yang lebih terang daripada latar pasti bagian hewan (perut atau bulu putih)
    n, label, st, _ = cv2.connectedComponentsWithStats((~hasil).astype(np.uint8), connectivity=4)
    for k in range(1, n):
        x, y, bw, bh, luas = st[k]
        if x > 0 and y > 0 and x + bw < w and y + bh < h:
            isi = label[y:y + bh, x:x + bw] == k
            petak = np.s_[y:y + bh, x:x + bw]
            beda_isi = np.median(jauh[petak][isi]) > 22 or np.median(ramai[petak][isi]) > 28
            if luas < 60 or (beda_isi and np.median(terang[petak][isi]) > 4):
                hasil[y:y + bh, x:x + bw][isi] = True
    hasil = cv2.morphologyEx(hasil.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return _bagian_besar(hasil > 0, 0.02)


def _bagian_besar(m, batas):
    """Buang serpihan yang jauh lebih kecil daripada bagian terbesar."""
    n, label, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if n < 2:
        return m.astype(bool)
    luas = st[1:, cv2.CC_STAT_AREA]
    return np.isin(label, 1 + np.flatnonzero(luas >= batas * luas.max()))


def _tanpa_bayangan_telapak(rgb, m):
    """Buang bayangan lantai yang tersisa di bawah telapak (licin, lebih gelap, tidak berwarna)."""
    ys = np.nonzero(m)[0]
    if len(ys) < 300:
        return m
    halus = cv2.GaussianBlur(rgb, (3, 3), 0).astype(np.float32)
    beda = halus - _latar(halus, _bingkai_bulat(rgb))
    abu = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ramai = cv2.blur(cv2.magnitude(cv2.Sobel(abu, cv2.CV_32F, 1, 0), cv2.Sobel(abu, cv2.CV_32F, 0, 1)), (5, 5))
    telapak = np.arange(len(m))[:, None] > ys.max() - 0.12 * (ys.max() - ys.min())
    bayang = telapak & (beda.mean(2) < -3) & (beda.mean(2) > -80) & (halus.max(2) - halus.min(2) < 16) & (ramai < 34)
    hasil = cv2.morphologyEx((m & ~bayang).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return _bagian_besar(hasil > 0, 0.02)


def _tanpa_latar_licin(rgb, m, putih):
    """Buang latar studio yang terperangkap di sela kaki/lengan: terang, tanpa warna, licin sama sekali,
    dan berada di paruh bawah. Pada hewan putih ia juga tidak boleh lebih terang daripada latar."""
    ys = np.nonzero(m)[0]
    if len(ys) < 300:
        return m
    bersih = _tanpa_kisi(rgb)
    abu = cv2.cvtColor(bersih, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ramai = cv2.blur(cv2.magnitude(cv2.Sobel(abu, cv2.CV_32F, 1, 0), cv2.Sobel(abu, cv2.CV_32F, 0, 1)), (7, 7))
    warna = bersih.max(2).astype(np.int16) - bersih.min(2)
    tinggi = ys.max() - ys.min()
    calon = m & (abu > 165) & (warna < 20) & (ramai < 14)
    if putih:
        halus = cv2.GaussianBlur(bersih, (3, 3), 0).astype(np.float32)
        calon &= (halus - _latar(halus, _bingkai_bulat(rgb))).mean(2) < 4
        med = cv2.medianBlur(abu.astype(np.uint8), 3).astype(np.float32)
        rata = cv2.blur(med, (5, 5))                    # latar studio nyaris tanpa butiran sama sekali
        butir = np.sqrt(np.maximum(cv2.blur(med * med, (5, 5)) - rata * rata, 0))
        licin = cv2.morphologyEx((m & (abu > 165) & (warna < 8) & (butir < 1.4)).astype(np.uint8),
                                 cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        calon |= licin > 0
        calon |= (m & (warna < 12) & ((halus - _latar(halus, _bingkai_bulat(rgb))).mean(2) < 2)
                  & (np.arange(len(m))[:, None] > ys.max() - 0.05 * tinggi))       # bayangan lantai
    else:                                             # bayangan tipis di bawah telapak
        dasar = np.arange(len(m))[:, None] > ys.max() - 0.08 * tinggi
        calon |= m & (abu > 145) & (warna < 18) & (ramai < 45) & dasar
    n, label, st, pusat = cv2.connectedComponentsWithStats(calon.astype(np.uint8))
    pilih = (st[1:, cv2.CC_STAT_AREA] > 0.002 * m.sum()) & (pusat[1:, 1] > ys.min() + 0.5 * tinggi)
    buang = np.isin(label, 1 + np.flatnonzero(pilih))
    if not buang.any():
        return m
    buang = cv2.dilate(buang.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    hasil = cv2.morphologyEx((m & ~buang).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return _bagian_besar(hasil > 0, 0.02)


def _rapikan(m):
    """Buang garis bayangan tipis yang terpisah, dan tambal lubang kecil di paruh atas badan."""
    n, label, st, pusat = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if n < 2:
        return m
    besar = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    atas, tinggi = st[besar, cv2.CC_STAT_TOP], st[besar, cv2.CC_STAT_HEIGHT]
    for k in range(1, n):
        x, y, w, h, luas = st[k]
        if k != besar and h < 0.07 * tinggi and w > 3 * h and pusat[k][1] > atas + 0.8 * tinggi:
            m = m & (label != k)
    n, label, st, pusat = cv2.connectedComponentsWithStats((~m).astype(np.uint8), connectivity=4)
    for k in range(1, n):
        x, y, w, h, luas = st[k]
        dalam = x > 0 and y > 0 and x + w < m.shape[1] and y + h < m.shape[0]
        if dalam and luas < 0.03 * m.sum() and pusat[k][1] < atas + 0.5 * tinggi:
            m = m | (label == k)
    return m


def _porsi_abu(rgb, m):
    """Bagian dalam badan yang hampir tanpa warna (hiu dan merpati tinggi, kebanyakan hewan rendah)."""
    dalam = cv2.erode(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    if dalam.sum() < 100:
        return 0.0
    abu = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return float((((rgb.max(2).astype(np.int16) - rgb.min(2)) < 24) & (abu > 80))[dalam].mean())


def _tanpa_pendar(rgb, m, abu_abu=False):
    """Buang pinggiran putih dan bayangan lantai yang masih menempel pada hewan berwarna.

    Keduanya nyaris tanpa warna dan licin. Pinggiran putih (pendar penajaman) dikupas dari tepi sampai
    bertemu warna hewan; bayangan dibuang per daerah bila tersambung ke latar di luar."""
    if m.sum() < 500:
        return m
    bersih = _tanpa_kisi(rgb)
    halus = cv2.GaussianBlur(bersih, (3, 3), 0).astype(np.float32)
    bg = _latar(halus, _bingkai_bulat(rgb), _bingkai_bulat(rgb) & ~(cv2.dilate(m.astype(np.uint8),
                                                                               np.ones((11, 11), np.uint8)) > 0))
    terang = (halus - bg).mean(2)
    pekat = halus.max(2) - halus.min(2)
    abu = cv2.cvtColor(bersih, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ramai = cv2.blur(cv2.magnitude(cv2.Sobel(abu, cv2.CV_32F, 1, 0), cv2.Sobel(abu, cv2.CV_32F, 0, 1)), (5, 5))
    silang = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    hasil = m.copy()
    # hewan yang badannya sendiri abu-abu (hiu, merpati, gajah): warna tidak bisa membedakannya dari bayangan,
    # jadi hanya pinggiran yang lebih terang daripada latar yang dikupas
    pendar = (pekat < 34) & (terang > (4 if abu_abu else -22))
    for _ in range(2):
        # 1. bayangan lantai: abu-abu, licin, sekitar seterang latar atau sedikit lebih gelap
        bayang = hasil & (pekat < 20) & (terang < 30) & (terang > -100) & (ramai < 48) & (abu > 95)
        bayang = cv2.morphologyEx((bayang & (not abu_abu)).astype(np.uint8), cv2.MORPH_OPEN,
                                  np.ones((3, 3), np.uint8))
        n, label = cv2.connectedComponents(bayang)
        luar = cv2.dilate((~hasil).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        kena = np.unique(label[luar & (bayang > 0)])
        hasil &= ~np.isin(label, kena[kena > 0])
        # 2. pinggiran putih: dikupas selapis demi selapis, paling dalam 9 piksel
        for _ in range(9):
            tepi = hasil & (cv2.erode(hasil.astype(np.uint8), silang) == 0)
            buang = tepi & pendar
            if not buang.any():
                break
            hasil &= ~buang
    # 3. latar yang terkurung di sela kaki: persis warna latar (atau bayangannya) dan licin
    kurung = hasil & (pekat < 14) & (terang < 4) & (terang > -70) & (ramai < 20) & (abu > 110) & (not abu_abu)
    kurung = cv2.morphologyEx(kurung.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, label, st, _ = cv2.connectedComponentsWithStats(kurung)
    hasil &= ~np.isin(label, 1 + np.flatnonzero(st[1:, cv2.CC_STAT_AREA] > 0.001 * m.sum()))
    if not abu_abu:
        # 4. celah sempit di sela kaki: daerah pucat yang sebagian warnanya persis warna latar polos.
        #    Bulu pucat hampir tidak pernah sama persis dengan latar.
        pucat = cv2.morphologyEx((hasil & (pekat < 22) & (abu > 150)).astype(np.uint8), cv2.MORPH_OPEN,
                                 np.ones((3, 3), np.uint8))
        n, label, st, _ = cv2.connectedComponentsWithStats(pucat)
        persis = np.bincount(label.ravel(), ((pekat < 9) & (np.abs(terang) < 7)).ravel(), n)
        luas = st[:, cv2.CC_STAT_AREA]
        pilih = (persis > 0.3 * luas) & (luas > 0.001 * m.sum())
        pilih[0] = False
        hasil &= ~pilih[label]
        # 5. bayangan lantai yang terkurung kaki: petak abu-abu luas yang licin di paruh bawah
        ys = np.nonzero(m)[0]
        abu2 = cv2.morphologyEx((hasil & (pekat < 20) & (abu > 95) & (terang < 4) & (ramai < 60)).astype(np.uint8),
                                cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, label, st, pusat = cv2.connectedComponentsWithStats(abu2)
        for k in range(1, n):
            if st[k, cv2.CC_STAT_AREA] > 0.02 * m.sum() and pusat[k][1] > ys.min() + 0.55 * np.ptp(ys):
                if np.median(ramai[label == k]) < 34:
                    hasil &= label != k
    hasil = cv2.morphologyEx(hasil.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    if hasil.sum() < 0.6 * m.sum():                          # hewannya sendiri pucat: jangan diubah
        return m
    return _bagian_besar(hasil, 0.01)


NAMA_TAMPAK = ("depan", "belakang", "atas", "kiri", "kanan", "bawah")


def _ada_pelat(m):
    """Ada tepi lurus panjang (mendatar atau tegak) pada topeng: ciri pelat kaca di bawah hewan."""
    baris = np.flatnonzero(m.sum(1) > 0.55 * m.shape[1])
    if not len(baris):
        return False
    x = np.argmax(m, 1)[m.any(1)]
    lurus = np.bincount(x).max()                        # banyak baris mulai di kolom yang sama
    return bool(lurus > 0.3 * len(x))


def rasio_samping_tubuh(m):
    """Estimasi lebar tubuh dari baris-baris siluet, lebih tahan terhadap senjata/aksesori.

    Bounding-box global mudah membesar oleh kapak, tongkat, ekor tipis, atau ornamen.
    Di sini lebar diukur per baris pada rentang vertikal inti, lalu dipakai persentil
    ke-75 agar tonjolan yang hanya muncul pada sedikit baris tidak mendominasi.
    """
    m = np.asarray(m, dtype=bool)
    ys, xs = np.nonzero(m)
    if len(ys) < 300:
        return None
    y0, y1 = int(ys.min()), int(ys.max())
    tinggi = y1 - y0 + 1
    if tinggi < 20:
        return None
    awal, akhir = y0 + int(0.12 * tinggi), y0 + int(0.90 * tinggi)
    lebar_baris = []
    for y in range(awal, max(awal + 1, akhir)):
        x = np.flatnonzero(m[y])
        if len(x) >= 3:
            # Persentil mengurangi pengaruh satu-dua piksel liar hasil segmentasi.
            lebar_baris.append(float(np.percentile(x, 98) - np.percentile(x, 2) + 1))
    if len(lebar_baris) < 8:
        return None
    return float(np.percentile(lebar_baris, 75) / tinggi)


def lembar_hewan(rgba, paksa=False):
    """Deteksi konservatif lembar hewan dari lebar tubuh pada dua tampak samping.

    Tidak memakai bounding-box global: aksesori yang melebar hanya pada sebagian
    baris (misalnya senjata karakter) tidak boleh otomatis mengubah manusia menjadi
    hewan. Kasus ambigu diperlakukan sebagai lembar umum/manusia; pengguna tetap
    dapat memilih mode hewan secara eksplisit.
    """
    kotak = lembar.kotak(rgba, paksa)
    if kotak is None:
        return False
    rasio = []
    for nama in ("kiri", "kanan"):
        x, y, w, h = kotak[lembar.ISI.index(nama)]
        m = topeng(rgba[y:y + h, x:x + w, :3].copy())
        nilai = rasio_samping_tubuh(m)
        if nilai is not None:
            rasio.append(nilai)
    # Perlu bukti lebar yang konsisten; satu tampak yang melebar saja belum cukup.
    return len(rasio) == 2 and float(np.mean(rasio)) > 0.85 and min(rasio) > 0.68


def potong_lembar(rgba, paksa=False):
    """12 kotak -> (tampak {nama: RGBA rapat}, detail {wajah_depan, bahan: RGB}, catatan) atau None."""
    kotak = lembar.kotak(rgba, paksa)
    if kotak is None:
        return None
    rgb = rgba[..., :3]
    sel = {nama: rgb[y:y + h, x:x + w].copy() for nama, (x, y, w, h) in zip(lembar.ISI, kotak)}
    detail = {n: sel[n] for n in ("wajah_depan", "bahan", "kulit")}
    sifat = np.median([_sifat(sel[n]) for n in NAMA_TAMPAK], 0)
    putih = bool(sifat[0] > -16 and sifat[1] < 22)             # hewan putih: seluruh lembar dinilai sekali
    if putih:
        catatan_putih = "hewan putih: bentuk diikuti dari garis tepi"
    tampak, mentah, catatan = {}, {}, [catatan_putih] if putih else []
    for nama in NAMA_TAMPAK:
        m = topeng(sel[nama], putih_saja=putih)
        ys, xs = np.nonzero(m)
        pelat = nama == "bawah" and len(ys) > 300 and _ada_pelat(m)
        if pelat or (len(ys) > 300 and m.sum() > 0.82 * (np.ptp(ys) + 1) * (np.ptp(xs) + 1)):
            m = topeng(sel[nama], kaca=True)          # persegi penuh = pelat kaca ikut terambil
            catatan.append(f"pelat kaca dibuang dari tampak {nama}")
        if nama not in ("atas", "bawah"):
            m = _tanpa_bayangan_telapak(sel[nama], m)
            m = _tanpa_latar_licin(sel[nama], m, putih)
        mentah[nama] = _rapikan(m)
    abu_abu = bool(np.median([_porsi_abu(sel[n], m) for n, m in mentah.items()]) > 0.45)
    for nama, m in mentah.items():
        if not putih:
            m = _tanpa_pendar(sel[nama], m, abu_abu)
        ys, xs = np.nonzero(m)
        if len(ys) < 300:
            continue
        potong = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        tampak[nama] = np.dstack([_tanpa_kisi(sel[nama])[potong], m[potong].astype(np.uint8) * 255])
    if "kiri" not in tampak or "depan" not in tampak:
        return None
    return tampak, detail, catatan
