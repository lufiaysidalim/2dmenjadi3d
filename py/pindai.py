"""Pemindaian gambar tanpa AI: pemisahan latar, kontur, bagian, relief, dan volume.

Semua memakai pengolahan citra klasik (OpenCV, SciPy, scikit-image).
"""

import cv2
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve


def _kecilkan(a, sisi, mode=cv2.INTER_AREA):
    sk = min(1.0, sisi / max(a.shape[:2]))
    if sk == 1.0:
        return a, 1.0
    return cv2.resize(a, (max(2, round(a.shape[1] * sk)), max(2, round(a.shape[0] * sk))),
                      interpolation=mode), sk


# ---------------------------------------------------------------- pemisahan latar
def _bersihkan(objek, isi_celah):
    objek = cv2.morphologyEx(objek.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    label, n = ndimage.label(objek, np.ones((3, 3)))
    if n > 1:
        luas = np.bincount(label.ravel())
        luas[0] = 0
        objek = np.isin(label, np.flatnonzero(luas > 0.03 * luas.max()))
    lubang = ndimage.binary_fill_holes(objek) & ~objek
    label, n = ndimage.label(lubang)
    if n:
        luas = np.bincount(label.ravel())
        isi = luas < (objek.size if isi_celah else 0.002 * objek.size)
        isi[0] = False
        objek |= isi[label]
    return objek


def grabcut(rgba, isi_celah=False, awal=None, kuas=None, putaran=6):
    """Latar rumit. awal: alpha sebelumnya. kuas: 1 = simpan, 2 = buang (koreksi pengguna)."""
    penuh = rgba[..., :3].copy()
    rgb, sk = _kecilkan(penuh, 640)
    h, w = rgb.shape[:2]
    halus = cv2.bilateralFilter(rgb, 7, 40, 7)
    if awal is None:
        # warna latar dipelajari dari pinggir gambar, lalu dicari yang berbeda
        lab = cv2.cvtColor(halus, cv2.COLOR_RGB2LAB).astype(np.float32)
        t = max(3, int(0.04 * min(h, w)))
        tepi = np.concatenate([lab[:t].reshape(-1, 3), lab[:, :t].reshape(-1, 3),
                               lab[:, -t:].reshape(-1, 3), lab[-t:].reshape(-1, 3)])
        cv2.setRNGSeed(7)
        contoh = tepi[:: max(1, len(tepi) // 4000)]
        _, _, pusat = cv2.kmeans(contoh, 6, None, (cv2.TERM_CRITERIA_MAX_ITER, 20, 1), 3, cv2.KMEANS_PP_CENTERS)
        beda = np.min([np.linalg.norm(lab - c, axis=2) for c in pusat], axis=0)
        yy, xx = np.mgrid[0:h, 0:w]
        tengah = np.exp(-(((xx - w / 2) / (0.42 * w)) ** 2 + ((yy - h / 2) / (0.46 * h)) ** 2))
        nilai = cv2.GaussianBlur((beda * (0.4 + tengah)).astype(np.float32), (0, 0), 2)
        n8 = cv2.normalize(nilai, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, biner = cv2.threshold(n8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = np.where(biner > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
        m[:2], m[-2:], m[:, :2], m[:, -2:] = (cv2.GC_BGD,) * 4
        m[cv2.erode(biner, np.ones((15, 15), np.uint8)) > 0] = cv2.GC_PR_FGD
    else:
        a = cv2.resize(awal, (w, h), interpolation=cv2.INTER_AREA) > 127
        m = np.where(a, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    if kuas is not None:
        k = cv2.resize(kuas, (w, h), interpolation=cv2.INTER_NEAREST)
        m[k == 1] = cv2.GC_FGD
        m[k == 2] = cv2.GC_BGD
    fg = (m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)
    if not fg.any() or fg.all():
        return None
    cv2.setRNGSeed(7)
    cv2.grabCut(halus, m, None, np.zeros((1, 65)), np.zeros((1, 65)), putaran, cv2.GC_INIT_WITH_MASK)
    objek = _bersihkan((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD), isi_celah)
    if not 0.003 < objek.mean() < 0.98:
        return None
    besar = cv2.resize(objek.astype(np.float32), (penuh.shape[1], penuh.shape[0]), interpolation=cv2.INTER_LINEAR)
    besar = cv2.GaussianBlur(besar, (0, 0), max(0.6, 0.7 / sk))
    return (besar > 0.5).astype(np.uint8) * 255


# ---------------------------------------------------------------- kontur, bagian, relief
def _abu_bersih(rgb, mask):
    """Terang (L) tanpa derau, dengan latar diisi warna tepi objek."""
    _, (iy, ix) = ndimage.distance_transform_edt(~mask, return_indices=True)
    isi = rgb[iy, ix]
    isi = cv2.fastNlMeansDenoisingColored(cv2.cvtColor(isi, cv2.COLOR_RGB2BGR), None, 4, 4, 7, 17)
    return cv2.cvtColor(isi, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32) / 255


def kontur_dalam(rgb, mask):
    """Kekuatan garis pemisah di dalam objek (0..1), dari beberapa skala."""
    L = _abu_bersih(rgb, mask)
    sisi = max(mask.shape)
    jumlah = np.zeros_like(L)
    for s in (sisi / 500, sisi / 220, sisi / 110):
        g = cv2.GaussianBlur(L, (0, 0), max(0.8, s))
        besar = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
        atas = np.percentile(besar[mask], 96) if mask.any() else 1
        jumlah += np.clip(besar / max(atas, 1e-4), 0, 1)
    jumlah /= 3
    dalam = cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    return np.clip((jumlah - 0.25) / 0.6, 0, 1) * dalam


def relief(rgb, mask):
    """Tinggi-rendah permukaan dari bayangan (shape from shading sederhana), kira-kira -1..1.

    Dua petunjuk digabung: (1) terang relatif terhadap sekitar pada beberapa skala,
    (2) integrasi kemiringan dari bayangan dengan metode Frankot-Chellappa.
    """
    L = _abu_bersih(rgb, mask)
    sisi = max(mask.shape)
    m = mask.astype(np.float32)

    def rata(a, s):
        return cv2.GaussianBlur(a * m, (0, 0), s) / np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-3)

    pita = np.zeros_like(L)
    for s, bobot in ((sisi / 400, 0.5), (sisi / 160, 0.8), (sisi / 70, 1.0), (sisi / 32, 0.8)):
        s = max(0.8, s)
        pita += bobot * (rata(L, s) - rata(L, s * 2.5))
    pita /= max(np.std(pita[mask]) * 2.2, 1e-4)

    # cahaya dianggap datang dari atas: kemiringan vertikal ~ perbedaan terang
    bayang = rata(L, max(1.0, sisi / 200)) - rata(L, sisi / 12)
    H, W = L.shape
    fy, fx = np.meshgrid(np.fft.fftfreq(2 * H), np.fft.fftfreq(2 * W), indexing="ij")
    q = np.fft.fft2(np.pad(bayang * m, ((0, H), (0, W)), mode="reflect"))
    p = np.fft.fft2(np.pad(cv2.Sobel(bayang, cv2.CV_32F, 1, 0, scale=1 / 8) * m, ((0, H), (0, W)), mode="reflect"))
    wx, wy = 2j * np.pi * fx, 2j * np.pi * fy
    pembagi = np.abs(wx) ** 2 + np.abs(wy) ** 2 + 0.004
    z = np.real(np.fft.ifft2((np.conj(wx) * p + np.conj(wy) * q) / pembagi))[:H, :W].astype(np.float32)
    z = np.where(mask, z - rata(z.astype(np.float32), sisi / 14), 0)
    z /= max(np.std(z[mask]) * 2.5, 1e-4)

    hasil = np.clip(0.75 * pita + 0.35 * z, -1.5, 1.5) / 1.5
    hasil -= 0.35 * np.clip(kontur_dalam(rgb, mask), 0, 1)       # garis = alur
    d = ndimage.distance_transform_edt(mask)
    tepi = np.clip(d / (0.02 * sisi), 0, 1)
    return (np.where(mask, hasil, 0) * tepi).astype(np.float32)


def pompa(mask, garis=None, kuat_garis=0.5):
    """Volume "dipompa": selesaikan persamaan Poisson di dalam siluet.

    garis (0..1) menekan volume di sepanjang kontur dalam, sehingga lengan, badan,
    kepala, dan bagian lain mendapat kebulatan sendiri-sendiri.
    Hasil: setengah tebal dalam satuan piksel peta.
    """
    kecil, sk = _kecilkan(mask.astype(np.uint8) * 255, 360)
    m = kecil > 127
    m[0] = m[-1] = False
    m[:, 0] = m[:, -1] = False
    if m.sum() < 9:
        return np.zeros(mask.shape, np.float32)
    nomor = np.full(m.shape, -1)
    nomor[m] = np.arange(m.sum())
    y, x = np.nonzero(m)
    n = len(y)
    i = np.arange(n)
    baris, kolom = [i], [i]
    diag = np.full(n, 4.0)
    if garis is not None:
        gk = cv2.resize(garis.astype(np.float32), (m.shape[1], m.shape[0]), interpolation=cv2.INTER_AREA)
        d = ndimage.distance_transform_edt(m)
        tipikal = max(np.percentile(d[m], 90), 2.0)
        kuat = np.clip((gk[y, x] - 0.45) * 2, 0, 1)        # hanya garis yang tegas
        diag += kuat_garis * kuat * 14 / tipikal ** 2
    nilai = [diag]
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        j = nomor[y + dy, x + dx]
        ok = j >= 0
        baris.append(i[ok])
        kolom.append(j[ok])
        nilai.append(np.full(ok.sum(), -1.0))
    A = sparse.csc_matrix((np.concatenate(nilai), (np.concatenate(baris), np.concatenate(kolom))), shape=(n, n))
    u = spsolve(A, np.ones(n))
    peta = np.zeros(m.shape, np.float32)
    peta[m] = np.sqrt(np.maximum(2 * u, 0))
    if sk != 1.0:
        peta = cv2.resize(peta, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_CUBIC) / sk
    else:
        peta = peta[: mask.shape[0], : mask.shape[1]]
    return np.maximum(peta, 0) * mask


# ---------------------------------------------------------------- gambar hasil pindai
def peta_pindai(rgba):
    """Gambar kecil tiap tahap pemindaian, untuk diperlihatkan kepada pengguna."""
    img, _ = _kecilkan(rgba, 420)
    rgb, mask = img[..., :3], img[..., 3] > 127
    garis = kontur_dalam(rgb, mask)
    rel = relief(rgb, mask)
    tinggi = pompa(mask, garis)
    tinggi = tinggi / max(tinggi.max(), 1e-6) + 0.12 * rel
    try:                                     # scikit-image dimuat saat tombol pindai ditekan
        from skimage.segmentation import felzenszwalb
        label = felzenszwalb(rgb, scale=180, sigma=0.8, min_size=max(30, mask.sum() // 120))
        jumlah = int(label.max()) + 1
        rata = np.zeros((jumlah, 3))
        for c in range(3):
            rata[:, c] = np.bincount(label.ravel(), rgb[..., c].ravel(), jumlah) / np.maximum(
                np.bincount(label.ravel(), minlength=jumlah), 1)
        warna = np.random.default_rng(3).integers(40, 255, (jumlah, 3))
        bagian = (0.35 * rata[label] + 0.65 * warna[label]).astype(np.uint8)
    except ImportError:
        bagian = rgb.copy()
    nx = -cv2.Sobel(tinggi.astype(np.float32), cv2.CV_32F, 1, 0, scale=max(mask.shape) / 40)
    ny = cv2.Sobel(tinggi.astype(np.float32), cv2.CV_32F, 0, 1, scale=max(mask.shape) / 40)
    normal = np.dstack([nx, ny, np.ones_like(nx)])
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)

    def png(a):
        a = np.dstack([a, np.where(mask, 255, 0).astype(np.uint8)])
        ok, data = cv2.imencode(".png", cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_RGBA2BGRA))
        return data.tobytes()

    abu = lambda a: np.repeat((np.clip(a, 0, 1) * 255)[..., None], 3, 2).astype(np.uint8)
    return [("Kontur", png(abu(1 - garis))), ("Bagian", png(bagian)),
            ("Kedalaman", png(abu((tinggi - tinggi.min()) / max(np.ptp(tinggi), 1e-6)))),
            ("Arah permukaan", png((normal * 127.5 + 127.5).astype(np.uint8)))]
