"""Perkiraan bagian yang tidak terlihat: isi sisi belakang, tekstur bahan, dan tambahan bentuk.

Semua keterangan bahan dan bentuk datang dari data/pengetahuan.json lewat p["kira"]:
    {bahan: {pola, ukuran, kuat, serat, ...}, lain: {...}, bentuk, isi, tambah: {rambut, kaki, ...}}
"""

import cv2
import numpy as np
from scipy import ndimage

import rangka


# ---------------------------------------------------------------- corak bahan (peta tinggi)
def _acak(h, w, sx, sy, benih):
    a = np.random.default_rng(benih).standard_normal((h, w)).astype(np.float32)
    a = cv2.GaussianBlur(a, (0, 0), max(sx, 0.4), sigmaY=max(sy, 0.4))
    return a / max(float(a.std()), 1e-6)


def _sel(h, w, s, benih):
    """Sel acak (Voronoi): jarak ke pusat terdekat dan jarak ke tepi sel."""
    rng = np.random.default_rng(benih)
    titik = np.ones((h, w), np.uint8)
    n = int(h * w / max(s * s, 4)) + 4
    titik[rng.integers(0, h, n), rng.integers(0, w, n)] = 0
    d, label = cv2.distanceTransformWithLabels(titik, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    tepi = np.ones((h, w), np.uint8)
    tepi[:-1][label[:-1] != label[1:]] = 0
    tepi[:, :-1][label[:, :-1] != label[:, 1:]] = 0
    return d, cv2.distanceTransform(tepi, cv2.DIST_L2, 3)


def corak(pola, h, w, s, benih=5):
    """Peta tinggi (rata-rata 0, simpangan 1) untuk satu pola; s = besar butir dalam piksel."""
    s = max(float(s), 2.0)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    if pola == "halus":
        return np.zeros((h, w), np.float32)
    if pola == "anyaman":
        a = np.sin(2 * np.pi * x / s) * np.sin(2 * np.pi * y / s) + 0.25 * _acak(h, w, 0.6, 0.6, benih)
    elif pola in ("bulu", "rambut"):
        panjang = s * (2.2 if pola == "rambut" else 0.55)
        geser = _acak(h, w, s * 2, s * 2, benih + 1) * s * 0.35
        a = cv2.remap(_acak(h, w, s * 0.07, panjang, benih), x + geser, y, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REFLECT)
    elif pola in ("sisik", "helai"):
        tinggi = s * (0.72 if pola == "sisik" else 0.55)
        baris = np.floor(y / tinggi)
        u = ((x + (baris % 2) * s / 2) % s) / s - 0.5
        v = (y % tinggi) / tinggi - 0.5
        a = np.sqrt(np.clip(1 - (u * 1.8) ** 2 - (v * 1.5) ** 2, 0, 1)) + 0.5 * v
    elif pola == "benjol":
        d, _ = _sel(h, w, s, benih)
        d2, tepi = _sel(h, w, s * 0.4, benih + 1)
        a = -(d / s) * 1.6 - (d2 / (s * 0.4)) * 0.4 + 0.25 * _acak(h, w, s * 0.1, s * 0.1, benih + 2)
    elif pola == "bintil":
        a = np.maximum(_acak(h, w, s * 0.22, s * 0.22, benih) - 0.7, 0)
    elif pola == "lempeng":
        _, tepi = _sel(h, w, s, benih)
        a = np.clip(tepi / (s * 0.14), 0, 1) + 0.12 * _acak(h, w, s * 0.05, s * 0.05, benih + 1)
    elif pola == "kayu":
        geser = _acak(h, w, s * 0.8, s * 3, benih) * s * 0.45
        a = np.abs(np.sin(np.pi * (x + geser) / (s * 0.5))) ** 0.5 + 0.2 * _acak(h, w, 0.6, s * 0.4, benih + 1)
    elif pola == "gores":
        a = _acak(h, w, s * 1.6, 0.5, benih)
    elif pola == "batu":
        a = (_acak(h, w, s * 0.5, s * 0.5, benih) + 0.5 * _acak(h, w, s * 0.18, s * 0.18, benih + 1)
             + 0.25 * _acak(h, w, 0.7, 0.7, benih + 2))
    elif pola == "urat":
        a = -np.abs(_acak(h, w, s * 0.35, s * 0.35, benih)) ** 0.6
    elif pola == "pori":
        a = -np.maximum(_acak(h, w, s * 0.3, s * 0.3, benih) - 0.6, 0) * 2 + 0.3 * _acak(h, w, s, s, benih + 1)
    else:                                             # butir
        a = _acak(h, w, s * 0.3, s * 0.3, benih)
    a = a - a.mean()
    return (a / max(float(a.std()), 1e-6)).astype(np.float32)


def normal_bahan(tinggi, kuat):
    """Peta normal dari peta tinggi; kemiringan rata-rata sebanding dengan 'kuat'."""
    dx = cv2.Sobel(tinggi, cv2.CV_32F, 1, 0, scale=1 / 8)
    dy = cv2.Sobel(tinggi, cv2.CV_32F, 0, 1, scale=1 / 8)
    rms = float(np.sqrt((dx * dx + dy * dy).mean()))
    f = 0.32 * kuat / rms if rms > 1e-6 else 0.0
    return dx * f, dy * f


def gabung_normal(peta, dx, dy):
    n = peta.astype(np.float32) / 127.5 - 1
    n[..., 0] -= dx
    n[..., 1] += dy
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
    return (n * 127.5 + 127.5).round().astype(np.uint8)


# ---------------------------------------------------------------- daerah bahan pada foto
def leher_v(mask):
    """Tinggi garis leher (0..1) sosok berdiri."""
    try:
        return float(np.clip(rangka.sendi_otomatis(mask.astype(np.uint8) * 255)["leher"][1], 0.08, 0.6))
    except Exception:  # noqa: BLE001 - siluet aneh: pakai perbandingan umum
        return 0.22


def _kulit(rgb):
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    y, cr, cb = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    return (y > 60) & (cr >= 138) & (cr <= 178) & (cb >= 80) & (cb <= 130)


def daerah_bahan(rgb, mask, kira, v_leher):
    """[(topeng, bahan)] - manusia dipisah menjadi rambut, kulit, dan kain."""
    bahan = kira["bahan"]
    lain = kira.get("lain")
    if not lain:
        return [(np.ones(mask.shape, bool), bahan)]
    if bahan.get("pola") != "pori":                    # robot dsb.: satu bahan
        return [(np.ones(mask.shape, bool), bahan)]
    kulit = _kulit(rgb)
    kulit = cv2.medianBlur(kulit.astype(np.uint8), 5) > 0
    hasil = [(kulit, bahan), (~kulit, lain)]
    if kira.get("kepala"):
        atas = np.arange(mask.shape[0])[:, None] < v_leher * mask.shape[0]
        hasil = [(kulit, bahan), (~kulit & ~atas, lain), (~kulit & atas, kira["kepala"])]
    return hasil


def detail(rgb, mask, kira, ukuran_asli, v_leher):
    """Gradien corak (dx, dy) dan peta tinggi untuk satu petak atlas.

    Petak atlas berbentuk bujur sangkar; corak dibuat pada perbandingan asli lalu direntangkan,
    supaya butirnya tidak gepeng.
    """
    n = rgb.shape[0]
    h0, w0 = ukuran_asli
    h, w = (n, max(16, round(n * w0 / h0))) if h0 >= w0 else (max(16, round(n * h0 / w0)), n)
    dx = np.zeros((n, n), np.float32)
    dy, tinggi = dx.copy(), dx.copy()
    for i, (topeng, b) in enumerate(daerah_bahan(rgb, mask, kira, v_leher)):
        if not topeng.any():
            continue
        t = corak(b["pola"], h, w, b["ukuran"] * max(h, w), 5 + i * 7)
        t = cv2.resize(t, (n, n), interpolation=cv2.INTER_LINEAR)
        gx, gy = normal_bahan(t, b["kuat"])
        dx[topeng], dy[topeng], tinggi[topeng] = gx[topeng], gy[topeng], t[topeng] * b.get("serat", 0)
    return dx, dy, tinggi


# ---------------------------------------------------------------- sisi belakang
def _isi_dari_tepi(rgb, mask, sumber=None):
    """Warna bagian dalam diisi dari pita dekat tepi siluet (bagian yang melingkar ke belakang).

    Rincian di tengah (wajah, kancing, logo) tidak ikut; pita warna baju dan celana tetap.
    """
    m = mask.astype(np.uint8)
    d = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    j = int(2 * np.percentile(d[mask], 92)) | 1
    lokal = ndimage.maximum_filter(d, size=max(3, j))
    rel = d / np.maximum(cv2.GaussianBlur(lokal, (0, 0), max(1.0, j / 5)), d + 1e-6)
    pita = mask & (rel > 0.1) & (rel < 0.34) & (d > 2)
    if sumber is not None and (pita & sumber).sum() >= 30:
        pita = pita & sumber
    elif pita.sum() < 30:
        pita = mask
    a = rgb.astype(np.float32) * pita[..., None]
    w = pita.astype(np.float32)
    tingkat = [(a, w)]
    while min(tingkat[-1][1].shape) > 2:
        a, w = tingkat[-1]
        tingkat.append((cv2.pyrDown(a), cv2.pyrDown(w)))
    a, w = tingkat[-1]
    warna = a / np.maximum(w[..., None], 1e-6)
    for a, w in reversed(tingkat[:-1]):
        naik = cv2.resize(warna, (w.shape[1], w.shape[0]), interpolation=cv2.INTER_LINEAR)
        yakin = np.clip(w * 4, 0, 1)[..., None]
        warna = yakin * a / np.maximum(w[..., None], 1e-6) + (1 - yakin) * naik
    n = rgb.shape[0]
    return cv2.GaussianBlur(warna, (0, 0), n / 150, sigmaY=n / 190)


def belakang(rgb, mask, kira, v_leher, serat):
    """Sisi belakang perkiraan, dalam susunan yang sama dengan foto depan (belum dicerminkan)."""
    n = rgb.shape[0]
    if kira.get("lain") and kira["bahan"].get("pola") == "pori":
        # manusia: kulit dan kain diisi terpisah, supaya warna leher dan tangan tidak meresap ke baju
        kulit = _kulit(rgb) & mask
        # mata dan mulut adalah "lubang" di dalam kulit wajah: ikut dihitung sebagai kulit, bukan kain
        luas = ndimage.binary_fill_holes(cv2.medianBlur(kulit.astype(np.uint8), 5) > 0) & mask
        hasil = np.where(luas[..., None], _isi_dari_tepi(rgb, mask, kulit), _isi_dari_tepi(rgb, mask, mask & ~luas))
    else:
        hasil = _isi_dari_tepi(rgb, mask)
    if (kira.get("tambah") or {}).get("rambut"):
        # belakang kepala tertutup rambut (atau topi): warna diambil dari puncak kepala
        puncak = mask.copy()
        puncak[int(0.35 * v_leher * n) + 2:] = False
        if puncak.sum() > 20:
            warna = np.median(rgb[puncak].astype(np.float32), axis=0)
            y = np.arange(n, dtype=np.float32) / n
            a = np.clip((v_leher * 1.04 + 0.02 - y) / 0.035, 0, 1)[:, None, None]
            hasil = hasil * (1 - a) + warna * a
    hasil = hasil * (1 + serat[..., None])
    hasil = np.clip(hasil, 0, 255).astype(np.uint8)
    return np.where(mask[..., None], hasil, rgb)


def perut(rgb, mask, serat):
    """Sisi bawah hewan yang difoto dari atas: lebih terang dan hampir polos."""
    dasar = _isi_dari_tepi(rgb, mask)
    terang = np.median(rgb[mask].astype(np.float32), axis=0)
    terang = terang + (np.array([232, 220, 190], np.float32) - terang) * 0.5
    hasil = (dasar * 0.3 + terang * 0.7) * (1 + serat[..., None])
    return np.clip(hasil, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- tambahan bentuk
def _putar(mask, d):
    """Benda putar: penampang tiap tinggi berupa lingkaran mengelilingi sumbu tegak.

    Jari-jari diambil dari sisi yang paling sempit terhadap sumbu, sehingga pegangan atau corot
    yang menonjol di satu sisi tetap berupa batang, bukan ikut menjadi piringan.
    """
    idx = np.broadcast_to(np.arange(mask.shape[1]), mask.shape)
    awal = np.maximum.accumulate(np.where(mask, -1, idx), axis=1) + 1
    akhir = mask.shape[1] - 2 - np.maximum.accumulate(np.where(mask[:, ::-1], -1, idx), axis=1)[:, ::-1]
    lebar, pusat = (akhir - awal + 1) / 2, (awal + akhir) / 2
    hasil = np.sqrt(np.clip(lebar * lebar - (idx - pusat) ** 2, 0, None)) * mask
    terlebar = np.where(mask, lebar, 0).argmax(axis=1)
    baris = np.nonzero(mask.any(1))[0]
    sumbu = float(np.median(pusat[baris, terlebar[baris]]))
    utama = mask & (awal <= sumbu) & (akhir >= sumbu)             # deret yang dilalui sumbu
    r = np.zeros(mask.shape[0])
    for y in np.nonzero(utama.any(1))[0]:
        x = np.argmax(utama[y])
        r[y] = min(sumbu - awal[y, x], akhir[y, x] - sumbu) + 0.5
    r = ndimage.median_filter(r, size=max(3, len(baris) // 30) | 1)[:, None]
    badan = np.sqrt(np.clip(r * r - (idx - sumbu) ** 2, 0, None))
    tonjolan = np.minimum(d, np.percentile(d[mask], 60))          # bagian di luar badan putar
    return np.where(utama, np.maximum(badan, np.minimum(tonjolan, hasil)), hasil) * mask


def bentuk_dasar(mask, d, profil, W, H):
    """Setengah tebal untuk bentuk yang bukan organik; None bila bentuk ini tidak cocok."""
    tepi = np.clip(d / max(0.035 * max(W, H), 2.0), 0, 1)
    bulat = np.sqrt(tepi * (2 - tepi))
    ys, xs = np.nonzero(mask)
    lebar, tinggi = np.ptp(xs) + 1, np.ptp(ys) + 1
    if profil == "putar":
        return _putar(mask, d)
    if profil == "kotak" and mask.sum() >= 0.72 * lebar * tinggi:
        return 0.5 * min(lebar, tinggi) * bulat * mask
    if profil == "pipih":
        return 0.12 * min(lebar, tinggi) * bulat * mask
    return None


def tambah_bentuk(zf, zb, mask, half, tambah, v_leher):
    """Sosok tegak: ujung kaki maju ke depan, rambut menambah isi di belakang kepala."""
    ys = np.nonzero(mask.any(1))[0]
    atas, bawah = ys[0], ys[-1]
    t = (np.arange(mask.shape[0], dtype=np.float32) - atas)[:, None] / max(bawah - atas, 1)
    if tambah.get("kaki"):
        a = np.clip((t - 0.91) / 0.05, 0, 1)
        zf = zf + half * 1.3 * a
    if tambah.get("rambut"):
        a = np.clip((v_leher - t) / 0.06, 0, 1)
        zb = zb - half * 0.22 * a
    return zf, zb
