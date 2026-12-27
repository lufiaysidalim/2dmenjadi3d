"""Wajah manusia: dicari pada foto depan, lalu permukaan mesh diberi lekuk anatomi.

Siluet depan dan samping hanya memberi bentuk luar kepala, sehingga wajah menjadi "balon" yang dilukisi.
Di sini letak wajah dicari dengan detektor klasik OpenCV (Haar cascade), letak mata dan mulut dibaca
dari gelap-terangnya, lalu kedalaman rongga mata, alis, hidung, bibir, dagu, dan tepi tudung ditambahkan."""

from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

_DETEKTOR = None


def _detektor():
    global _DETEKTOR
    if _DETEKTOR is None:
        sini = Path(__file__).resolve().parent
        _DETEKTOR = False
        for f in (sini / "wajah.xml", sini.parent / "data" / "wajah.xml", Path("wajah.xml")):
            if f.exists() and hasattr(cv2, "CascadeClassifier"):
                d = cv2.CascadeClassifier(str(f))
                if not d.empty():
                    _DETEKTOR = d
                break
    return _DETEKTOR


def _baca(abu, x, y, s):
    """Letak mata dan mulut di dalam kotak wajah, dibaca dari gelap-terangnya."""
    def baris_gelap(dari, sampai, x0, x1):
        g = abu[int(y + dari * s):int(y + sampai * s), int(x + x0 * s):int(x + x1 * s)]
        if g.shape[0] < 3 or not g.size:
            return y + (dari + sampai) / 2 * s
        profil = cv2.GaussianBlur(np.percentile(g, 25, axis=1).astype(np.float32)[:, None], (1, 3), 0)[:, 0]
        return y + dari * s + float(np.argmin(profil)) + 0.5

    mata = baris_gelap(0.3, 0.48, 0.18, 0.82)
    mulut = baris_gelap(0.7, 0.86, 0.34, 0.66)
    return dict(cx=float(x + s / 2), mata=float(mata), mulut=float(max(mulut, mata + 0.28 * s)), R=float(s / 2))


def _kulit(isi):
    """Bagian warna kulit manusia pada potongan RGB."""
    ycc = cv2.cvtColor(isi, cv2.COLOR_RGB2YCrCb)
    return cv2.inRange(ycc, (50, 133, 77), (255, 180, 135)).mean() / 255


def _pucat(isi):
    """Wajah manusia pucat / abu-abu (bukan hijau, biru, dsb.): warnanya nyaris netral dan terang."""
    lab = cv2.cvtColor(isi, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    L, a, b = np.median(lab, axis=0)
    return bool(L > 110 and np.hypot(a - 128, b - 128) < 12)


def cari_dekat(rgba):
    """Wajah pada foto close-up: dict seperti cari(), ditambah "kulit" (True bila berwarna kulit manusia)."""
    det = _detektor()
    if not det or rgba is None:
        return None
    h, w = rgba.shape[:2]
    abu = cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2GRAY)
    kotak = det.detectMultiScale(abu, 1.05, 4, minSize=(max(48, int(0.25 * w)),) * 2)
    if not len(kotak):
        return None
    x, y, s, _ = max(kotak, key=lambda k: k[2])
    isi = rgba[int(y + 0.2 * s):int(y + 0.9 * s), int(x + 0.2 * s):int(x + 0.8 * s), :3]
    return dict(_baca(abu, x, y, s), kulit=bool(_kulit(isi) >= 0.35))


def cari(rgba, dekat=None):
    """Wajah pada foto depan (RGBA rapat): dict(cx, mata, mulut, R, kulit) dalam piksel foto, atau None.

    dekat: foto close-up wajah. Bila di sana ada wajah, warna kulit tidak disyaratkan (mis. alien)."""
    det = _detektor()
    if not det:
        return None
    h, w = rgba.shape[:2]
    atas = rgba[:max(8, int(0.4 * h))]
    abu = cv2.cvtColor(atas[..., :3], cv2.COLOR_RGB2GRAY)
    abu = np.where(atas[..., 3] > 127, abu, 200).astype(np.uint8)
    k = float(np.clip(1600 / h, 0.5, 6))
    besar = cv2.resize(abu, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    kotak = det.detectMultiScale(besar, 1.05, 4, minSize=(max(24, int(0.045 * h * k)),) * 2,
                                 maxSize=(int(0.3 * h * k),) * 2)
    xs = np.nonzero(atas[:max(2, int(0.2 * h)), :, 3] > 127)[1]
    if not len(kotak) or not len(xs):
        return None
    poros = float(np.median(xs))
    pasti = cari_dekat(dekat) is not None
    calon = []
    for x, y, s, _ in np.asarray(kotak) / k:
        if abs(x + s / 2 - poros) > 0.1 * h:
            continue
        isi = rgba[int(y + 0.2 * s):int(y + 0.9 * s), int(x + 0.2 * s):int(x + 0.8 * s), :3]
        if not isi.size:
            continue
        kulit = _kulit(isi) >= 0.35
        if not kulit and not pasti:                          # bukan kulit manusia
            continue
        calon.append((y, -s, x, s, kulit))
    if not calon:
        return None
    y, _, x, s, kulit = min(calon)                           # yang paling atas

    isi = rgba[int(y + 0.2 * s):int(y + 0.9 * s), int(x + 0.2 * s):int(x + 0.8 * s), :3]
    return dict(_baca(abu, x, y, s), kulit=bool(kulit), pucat=bool(not kulit and _pucat(isi)))


def _g(a, lebar):
    return np.exp(-(a / lebar) ** 2)


def _halus(a, b, t):
    t = np.clip((t - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def koordinat(wj, x, y):
    """(u, t, r): u mendatar dalam setengah lebar wajah, t = 0 di mata dan 1 di mulut, r jarak elips."""
    u = (x - wj["cx"]) / wj["R"]
    t = (y - wj["mata"]) / (wj["mulut"] - wj["mata"])
    r = np.hypot(u / 0.84, (t - 0.42) / 1.5)
    return u, t, r


def kedalaman(u, t, r, tudung=True):
    """Lekuk wajah (positif = maju), dalam satuan setengah lebar wajah.

    tudung: wajah berada di dalam tudung / helm, jadi agak masuk dan dikelilingi tepi."""
    au = np.abs(u)
    dalam = _halus(1.18, 0.86, r)
    z = -0.10 * tudung * dalam - 0.24 * np.minimum(u * u, 1.2) * dalam   # wajah masuk; pipi membulat
    z += 0.09 * _g(t + 0.3, 0.15) * _g(au - 0.4, 0.3)                    # alis
    z += -0.17 * _g(au - 0.4, 0.19) * _g(t, 0.2)                         # rongga mata
    z += 0.07 * _g(au - 0.4, 0.11) * _g(t, 0.09)                         # bola mata
    tinggi = np.interp(t, [-0.35, -0.05, 0.35, 0.56, 0.66, 0.76, 0.86], [0, 0.07, 0.15, 0.22, 0.19, 0.06, 0])
    lebar = np.interp(t, [-0.2, 0.3, 0.62], [0.11, 0.14, 0.21])
    z += tinggi * _g(u, lebar)                                           # batang dan ujung hidung
    z += -0.07 * _g(u, 0.22) * _g(t - 0.02, 0.13)                        # pangkal hidung melekuk
    z += 0.10 * _g(au - 0.18, 0.09) * _g(t - 0.6, 0.09)                  # cuping hidung
    z += 0.05 * _g(au - 0.55, 0.22) * _g(t - 0.3, 0.3)                   # tulang pipi
    z += 0.09 * _g(u, 0.3) * _g(t - 0.9, 0.075)                          # bibir atas
    z += -0.08 * _g(u, 0.33) * _g(t - 1.02, 0.04)                        # belahan mulut
    z += 0.09 * _g(u, 0.26) * _g(t - 1.14, 0.075)                        # bibir bawah
    z += 0.12 * _g(u, 0.34) * _g(t - 1.55, 0.18)                         # dagu
    z += -0.12 * _g(u, 0.6) * _g(t - 2.02, 0.2) * dalam                  # bawah dagu
    z += 0.15 * tudung * _g(r - 1.24, 0.14)                              # tepi tudung / helm
    return z


def ukir(v, q, wj, di_depan, profil):
    """Tambahkan lekuk wajah ke verteks mesh. wj dalam satuan mesh (x ke kanan, y ke bawah).

    profil(y): kedalaman terdepan pada garis tengah wajah (dari foto samping) di ketinggian y
    (ke bawah); hidung dan dagu tidak boleh maju melewatinya."""
    u, t, r = koordinat(wj, v[:, 0], -v[:, 1])
    pilih = di_depan & (r < 1.6) & (t > -0.95)          # ubun-ubun tidak diubah
    if pilih.sum() < 20:
        return v
    v = v.copy()
    # ratakan dulu tonjolan acak di daerah wajah
    n = len(v)
    tepi = np.concatenate([q[:, [k, (k + 1) % 4]] for k in range(4)])
    jumlah = np.maximum(np.bincount(tepi[:, 0], minlength=n), 1)
    bobot = _halus(1.35, 0.9, r) * _halus(-0.95, -0.45, t) * di_depan
    for _ in range(12):
        rata = np.bincount(tepi[:, 0], weights=v[tepi[:, 1], 2], minlength=n) / jumlah
        v[:, 2] += 0.6 * bobot * (rata - v[:, 2])
    up, tp, rp = u[pilih], t[pilih], r[pilih]
    kuat = wj.get("kuat", 1.0)                              # wajah bukan manusia dipahat lebih halus
    lekuk = kedalaman(up, tp, rp, wj["tudung"]) * kuat
    atas = _halus(-0.95, -0.45, tp)
    z = v[pilih, 2] + wj["R"] * lekuk * _halus(1.6, 1.4, rp) * atas
    # bidang dasar wajah = profil samping dikurangi lekuk di garis tengah, lalu dihaluskan tegak:
    # letak hidung pada foto samping tidak persis sama, dan tanpa ini muncul alur melintang di pipi
    ts = np.linspace(-1.8, 2.8, 93)
    ys = wj["mata"] + ts * (wj["mulut"] - wj["mata"])
    nol = np.zeros_like(ts)
    d_tengah = kedalaman(nol, ts, koordinat(wj, np.full_like(ts, wj["cx"]), ys)[2], wj["tudung"]) * kuat
    dasar = gaussian_filter1d(profil(ys) - wj["R"] * d_tengah, 7, mode="nearest")
    batas = np.interp(tp, ts, dasar) + wj["R"] * (lekuk + 0.03)
    v[pilih, 2] = z - np.maximum(z - batas, 0) * _halus(1.3, 0.95, rp) * atas
    return v
