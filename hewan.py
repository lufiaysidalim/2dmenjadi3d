"""Cetakan hewan berkaki empat untuk foto dari DEPAN (berdiri atau duduk).

Dari depan, kaki belakang dan panjang badan tidak terlihat, jadi tidak bisa "dipompa" dari siluet.
Kepala diambil dari foto (bentuk dan wajahnya persis); leher, badan, empat kaki, dan ekor dibentuk
utuh, lalu diberi bulu dengan warna dari foto. Model menghadap +z, alas di y = 0.
"""

import cv2
import numpy as np
from scipy import ndimage

import gerak
import mesher
import perkiraan
import pindai
import bulu
import kepala_kucing
import templat

LEBAR_KEPALA = 220                       # satuan model: lebar kepala pada foto
# Semua ukuran dalam kelipatan lebar kepala: badan (panjang, setengah lebar, setengah tinggi),
# tinggi kaki, jari-jari pangkal & ujung kaki, jari-jari ekor, bentuk ekor.
DASAR = dict(panjang=1.15, lebar=0.36, tinggi=0.34, kaki=0.52, r0=0.135, r1=0.095, telapak=0.115,
             ekor=0.085, bentuk_ekor="naik")
PROPORSI = {
    "OBJ-041": dict(panjang=2.0, lebar=0.55, tinggi=0.55, kaki=0.9, r0=0.16, r1=0.085, telapak=0.1,
                    ekor=0.06, bentuk_ekor="turun"),                        # sapi, kambing, rusa
    "OBJ-042": dict(panjang=2.2, lebar=0.55, tinggi=0.58, kaki=1.35, r0=0.17, r1=0.085, telapak=0.11,
                    ekor=0.12, bentuk_ekor="turun"),                        # kuda
    "OBJ-043": dict(panjang=1.3, kaki=0.65),                                # anjing
}


def _proporsi(p):
    d = dict(DASAR, **PROPORSI.get(p.get("jenis_id"), {}))
    o = p.get("opsi") or {}
    if o.get("kaki") == "pendek":
        d.update(kaki=0.24, panjang=1.35)
    if o.get("kecil"):
        d.update(kaki=0.32)
    if o.get("ekor") == "tegak":
        d.update(ekor=0.17, bentuk_ekor="tegak")
    elif o.get("ekor") == "besar":
        d.update(ekor=0.17, bentuk_ekor="turun")
    return d


# ---------------------------------------------------------------- memisahkan kepala dari foto
def _lebar_tengah(mask):
    """Lebar siluet tiap baris, hanya deret yang melewati sumbu kepala."""
    H, W = mask.shape
    atas = mask[:max(3, int(0.35 * H))]
    cx = int(round(np.nonzero(atas)[1].mean()))
    lebar, tengah = np.zeros(H), np.full(H, cx, float)
    for y in range(H):
        xs = np.nonzero(mask[y])[0]
        if not len(xs):
            continue
        deret = np.split(xs, np.nonzero(np.diff(xs) > 1)[0] + 1)
        d = min(deret, key=lambda r: 0 if r[0] <= cx <= r[-1] else min(abs(r[0] - cx), abs(r[-1] - cx)))
        lebar[y], tengah[y] = len(d), (d[0] + d[-1]) / 2
    return lebar, tengah


def cari_leher(mask):
    """Baris leher: penyempitan pertama di bawah bagian kepala yang paling lebar."""
    H = mask.shape[0]
    lebar, _ = _lebar_tengah(mask)
    halus = ndimage.gaussian_filter1d(lebar, max(1.0, 0.012 * H))
    a, b = int(0.15 * H), int(0.55 * H)
    for y in range(a, int(0.75 * H)):
        j = max(2, int(0.035 * H))
        puncak = halus[a:y].max() if y > a else halus[y]
        if halus[y] <= halus[y - j:y + j + 1].min() + 1e-6 and halus[y] < 0.93 * puncak:
            return y
    y = a + int(np.argmax(halus[a:b]))
    return int(min(0.72 * H, max(0.52 * H, y + 0.12 * H)))


def _potong_kepala(rgba, leher):
    """Siluet kepala: semua di atas leher, ditambah dagu yang membulat."""
    mask = rgba[..., 3] > 127
    H, W = mask.shape
    lebar, tengah = _lebar_tengah(mask)
    cx, lb = tengah[leher], max(lebar[leher], 0.2 * W)
    yy, xx = np.mgrid[0:H, 0:W]
    dagu = ((xx - cx) / (0.5 * lb)) ** 2 + ((yy - leher) / max(0.14 * leher, 4.0)) ** 2 <= 1
    kepala = mask & ((yy <= leher) | dagu)
    label, n = ndimage.label(kepala)
    if n > 1:
        kepala = label == 1 + np.argmax(ndimage.sum(kepala, label, range(1, n + 1)))
    ys, xs = np.nonzero(kepala)
    return kepala, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)


# ---------------------------------------------------------------- wajah: tegakkan kepala, singkirkan kaki yang menutupi
def cari_mata(rgba):
    """Sepasang mata: dua bercak gelap seukuran, hampir mendatar. None bila tidak jelas."""
    mask = rgba[..., 3] > 127
    H, W = mask.shape
    abu = cv2.cvtColor(mesher.rembes(rgba), cv2.COLOR_RGB2GRAY).astype(np.float32)
    s = max(H, W)
    beda = cv2.GaussianBlur(abu, (0, 0), 0.035 * s) - cv2.GaussianBlur(abu, (0, 0), 1.0)
    dalam = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    calon = []
    for ambang in (90, 65, 45):
        label, n = ndimage.label((beda > ambang) & dalam)
        for i, kotak in enumerate(ndimage.find_objects(label), 1):
            isi = label[kotak] == i
            h, w = isi.shape
            luas = int(isi.sum())
            y = (kotak[0].start + kotak[0].stop - 1) / 2
            x = (kotak[1].start + kotak[1].stop - 1) / 2
            if 0.00012 * mask.sum() < luas < 0.012 * mask.sum() and 0.5 < w / h < 2.2 and luas > 0.5 * w * h \
                    and y < 0.6 * H:
                calon.append((x, y, luas, float(beda[kotak][isi].mean())))
        if len(calon) >= 2:
            break
    terbaik, nilai_terbaik = None, 0.0
    for i, a in enumerate(calon):
        for b in calon[i + 1:]:
            kiri, kanan = sorted((a, b))
            dx, dy = kanan[0] - kiri[0], kanan[1] - kiri[1]
            jarak = float(np.hypot(dx, dy))
            sudut = float(np.degrees(np.arctan2(dy, max(dx, 1e-6))))
            rasio = min(a[2], b[2]) / max(a[2], b[2])
            baris = np.flatnonzero(mask[int((a[1] + b[1]) / 2)])
            lebar = float(np.ptp(baris)) if len(baris) else W
            if abs(sudut) > 32 or rasio < 0.45 or not 0.16 * lebar < jarak < 0.62 * lebar \
                    or jarak < 2.2 * np.sqrt(max(a[2], b[2])):
                continue
            tengah = abu[int((a[1] + b[1]) / 2), int((a[0] + b[0]) / 2)]
            gelap = abu[int(a[1]), int(a[0])]
            if tengah < gelap + 40:
                continue
            nilai = np.sqrt(a[2] * b[2]) * min(a[3], b[3]) * rasio ** 2 * (1 - abs(sudut) / 60)
            if nilai > nilai_terbaik:
                terbaik, nilai_terbaik = (kiri[:2], kanan[:2]), nilai
    return None if terbaik is None else np.array(terbaik, float)


def wajah_tegak(rgba):
    """Putar foto sampai mata mendatar, lalu buat siluet kepala tanpa kaki yang terangkat.

    Kembalikan (foto, siluet_kepala, baris_leher, matriks_putar) atau None bila mata tidak ditemukan.
    """
    mata = cari_mata(rgba)
    if mata is None:
        return None
    (x0, y0), (x1, y1) = mata
    sudut = float(np.degrees(np.arctan2(y1 - y0, x1 - x0)))
    pusat = ((x0 + x1) / 2, (y0 + y1) / 2)
    d = float(np.hypot(x1 - x0, y1 - y0))
    H, W = rgba.shape[:2]
    M = cv2.getRotationMatrix2D(pusat, sudut if abs(sudut) > 3 else 0.0, 1.0)
    sisi = np.array([[0, 0], [W, 0], [0, H], [W, H]], float) @ M[:, :2].T + M[:, 2]
    M[:, 2] -= sisi.min(0)
    ukuran = tuple(int(np.ceil(a)) for a in np.ptp(sisi, axis=0))
    isi = np.dstack([mesher.rembes(rgba), rgba[..., 3]])
    putar = cv2.warpAffine(isi, M, ukuran, flags=cv2.INTER_LINEAR)
    cx, cy = M[:, :2] @ pusat + M[:, 2]
    mask = putar[..., 3] > 127
    H, W = mask.shape
    yy, xx = np.mgrid[0:H, 0:W]
    leher = int(min(H - 2, round(cy + 1.3 * d)))

    # sisi pipi-bawah dibandingkan dengan cerminannya: kaki yang terangkat tampak sebagai bercak gelap
    # (bantalan) atau tonjolan yang tidak ada di sisi lain
    peta_x = np.clip(2 * cx - xx, 0, W - 1).astype(np.float32)
    cermin = cv2.remap(putar, peta_x, yy.astype(np.float32), cv2.INTER_LINEAR)
    abu = cv2.cvtColor(putar[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    abu_c = cv2.cvtColor(cermin[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    mask_c = cermin[..., 3] > 127
    daerah = (yy > cy + 0.3 * d) & (yy <= leher) & (np.abs(xx - cx) > 0.4 * d) & (np.abs(xx - cx) < 2.0 * d)
    asing = daerah & mask & ((mask_c & (abu_c - abu > 55)) | ~mask_c)
    nilai = [float(asing[(xx - cx) * t > 0].sum()) / max(int(daerah[(xx - cx) * t > 0].sum()), 1) for t in (-1, 1)]
    terhalang = None
    if max(nilai) > 0.07 and max(nilai) > 1.6 * min(nilai):
        terhalang = 1 if nilai[1] > nilai[0] else -1
    if terhalang:
        # sisi yang tertutup diisi cerminan sisi yang bersih (hidung dan mulut di tengah dibiarkan)
        jauh = (xx - cx) * terhalang
        bobot = np.clip((jauh - 0.3 * d) / (0.15 * d), 0, 1) * np.clip((yy - cy - 0.05 * d) / (0.15 * d), 0, 1)
        putar = np.clip(putar * (1 - bobot[..., None]) + cermin * bobot[..., None], 0, 255).astype(np.uint8)
        mask = putar[..., 3] > 127

    # batas kepala: paling lebar 2 jarak mata dari sumbu, bawahnya membulat seperti dagu
    batas = np.where(yy <= cy + 0.6 * d, 2.0 * d,
                     2.0 * d * np.sqrt(np.clip(1 - ((yy - cy - 0.6 * d) / (0.95 * d)) ** 2, 0, 1)))
    kepala = mask & (np.abs(xx - cx) <= batas) & (yy <= cy + 1.5 * d)
    kepala = cv2.morphologyEx(kepala.astype(np.uint8), cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    label, n = ndimage.label(kepala)
    if n > 1:
        kepala = label == 1 + np.argmax(ndimage.sum(kepala, label, range(1, n + 1)))
    if kepala.sum() < 2 * d * d:
        return None
    return putar, kepala, leher, M


def titik_editor(rgba, p):
    mask = rgba[..., 3] > 127
    H, W = mask.shape
    w = wajah_tegak(rgba)
    if w:                                              # garis leher di bawah dagu, ikut miringnya kepala
        putar, kepala, leher, M = w
        xs = np.nonzero(kepala[leher - 2])[0] if kepala[leher - 2].any() else np.nonzero(kepala.any(0))[0]
        ujung = np.array([[xs.min(), leher], [xs.max(), leher]], float)
        ujung = (ujung - M[:, 2]) @ np.linalg.inv(M[:, :2]).T
        titik = {n: [round(float(np.clip(u[0] / W, 0, 1)), 4), round(float(np.clip(u[1] / H, 0, 1)), 4)]
                 for n, u in zip(("leher_kiri", "leher_kanan"), ujung)}
        return dict(titik=titik, bentuk=[["garis", "leher_kiri", "leher_kanan"]])
    y = cari_leher(mask)
    lebar, tengah = _lebar_tengah(mask)
    a, b = tengah[y] - lebar[y] / 2, tengah[y] + lebar[y] / 2
    titik = {"leher_kiri": [round(a / W, 4), round(y / H, 4)], "leher_kanan": [round(b / W, 4), round(y / H, 4)]}
    return dict(titik=titik, bentuk=[["garis", "leher_kiri", "leher_kanan"]])


# ---------------------------------------------------------------- bentuk
def _kapsul(x, y, z, a, b, ra, rb, pipih=1.0):
    """Jarak bertanda (positif di dalam) ke kerucut membulat dari a ke b."""
    ab = b - a
    px, py, pz = x - a[0], y - a[1], z - a[2]
    t = np.clip((px * ab[0] + py * ab[1] + pz * ab[2]) / max(float(ab @ ab), 1e-9), 0, 1)
    d = np.sqrt(((px - t * ab[0]) * pipih) ** 2 + (py - t * ab[1]) ** 2 + (pz - t * ab[2]) ** 2)
    return ra + (rb - ra) * t - d


def _gabung(a, b, k):
    """Gabungan halus dua bentuk (positif di dalam)."""
    h = np.clip(0.5 + 0.5 * (a - b) / k, 0, 1)
    return b * (1 - h) + a * h + k * h * (1 - h)


def _volume(lo, hi, res, fungsi):
    s = float(max(hi - lo)) / res
    sumbu = [np.arange(lo[i] - 2 * s, hi[i] + 2 * s + 1e-6, s, dtype=np.float32) for i in range(3)]
    F = fungsi(*np.meshgrid(*sumbu, indexing="ij"), s).astype(np.float32)
    for a in range(3):
        for i in (0, -1):
            tepi = [slice(None)] * 3
            tepi[a] = i
            F[tuple(tepi)] = -s
    return F, np.array([sumbu[0][0], sumbu[1][0], sumbu[2][0]]), s


def _lentur(titik, jari, bagi=8):
    """Jalur patah-patah menjadi lengkung halus (Catmull-Rom) dengan jari-jari menyusut rata."""
    P = [2 * titik[0] - titik[1]] + list(titik) + [2 * titik[-1] - titik[-2]]
    q, r = [], []
    for i in range(len(titik) - 1):
        a, b, c, d = P[i:i + 4]
        for u in np.arange(bagi) / bagi:
            q.append(0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u
                            + (3 * b - 3 * c + d - a) * u ** 3))
            r.append(jari[i] + (jari[i + 1] - jari[i]) * u)
    return q + [titik[-1]], r + [jari[-1]]


class _Tubuh:
    def __init__(self, ruas, lunak):
        self.ruas, self.lunak = ruas, lunak         # ruas: (a, b, ra, rb, pipih, kelompok)

    def kotak(self):
        ujung = [(q - max(ra, rb), q + max(ra, rb)) for a, b, ra, rb, _, _ in self.ruas for q in (a, b)]
        return np.min([u[0] for u in ujung], 0), np.max([u[1] for u in ujung], 0)

    def nilai(self, P):
        """Jarak bertanda pada titik-titik (n, 3)."""
        hasil = np.full(len(P), -1e4)
        for nama in dict.fromkeys(r[5] for r in self.ruas):
            satu = np.full(len(P), -1e4)
            for a, b, ra, rb, pipih, _ in (r for r in self.ruas if r[5] == nama):
                satu = np.maximum(satu, _kapsul(P[:, 0], P[:, 1], P[:, 2], a, b, ra, rb, pipih))
            hasil = _gabung(hasil, satu, self.lunak)
        return hasil

    def medan(self, res):
        return _volume(*self.kotak(), res, self.isi)

    def isi(self, x, y, z, s):
        hasil = np.full(x.shape, -1e4, np.float32)
        # ruas satu kelompok (satu kaki, ekor, dst.) disatukan apa adanya sehingga mulus;
        # peleburan lunak hanya antar kelompok (pangkal kaki dan ekor ke badan)
        for nama in dict.fromkeys(r[5] for r in self.ruas):
            satu = np.full(x.shape, -1e4, np.float32)
            for a, b, ra, rb, pipih, _ in (r for r in self.ruas if r[5] == nama):
                r = max(ra, rb) / min(pipih, 1.0) + self.lunak + 2 * s
                kotak = tuple(
                    slice(*np.searchsorted(sumbu, [min(a[i], b[i]) - r, max(a[i], b[i]) + r]))
                    for i, sumbu in enumerate((x[:, 0, 0], y[0, :, 0], z[0, 0, :])))
                d = _kapsul(x[kotak], y[kotak], z[kotak], a, b, ra, rb, pipih)
                satu[kotak] = np.maximum(satu[kotak], d)
            hasil = _gabung(hasil, satu, self.lunak)
        return hasil


class _Utuh:
    """Badan dan kepala anatomis dilebur menjadi satu kulit tanpa sambungan."""

    def __init__(self, tubuh, kepala):
        self.tubuh, self.kepala = tubuh, kepala

    def medan(self, res):
        (a, b), (c, d) = self.tubuh.kotak(), self.kepala.kotak()

        def F(x, y, z, s):
            badan = self.tubuh.isi(x, y, z, s)
            kepala = np.full(x.shape, -1e4, np.float32)
            kotak = tuple(slice(*np.searchsorted(sumbu, [c[i] - 2 * s, d[i] + 2 * s]))
                          for i, sumbu in enumerate((x[:, 0, 0], y[0, :, 0], z[0, 0, :])))
            kepala[kotak] = self.kepala.isi(x[kotak], y[kotak], z[kotak])
            return _gabung(badan, kepala, 0.09 * self.kepala.h)

        return _volume(np.minimum(a, c), np.maximum(b, d), res, F)


class _Kepala:
    """Kepala: tengkorak bulat + moncong + telinga tipis, dibatasi garis luar foto.

    x ke kanan gambar, y ke atas, z ke wajah. Dari samping kepala bulat bermoncong, bukan tabung.
    """

    def __init__(self, mask, cx, y_leher, y0, z0):
        self.cx, self.yl, self.y0, self.z0 = cx, y_leher, y0, z0
        H, W = mask.shape
        m = np.pad(mask, 4)
        ys, xs = np.nonzero(mask)
        self.kotak = (xs.min(), ys.min(), xs.max(), ys.max())
        # dahi = puncak di garis tengah (di antara kedua telinga), dagu = dasar siluet
        tengah = mask[:, max(0, int(cx - 0.08 * W)):int(cx + 0.08 * W) + 1].any(axis=1)
        dahi = float(np.argmax(tengah)) if tengah.any() else float(ys.min())
        dagu = float(ys.max())
        cy, ry = (dahi + dagu) / 2, max((dagu - dahi) / 2 * 1.03, 4.0)
        baris = mask[int(np.clip(cy, 0, H - 1))]
        kol = np.flatnonzero(baris)
        rx = max(min(cx - kol.min(), kol.max() - cx), 0.3 * W) if len(kol) else 0.45 * W

        yy, xx = np.mgrid[0:H + 8, 0:W + 8].astype(np.float32)
        u, v = (xx - 4 - cx) / rx, (yy - 4 - cy) / ry
        kubah = np.clip(1 - np.abs(u) ** 2.3 - np.abs(v) ** 2.3, 0, 1) ** (1 / 2.1)
        tipis = np.minimum(pindai.pompa(m, None, 0.0), 0.055 * W).astype(np.float32)   # telinga, rumbai bulu
        moncong = 0.2 * rx * np.exp(-((u / 0.34) ** 2 + ((v - 0.38) / 0.27) ** 2))
        depan = np.maximum(0.82 * rx * kubah + moncong * (kubah > 0.05), tipis)
        belakang = np.maximum(0.9 * rx * kubah, tipis)
        halus = lambda t: cv2.GaussianBlur(t.astype(np.float32), (0, 0), 1.6)
        self.depan, self.belakang = halus(depan), halus(belakang)
        # di bawah telinga, rumbai bulu di luar tengkorak dipangkas supaya tidak jadi sirip pipih
        batas = m & ((v < -0.35) | (np.abs(u) ** 2.3 + np.abs(v) ** 2.3 < 1.02))
        self.sdf = mesher.jarak_bertanda(batas).astype(np.float32)

    def medan(self, res):
        x0, y0, x1, y1 = self.kotak
        Td, Tb = float(self.depan.max()) + 2, float(self.belakang.max()) + 2
        lo = np.array([x0 - self.cx, self.y0 + self.yl - y1, self.z0 - Tb])
        hi = np.array([x1 - self.cx, self.y0 + self.yl - y0, self.z0 + Td])

        def F(x, y, z, s):
            kol = (x[:, :, 0] + self.cx + 4).astype(np.float32)
            bar = (self.yl - (y[:, :, 0] - self.y0) + 4).astype(np.float32)
            ambil = lambda peta, luar: cv2.remap(peta, kol, bar, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                                 borderValue=luar)
            td = np.maximum(ambil(self.depan, 0.0), 0.8 * s)[:, :, None]
            tb = np.maximum(ambil(self.belakang, 0.0), 0.8 * s)[:, :, None]
            dz = z - self.z0
            return np.minimum(np.minimum(td - dz, tb + dz), ambil(self.sdf, -10.0)[:, :, None])

        return _volume(lo, hi, res, F)


def _rangka(d, U, tinggi_kepala, z_kepala, anatomi=None):
    """Posisi sendi (meter belum diskalakan) dan ruas-ruas badan."""
    L, rx, ry, kaki = (d[k] * U for k in ("panjang", "lebar", "tinggi", "kaki"))
    r0, r1, rt, re = (d[k] * U for k in ("r0", "r1", "telapak", "ekor"))
    yt = kaki + 0.65 * ry
    V = lambda x, y, z: np.array([x, y, z], float)
    dagu = yt + 0.25 * ry
    kepala = V(0, dagu + 0.45 * tinggi_kepala, z_kepala)

    sendi, ujung, ruas, tulang = {}, {}, [], []

    def rantai(nama, titik, jari):
        for i in range(len(titik) - 1):
            sendi[f"{nama}{i}"], ujung[f"{nama}{i}"] = titik[i], titik[i + 1]
            tulang.append((f"{nama}{i}", titik[i], titik[i + 1], jari[i], jari[i + 1]))
        q, r = _lentur(titik, jari)                  # tulang tetap lurus, kulitnya melengkung halus
        for i in range(len(q) - 1):
            ruas.append((q[i], q[i + 1], r[i], r[i + 1], 1.0, nama))

    # badan: penampang lonjong (sedikit lebih lebar daripada tinggi)
    pipih = ry / rx
    z = lambda f: f * L
    for milik, za, zb, ra, rb in (("akar", -0.5 + ry / L, -0.1, ry * 1.02, ry * 0.93),
                                  ("punggung0", -0.1, 0.12, ry * 0.93, ry * 0.95),
                                  ("punggung1", 0.12, 0.5 - ry / L, ry * 0.95, ry * 1.03)):
        ruas.append((V(0, yt, z(za)), V(0, yt, z(zb)), ra, rb, pipih, "badan"))
        tulang.append((milik, V(0, yt, z(za)), V(0, yt, z(zb)), ra, rb))
    sendi["akar"], ujung["akar"] = V(0, yt, z(-0.2)), V(0, yt, z(-0.1))
    sendi["punggung0"], ujung["punggung0"] = V(0, yt, z(-0.1)), V(0, yt, z(0.15))
    sendi["punggung1"], ujung["punggung1"] = V(0, yt, z(0.15)), V(0, yt, z(0.34))

    leher = [V(0, yt + 0.15 * ry, z(0.5) - 0.9 * ry), V(0, dagu + 0.06 * U, (z(0.5) - 0.5 * ry + z_kepala) / 2),
             kepala]
    jari_leher = [0.85 * ry, 0.7 * ry, 0.55 * ry]
    if anatomi is not None:                          # leher masuk ke pangkal tengkorak, tenggorokan landai
        pusat, h = anatomi
        kepala = pusat + [0.0, -0.1 * h, -0.13 * h]
        leher = [leher[0], (leher[0] + kepala) / 2 + [0.0, 0.0, -0.02 * h], kepala]
        jari_leher = [0.85 * ry, 0.33 * h, 0.29 * h]
    rantai("leher", leher, jari_leher)

    for nama, zk, geser in (("depan", z(0.5) - 0.8 * ry, (0.0, 0.0)), ("blk", z(-0.5) + 0.8 * ry, (0.11 * U, -0.07 * U))):
        for ak, sisi in (("A", 1), ("B", -1)):
            x = sisi * rx * 0.64
            titik = [V(x * 0.9, yt - 0.15 * ry, zk), V(x, kaki * 0.62, zk + geser[0]),
                     V(x, kaki * 0.24, zk + geser[1]), V(x, rt * 0.8, zk + 0.35 * rt)]
            rantai(f"kaki_{nama}{ak}", titik, [r0 if nama == "depan" else r0 * 1.35, (r0 + r1) / 2, r1, r1])
            tapak = (V(x, rt * 0.82, zk + 0.2 * rt), V(x, rt * 0.82, zk + 1.0 * rt), rt * 0.82, rt * 0.82)
            ruas.append((*tapak, 0.85, f"kaki_{nama}{ak}"))
            tulang.append((f"kaki_{nama}{ak}2", *tapak))

    zb = z(-0.5)
    jalur = {"naik": [(0.1, 0.22), (0.2, -0.28), (0.52, -0.46), (0.9, -0.34)],
             "turun": [(0.1, 0.2), (-0.12, -0.18), (-0.42, -0.28), (-0.68, -0.34)],
             "tegak": [(0.05, 0.22), (0.35, -0.3), (0.8, -0.3), (1.15, -0.02)]}[d["bentuk_ekor"]]
    titik = [V(0, max(yt + h * U, 1.3 * re), zb + w * U) for h, w in jalur]
    rantai("ekor", titik, [re * 1.08, re, re * 0.9, re * 0.68])
    return sendi, ujung, ruas, tulang


# ---------------------------------------------------------------- kulit (bobot sendi)
def _bobot(v, tulang, nomor, lunak):
    J = max(nomor.values()) + 1
    jarak = np.full((len(v), J), 1e9)
    for milik, a, b, ra, rb in tulang:
        ab = b - a
        t = np.clip((v - a) @ ab / max(float(ab @ ab), 1e-9), 0, 1)
        d = np.linalg.norm(v - a - t[:, None] * ab, axis=1) - (ra + (rb - ra) * t)
        if abs(a[0]) > 1:                    # kaki kanan tidak boleh menarik kulit sisi kiri
            d = np.where(v[:, 0] * a[0] < 0, 1e9, d)
        j = nomor[milik]
        jarak[:, j] = np.minimum(jarak[:, j], d)
    idx = np.argsort(jarak, axis=1)[:, :4]
    d = np.take_along_axis(jarak, idx, 1)
    w = np.exp(-(d - d[:, :1]) / lunak)
    w[w < 0.02] = 0
    w /= w.sum(1, keepdims=True)
    return idx.astype(np.uint8), w.astype(np.float32)


# ---------------------------------------------------------------- tekstur
def _warna(rgb, mask):
    s = rgb[mask].astype(float)
    if not len(s):
        return np.array([160.0, 150, 140])
    lum = s.sum(1)
    pilih = s[(lum >= np.percentile(lum, 35)) & (lum <= np.percentile(lum, 92))]
    return np.median(pilih if len(pilih) else s, axis=0)


def _petak_bulu(rgb, daerah, warna, T, sisi_petak):
    """Lembar bulu: corak diambil dari dada pada foto, disusun cermin-berulang."""
    d = ndimage.distance_transform_edt(np.pad(daerah, 1))[1:-1, 1:-1]
    y, x = np.unravel_index(np.argmax(d), d.shape)
    r = int(min(d[y, x] / 1.42, sisi_petak / 2))
    lembar = np.full((T, T, 3), warna, np.float32)
    if r >= 6:
        petak = rgb[y - r:y + r, x - r:x + r].astype(np.float32)
        corak = petak - cv2.GaussianBlur(petak, (0, 0), r * 0.35)
        # bulu polos dibiarkan halus; hanya corak yang tegas (belang, totol) yang diteruskan
        kuat = float(np.clip((corak.std() - 8) / 30, 0.15, 0.85))
        n = max(32, int(sisi_petak))
        corak = cv2.resize(corak, (n, n), interpolation=cv2.INTER_LINEAR)
        blok = np.concatenate([corak, corak[:, ::-1]], axis=1)
        blok = np.concatenate([blok, blok[::-1]], axis=0)
        ulang = T // blok.shape[0] + 1
        lembar += kuat * np.tile(blok, (ulang, ulang, 1))[:T, :T]
    rng = np.random.default_rng(3)
    for sx, sy, kuat in ((0.8, 4.5, 0.055), (3.0, 9.0, 0.03)):          # serat halus + gumpalan bulu
        serat = cv2.GaussianBlur(rng.standard_normal((T, T)).astype(np.float32), (0, 0), sx, sigmaY=sy)
        lembar *= 1 + (serat / max(float(serat.std()), 1e-6) * kuat)[..., None]
    return np.clip(lembar, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- bulu
def _bulu_bagian(v, idx, nama, tulang):
    """Panjang (kelipatan U) dan arah bulu badan, kaki, leher, dan ekor."""
    panjang = np.zeros(len(v))
    arah = np.tile([0.0, -0.45, -1.0], (len(v), 1))              # badan: ke belakang dan turun
    utama = np.array(nama)[idx[:, 0]]
    sumbu = {t[0]: (t[2] - t[1]) / max(float(np.linalg.norm(t[2] - t[1])), 1e-9) for t in tulang}
    for nm in nama:
        m = utama == nm
        if nm.startswith("ekor"):
            panjang[m], arah[m] = 0.11, sumbu[nm]
        elif nm.startswith("kaki"):
            ujung_kaki = nm.endswith("2")
            panjang[m], arah[m] = 0.03 if ujung_kaki else 0.055, (0.0, -1.0, 0.25 if ujung_kaki else -0.25)
        elif nm.startswith("leher"):
            panjang[m], arah[m] = 0.085, (0.0, -1.0, -0.4)
        else:
            panjang[m] = 0.07
    return panjang, arah


def _bulu_badan(v, q, uv, idx, bobot, nk, nama, tulang, kepala, mask_k, U, letak):
    """Panjang dan arah bulu per bagian tubuh, lalu tanam helainya."""
    tri = mesher.segitigakan(v, q)
    cocok = q[np.repeat(np.arange(len(q)), 2)][:, None, :] == tri[:, :, None]
    uv_tri = uv[np.repeat(np.arange(len(q)), 2)[:, None], cocok.argmax(axis=2)]
    normal = mesher.normal_verteks(v, tri)

    panjang, arah = _bulu_bagian(v, idx, nama, tulang)

    # kepala: wajah dari foto dibiarkan bersih, pipi dan belakang kepala berbulu
    baris = np.flatnonzero(mask_k.any(axis=1))
    atas, bawah = float(baris.min()), float(baris.max())
    h = v[:nk]
    kx = h[:, 0]
    kb = letak["y_leher"] - (h[:, 1] - letak["dagu_y"])             # baris pada foto kepala
    tengah, tinggi = atas + 0.62 * (bawah - atas), 0.3 * (bawah - atas)
    jarak = np.hypot(kx / (0.34 * U), (kb - tengah) / tinggi)
    depan = h[:, 2] > letak["z"]
    pl = np.full(nk, 0.06)
    pl[depan] = 0.03 * np.clip((jarak[depan] - 1) / 0.5, 0, 1)
    pl[kb > atas + 0.86 * (bawah - atas)] = 0.05                    # rumbai dagu menutup sambungan leher
    pl[kb < atas + 0.2 * (bawah - atas)] *= 0.4                      # ujung telinga tetap tipis
    panjang[:nk] = pl
    hidung = np.array([0.0, letak["dagu_y"] + letak["y_leher"] - tengah, letak["z"] + 0.7 * U])
    arah[:nk] = h - hidung                                           # menyebar dari hidung
    return bulu.helai(v, tri, normal, uv_tri, panjang * U, arah, idx, bobot, 30000, 0.017 * U)


# ---------------------------------------------------------------- alur
def _anyam_foto(rgba, mask, kepala, leher, kx0, ky0, kx1, ky1, p, lapor):
    """Kepala dibentuk dari garis luar foto (binatang selain kucing, atau bila mata tidak terbaca)."""
    import alur
    H, W = mask.shape
    sk = LEBAR_KEPALA / (kx1 - kx0)
    Wk, Hk = LEBAR_KEPALA, max(8, int(round((ky1 - ky0) * sk)))
    rgb = mesher.rembes(rgba)
    rgb_k = cv2.resize(rgb[ky0:ky1, kx0:kx1], (Wk, Hk), interpolation=cv2.INTER_AREA if sk < 1 else cv2.INTER_CUBIC)
    mask_k = cv2.resize(kepala[ky0:ky1, kx0:kx1].astype(np.uint8) * 255, (Wk, Hk)) > 127

    d = _proporsi(p)
    U = float(LEBAR_KEPALA)
    y_leher = float(np.clip((leher - ky0) * sk, 0, Hk))          # baris leher pada potongan kepala
    cx = float(np.nonzero(mask_k)[1].mean())
    z_kepala = 0.5 * d["panjang"] * U + 0.02 * U
    sendi, ujung, ruas, tulang = _rangka(d, U, y_leher, z_kepala)
    dagu_y = sendi["akar"][1] + 0.25 * d["tinggi"] * U           # tinggi garis leher di model
    bentuk_kepala = _Kepala(mask_k, cx, y_leher, dagu_y, z_kepala)
    bentuk_tubuh = _Tubuh(ruas, 0.07 * U)

    target = int(np.clip(p["poligon"], 2000, 50000))
    if p["topologi"] == "tri":
        target //= 2
    lapor("Membentuk kepala dari foto...", 30)
    v1, q1 = mesher.bangun_mesh(bentuk_kepala, max(int(target * 0.45), 600), 3)
    lapor("Membentuk badan, kaki, dan ekor...", 55)
    v2, q2 = mesher.bangun_mesh(bentuk_tubuh, max(int(target * 0.55), 900), 3)
    v = np.concatenate([v1, v2])
    q = np.concatenate([q1, q2 + len(v1)])
    ini_kepala = np.arange(len(q)) < len(q1)

    # ---------------- tekstur: petak 0 = foto kepala, petak 1 = bulu
    lapor("Melukis wajah dan bulu...", 72)
    T = 1024
    sudut = v[q]
    pusat = sudut.mean(1)
    n = np.cross(sudut[:, 2] - sudut[:, 0], sudut[:, 3] - sudut[:, 1])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

    dalam = ndimage.distance_transform_edt(np.pad(mask_k, 1))[1:-1, 1:-1]
    cincin = mask_k & (dalam > 0.02 * Wk) & (dalam < 0.11 * Wk)
    cincin[:int(0.4 * Hk)] = False                                # hindari telinga
    warna_kepala = _warna(rgb_k, cincin)

    yy, xx = np.mgrid[0:H, 0:W]
    badan = mask & (yy > leher + 0.06 * H)
    lebar, tengah = _lebar_tengah(mask)
    badan &= np.abs(xx - tengah[leher]) < 0.55 * lebar[leher]     # dada saja, tanpa ekor
    inti = cv2.erode(badan.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    warna_badan = 0.4 * _warna(rgb, inti if inti.sum() > 50 else mask) + 0.6 * warna_kepala

    # tepi kepala dilebur ke warna bulu, sehingga sambungan depan-belakang tidak terlihat
    # pipi dilebur lebih lebar (kumis tidak melar ke samping), telinga hanya tipis (merah mudanya tetap)
    lebar_lebur = Wk * np.interp(np.arange(Hk) / Hk, [0.3, 0.55], [0.035, 0.12])[:, None]
    a = np.clip((dalam - 0.008 * Wk) / lebar_lebur, 0, 1)[..., None]
    foto = np.clip(rgb_k * a + warna_kepala * (1 - a), 0, 255).astype(np.uint8)
    foto = cv2.resize(foto, (T, T), interpolation=cv2.INTER_CUBIC)

    petak_bulu = 0.35 * LEBAR_KEPALA / sk
    lembar = np.concatenate(
        [_petak_bulu(rgb, inti, warna_kepala, T, petak_bulu)[:, :T // 2],
         _petak_bulu(rgb, inti, warna_badan, T, petak_bulu)[:, T // 2:]], axis=1)

    petak = np.ones(len(q), int)
    kol = sudut[..., 0] + cx
    bar = y_leher - (sudut[..., 1] - dagu_y)
    wajah = ini_kepala & (n[:, 2] > -0.05) & (pusat[:, 2] > z_kepala - 0.04 * U)
    petak[wajah] = 0

    uv = np.zeros((len(q), 4, 2))
    lo, rentang = v.min(0), float(max(np.ptp(v, axis=0)))
    utama = np.abs(n).argmax(1)
    for sumbu, (i, j) in enumerate(((2, 1), (0, 2), (0, 1))):
        for kpl in (True, False):
            m = (utama == sumbu) & (ini_kepala == kpl) & ~wajah
            a_ = (sudut[m][..., i] - lo[i]) / rentang
            b_ = (sudut[m][..., j] - lo[j]) / rentang
            uv[m, :, 0] = (0.01 if kpl else 0.51) + 0.48 * a_
            uv[m, :, 1] = 0.01 + 0.98 * b_
    uv[wajah] = np.stack([np.clip(kol[wajah] / Wk, 0, 1), np.clip(bar[wajah] / Hk, 0, 1)], -1)
    atlas = np.concatenate([foto, lembar], axis=1)
    uv[..., 0] = (uv[..., 0] + petak[:, None]) / 2

    # ---------------- rangka dan bobot
    lapor("Memasang rangka...", 78)
    nama, induk, _, rantai = alur._susun_rantai("kaki4", p, {})
    nomor = {nm: i for i, nm in enumerate(nama)}
    pos = np.array([sendi[nm] for nm in nama])
    ujung3 = np.array([ujung[nm] for nm in nama])
    ujung3[0] = pos[0] + [0, 1, 0]
    idx, bobot = _bobot(v, tulang, nomor, 0.05 * U)
    nk = len(v1)                                                  # seluruh kepala ikut sendi leher teratas
    idx[:nk] = 0
    idx[:nk, 0] = nomor["leher1"]
    bobot[:nk] = 0
    bobot[:nk, 0] = 1

    # ---------------- bulu 3D
    bahan = (p.get("kira") or {}).get("bahan") or dict(pola="bulu", ukuran=0.012, kuat=0.8)
    rambut = None
    if bahan["pola"] == "bulu" and p.get("bulu", True):
        lapor("Menumbuhkan bulu...", 80)
        rambut = _bulu_badan(v, q, uv, idx, bobot, nk, nama, tulang, bentuk_kepala, mask_k, U,
                             dict(y_leher=y_leher, cx=cx, dagu_y=dagu_y, z=z_kepala))

    return dict(v=v, q=q, uv=uv, petak=petak, atlas=atlas, idx=idx, bobot=bobot, sendi=sendi, ujung=ujung,
                nama=nama, induk=induk, rantai=rantai, rambut=rambut, wajah=wajah, bahan=bahan, T=T, bagian=2)


def _anyam_kucing(rgba, topeng, mata, p, lapor):
    """Kucing: kepala anatomis (moncong, mata, telinga, dagu) menyatu dengan leher dan badan."""
    import alur

    lapor("Membentuk kepala kucing...", 20)
    rgb = mesher.rembes(rgba)
    ukuran = kepala_kucing.ukur(rgb, topeng, mata)
    d = _proporsi(p)
    U = float(LEBAR_KEPALA)
    L, ry, kaki = d["panjang"] * U, d["tinggi"] * U, d["kaki"] * U
    k = kepala_kucing.Kepala(ukuran, 1.0, (0, 0, 0))
    k.h = U / (2.04 * k.a)
    k.pusat = np.array([0.0, kaki + 1.65 * ry + 0.25 * k.h, 0.5 * L + 0.04 * k.h])
    sendi, ujung, ruas, tulang = _rangka(d, U, 0.0, k.pusat[2], anatomi=(k.pusat, k.h))
    tubuh = _Tubuh(ruas, 0.07 * U)

    target = int(np.clip(p["poligon"], 2000, 50000))
    if p["topologi"] == "tri":
        target //= 2
    lapor("Menyatukan kepala, leher, dan badan...", 40)
    v, q = mesher.bangun_mesh(_Utuh(tubuh, k), target, 2)

    lapor("Melukis wajah, mata, dan telinga...", 65)
    T = 1024
    tri = mesher.segitigakan(v, q)
    normal = mesher.normal_verteks(v, tri)
    pusat = v[q].mean(1)
    ini_kepala = k.isi(*pusat.T) >= tubuh.nilai(pusat)

    mask = rgba[..., 3] > 127
    yy = np.arange(mask.shape[0])[:, None]
    warna_kepala = _warna(rgb, topeng & (yy > ukuran["hidung"] - 0.2 * ukuran["d"]))
    dada = cv2.erode((mask & (yy > ukuran["dagu"] + 0.3 * ukuran["d"])).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if dada.sum() < 200:
        dada = topeng
    warna_badan = 0.4 * _warna(rgb, dada) + 0.6 * warna_kepala
    dekat_badan = lambda P: np.clip(1 + tubuh.nilai(P * k.h + k.pusat) / (0.14 * k.h), 0, 1)
    foto, uv_kepala = kepala_kucing.lukis(k, v, q[ini_kepala], normal, rgb, topeng, warna_kepala, warna_badan,
                                          dekat_badan, T)

    lembar = _petak_bulu(rgb, dada, warna_badan, T, 0.35 * LEBAR_KEPALA)
    lembar[:16, T // 2 - 7:T // 2 + 7] = 255                      # bercak putih untuk warna kumis
    uv = np.zeros((len(q), 4, 2))
    sudut = v[q]
    n = np.cross(sudut[:, 2] - sudut[:, 0], sudut[:, 3] - sudut[:, 1])
    lo, rentang = v.min(0), float(max(np.ptp(v, axis=0)))
    utama = np.abs(n).argmax(1)
    for sumbu, (i, j) in enumerate(((2, 1), (0, 2), (0, 1))):
        m = (utama == sumbu) & ~ini_kepala
        uv[m, :, 0] = 0.01 + 0.47 * (sudut[m][..., i] - lo[i]) / rentang + 0.5 * (sumbu == 1)
        uv[m, :, 1] = 0.01 + 0.98 * (sudut[m][..., j] - lo[j]) / rentang
    uv[ini_kepala] = uv_kepala
    petak = (~ini_kepala).astype(int)
    atlas = np.concatenate([foto, lembar], axis=1)
    uv[..., 0] = (uv[..., 0] + petak[:, None]) / 2
    wajah = ini_kepala & (n[:, 2] > 0.3 * np.linalg.norm(n, axis=1))

    lapor("Memasang rangka...", 76)
    nama, induk, _, rantai = alur._susun_rantai("kaki4", p, {})
    nomor = {nm: i for i, nm in enumerate(nama)}
    idx, bobot = _bobot(v, tulang, nomor, 0.05 * U)
    # porsi kepala mengikuti sendi leher teratas, melebur halus di leher
    porsi = np.clip(0.5 + (k.isi(*v.T) - tubuh.nilai(v)) / (0.14 * k.h), 0, 1)
    W = np.zeros((len(v), len(nama)))
    np.put_along_axis(W, idx.astype(int), bobot.astype(float), axis=1)
    W *= (1 - porsi)[:, None]
    W[:, nomor["leher1"]] += porsi
    idx = np.argsort(-W, axis=1)[:, :4]
    bobot = np.take_along_axis(W, idx, 1)
    bobot = (bobot / bobot.sum(1, keepdims=True)).astype(np.float32)
    idx = np.where(bobot > 0, idx, 0).astype(np.uint8)

    bahan = (p.get("kira") or {}).get("bahan") or dict(pola="bulu", ukuran=0.012, kuat=0.8)
    rambut = None
    if bahan["pola"] == "bulu" and p.get("bulu", True):
        lapor("Menumbuhkan bulu dan kumis...", 80)
        rambut = _bulu_kucing(k, v, q, uv, idx, bobot, porsi, nama, tulang, U)
        titik, muka = k.kumis()
        n_k = len(titik)
        leher = np.zeros((n_k, 4), np.uint8)
        leher[:, 0] = nomor["leher1"]
        satu = np.zeros((n_k, 4), np.float32)
        satu[:, 0] = 1
        tambah = dict(v=titik, muka=muka + len(rambut["v"]), normal=np.tile([0.0, 0.6, 0.8], (n_k, 1)),
                      uv=np.tile([0.75, 6 / T], (n_k, 1)), warna=np.ones((n_k, 3)), idx=leher, bobot=satu)
        for nm, isi_baru in tambah.items():
            rambut[nm] = np.concatenate([rambut[nm], isi_baru])

    return dict(v=v, q=q, uv=uv, petak=petak, atlas=atlas, idx=idx, bobot=bobot, sendi=sendi, ujung=ujung,
                nama=nama, induk=induk, rantai=rantai, rambut=rambut, wajah=wajah, bahan=bahan, T=T, bagian=1)


def _bulu_kucing(k, v, q, uv, idx, bobot, porsi, nama, tulang, U):
    tri = mesher.segitigakan(v, q)
    asal = np.repeat(np.arange(len(q)), 2)
    cocok = q[asal][:, None, :] == tri[:, :, None]
    uv_tri = uv[asal[:, None], cocok.argmax(axis=2)]
    normal = mesher.normal_verteks(v, tri)
    panjang, arah = _bulu_bagian(v, idx, nama, tulang)
    panjang *= U
    p_kepala, a_kepala = k.bulu(v)
    ikut = np.clip(porsi * 2 - 0.5, 0, 1)                          # di leher panjangnya beralih perlahan
    panjang = panjang * (1 - ikut) + p_kepala * ikut
    arah[porsi > 0.5] = a_kepala[porsi > 0.5]
    return bulu.helai(v, tri, normal, uv_tri, panjang, arah, idx, bobot, 36000, 0.015 * U)


def bangun(tampilan, p, lapor=lambda teks, persen: None):
    rgba = mesher.rapatkan(tampilan["depan"])[0]
    mask = rgba[..., 3] > 127
    H, W = mask.shape
    lapor("Mengenali kepala...", 10)
    w = wajah_tegak(rgba)
    asal_foto = rgba
    asli = titik_editor(rgba, p)["titik"]
    titik = p.get("titik") or asli
    digeser = max(abs(titik[n][1] - asli[n][1]) for n in asli) > 0.01
    if w:                                              # mata ditemukan: foto ditegakkan, kaki disingkirkan
        rgba, kepala, leher, M = w
        if digeser:                                    # garis leher pilihan pengguna
            u = np.array([[titik[n][0] * W, titik[n][1] * H] for n in ("leher_kiri", "leher_kanan")])
            leher = int((u @ M[:, :2].T + M[:, 2])[:, 1].mean())
        mask = rgba[..., 3] > 127
        H, W = mask.shape
        leher = int(np.clip(leher, 0.1 * H, H - 2))
        if digeser:
            kepala = kepala | (mask & (np.arange(H)[:, None] <= leher) & (kepala.any(0))[None, :])
            kepala[leher + 1:] = False
        ys, xs = np.nonzero(kepala)
        kx0, ky0, kx1, ky1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    else:
        leher = int(np.clip(np.mean([titik["leher_kiri"][1], titik["leher_kanan"][1]]) * H, 0.2 * H, 0.85 * H))
        kepala, (kx0, ky0, kx1, ky1) = _potong_kepala(rgba, leher)

    mata = cari_mata(asal_foto) if w else None
    if p.get("jenis_id") == "OBJ-044" and mata is not None:
        a = _anyam_kucing(rgba, kepala, mata @ M[:, :2].T + M[:, 2], p, lapor)
    else:
        a = _anyam_foto(rgba, mask, kepala, leher, kx0, ky0, kx1, ky1, p, lapor)
    v, q, uv, petak, atlas, idx, bobot = (a[k] for k in ("v", "q", "uv", "petak", "atlas", "idx", "bobot"))
    sendi, ujung, nama, induk, rantai = (a[k] for k in ("sendi", "ujung", "nama", "induk", "rantai"))
    rambut, wajah, bahan, T = a["rambut"], a["wajah"], a["bahan"], a["T"]

    pos = np.array([sendi[nm] for nm in nama])
    ujung3 = np.array([ujung[nm] for nm in nama])
    ujung3[0] = pos[0] + [0, 1, 0]

    # ---------------- satuan akhir: meter, alas di y = 0
    skala = float(p["tinggi_cm"]) / 100 / np.ptp(v[:, 1])
    geser = (v.max(0) + v.min(0)) / 2
    geser[1] = v[:, 1].min()
    v, pos, ujung3 = ((x - geser) * skala for x in (v, pos, ujung3))
    if rambut:
        rambut["v"] = (rambut["v"] - geser) * skala

    tri = mesher.segitigakan(v, q)
    if p["topologi"] == "tri":
        asal = np.repeat(np.arange(len(q)), 2)
        muka = tri
        cocok = q[asal][:, None, :] == tri[:, :, None]
        uv_muka, sisi_muka = uv[asal[:, None], cocok.argmax(axis=2)], petak[asal]
    else:
        muka, uv_muka, sisi_muka = q, uv, petak

    rig = None
    if p.get("gerak", True):
        lapor("Membuat gerakan...", 82)
        k = gerak.Kerangka(nama, induk, pos, ujung3, rantai, v, idx, bobot, (0, 0, 1))
        klip = gerak.klip_hewan(k, "kaki4", [g for g in (p.get("gerakan") or []) if g in gerak.G])
        rig = dict(nama=nama, induk=induk, pos=pos, idx=idx, bobot=bobot, klip=klip, properti={})

    sisi_tepi = np.sort(np.stack([muka, np.roll(muka, -1, axis=1)], -1).reshape(-1, 2), axis=1)
    tepi, pakai = np.unique(sisi_tepi, axis=0, return_counts=True)
    normal_datar = np.zeros((T, 2 * T, 3), np.uint8)
    normal_datar[:] = (128, 128, 255)
    dx, dy = perkiraan.normal_bahan(perkiraan.corak(bahan["pola"], T, T, max(bahan["ukuran"] * T, 24 if rambut else 0)),
                                   bahan["kuat"])
    normal_datar[:, T:] = perkiraan.gabung_normal(normal_datar[:, T:], dx, dy)
    return dict(
        v=v, muka=muka, uv=uv_muka, sisi=sisi_muka, normal=mesher.normal_verteks(v, tri), atlas=atlas,
        peta_normal=normal_datar, tepi=tepi, param=p, rig=rig, helai=rambut,
        statistik=dict(
            polygon=len(muka), jenis="triangle" if p["topologi"] == "tri" else "quad",
            verteks=len(v), segitiga_glb=len(muka) if p["topologi"] == "tri" else 2 * len(muka),
            tertutup_rapat=bool((pakai == 2).all()), helai=0 if rambut is None else rambut["jumlah"],
            ukuran_cm=[round(float(a) * 100, 1) for a in np.ptp(v, axis=0)],
            tampilan=["depan"], bagian=a["bagian"], tulang=0 if rig is None else len(rig["nama"]),
            gerakan=0 if rig is None else len(rig["klip"]) - 1, siluet=None, miring=[],
            cetakan=dict(jenis="hewan", terfoto=round(100 * float(wajah.mean())))))
