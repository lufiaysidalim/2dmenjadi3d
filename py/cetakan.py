"""Cetakan 3D untuk foto serong (3/4): mobil dan benda berbentuk kotak.

Foto serong tidak bisa "digembungkan" seperti foto lurus: hasilnya gumpalan. Di sini
bentuknya sudah diketahui (badan mobil + 4 roda, atau kotak); yang dicari hanya sudut
kamera dan ukurannya, lalu foto ditempelkan ke cetakan itu. Tanpa AI:

  1. ratusan sudut kamera dicoba, siluet cetakan dibandingkan dengan siluet foto;
  2. sudut dan ukuran disetel halus (optimisasi);
  3. titik yang digeser pengguna dipakai sebagai acuan pasti;
  4. foto diproyeksikan ke permukaan; sisi seberang memakai cerminannya.

Sumbu lokal: X ke depan objek, Y ke atas, Z ke kanan objek.
"""

import hashlib
import math

import cv2
import numpy as np
from scipy.optimize import least_squares, minimize

import gerak
import mekanik
import mesher

# ---------------------------------------------------------------- bentuk mobil
# satuan: panjang mobil = 1. u = posisi dari hidung (0) ke ekor (1)
DASAR_MOBIL = dict(W=0.41, H=0.385, c=0.058, r=0.080, df=0.175, dr=0.805, nose=0.195, hood=0.232,
                   cowl_u=0.265, cowl_h=0.258, wt_u=0.405, re_u=0.915, rb_u=0.975, rb_h=0.265, t=0.82)
JENIS_MOBIL = {
    "suv": dict(W=0.385, nose=0.218, hood=0.248, cowl_u=0.248, cowl_h=0.268, wt_u=0.405, r=0.083),
    "mpv": dict(H=0.385, cowl_u=0.21, wt_u=0.37, nose=0.2, hood=0.232, cowl_h=0.258),
    "hatchback": dict(H=0.36, c=0.045, re_u=0.86, rb_u=0.97, r=0.075),
    "sedan": dict(H=0.315, c=0.042, r=0.072, cowl_u=0.29, wt_u=0.43, re_u=0.68, rb_u=0.825, rb_h=0.232,
                  cowl_h=0.225, nose=0.165, hood=0.2),
    "pikap": dict(H=0.36, cowl_u=0.245, wt_u=0.37, re_u=0.565, rb_u=0.59, rb_h=0.232, cowl_h=0.245),
    "van": dict(H=0.43, W=0.40, cowl_u=0.09, wt_u=0.19, re_u=0.965, rb_u=0.99, nose=0.19, hood=0.22,
                df=0.17, cowl_h=0.245),
    "truk": dict(H=0.46, W=0.36, c=0.09, r=0.085, cowl_u=0.02, wt_u=0.055, re_u=0.985, rb_u=0.995,
                 nose=0.21, hood=0.235, cowl_h=0.25, df=0.16, dr=0.8, t=0.96),
}
LEBAR_RODA = 0.078
# parameter yang boleh disetel, beserta simpangan wajarnya
SETEL_MOBIL = dict(W=0.018, H=0.04, c=0.012, r=0.010, df=0.022, dr=0.028, nose=0.03, hood=0.025,
                   cowl_u=0.025, cowl_h=0.02, wt_u=0.04, re_u=0.04, rb_h=0.03, t=0.05)
SETEL_KOTAK = dict(H=1.0, D=1.0)


def _par_mobil(jenis):
    return dict(DASAR_MOBIL, **JENIS_MOBIL.get(jenis, {}))


def _rapikan_par(p):
    """Jaga agar urutan bagian mobil tetap masuk akal selama optimisasi."""
    p = dict(p)
    p["cowl_u"] = float(np.clip(p["cowl_u"], 0.005, 0.4))
    p["wt_u"] = max(p["wt_u"], p["cowl_u"] + 0.02)
    p["re_u"] = float(np.clip(p["re_u"], p["wt_u"] + 0.08, 0.99))
    p["rb_u"] = max(p["rb_u"], p["re_u"] + 0.004)
    p["cowl_h"] = min(p["cowl_h"], p["H"] - 0.06)
    p["hood"] = min(p["hood"], p["cowl_h"] - 0.008)
    p["nose"] = min(p["nose"], p["hood"] - 0.008)
    return p


def _atas(p, u):
    xs = [0.0, 0.018, 0.065, p["cowl_u"], p["wt_u"], (p["wt_u"] + p["re_u"]) / 2, p["re_u"], p["rb_u"], 1.0]
    ys = [p["nose"] - 0.045, p["nose"], p["hood"], p["cowl_h"], p["H"] - 0.008, p["H"] + 0.004,
          p["H"] - 0.012, p["rb_h"], p["rb_h"] - 0.045]
    xs = np.maximum.accumulate(np.array(xs) + np.arange(9) * 1e-4)
    return np.interp(u, xs, ys)


def _bawah(p, u):
    return np.interp(u, [0.0, 0.05, 0.95, 1.0], [p["c"] + 0.035, p["c"], p["c"], p["c"] + 0.05])


def _setengah_lebar(p, u, y):
    if isinstance(u, float) and isinstance(y, float):          # jalur cepat untuk satu titik
        jepit = lambda a: 0.0 if a < 0 else 1.0 if a > 1 else a
        denah = 1 - 0.17 * jepit((0.17 - u) / 0.17) ** 2 - 0.11 * jepit((u - 0.88) / 0.12) ** 2
        naik = jepit((y - p["cowl_h"]) / max(p["H"] - p["cowl_h"], 0.02))
        return p["W"] / 2 * denah * (1 - (1 - p["t"]) * naik) * (1 - 0.05 * jepit((p["c"] + 0.05 - y) / 0.05))
    denah = (1 - 0.17 * np.clip((0.17 - u) / 0.17, 0, 1) ** 2
             - 0.11 * np.clip((u - 0.88) / 0.12, 0, 1) ** 2)
    naik = np.clip((y - p["cowl_h"]) / max(p["H"] - p["cowl_h"], 0.02), 0, 1)
    bawah = 1 - 0.05 * np.clip((p["c"] + 0.05 - y) / 0.05, 0, 1)
    return p["W"] / 2 * denah * (1 - (1 - p["t"]) * naik) * bawah


def _sumbu_roda(p):
    return [(0.5 - p["df"], "roda1"), (0.5 - p["dr"], "roda2")]


def _lingkaran(X, y, z, r, n=16):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[X + r * np.cos(a), y + r * np.sin(a), np.full(n, z)]


class Mobil:
    ke_app = np.array([[-1.0, 0, 0], [0, 1, 0], [0, 0, -1]])      # hidung ke arah -x
    setel = SETEL_MOBIL

    def __init__(self, jenis):
        self.awal = _par_mobil(jenis)

    rapikan = staticmethod(_rapikan_par)

    def tengah(self, p):
        return np.array([0.0, p["H"] / 2, 0.0])

    def gugus(self, p):
        """Potongan cembung kasar untuk menggambar siluet dengan cepat."""
        u = np.r_[0.0, 0.018, 0.04, 0.065, np.linspace(0.1, 0.95, 18), p["cowl_u"], p["wt_u"],
                  p["re_u"], p["rb_u"], 1.0]
        u = np.unique(np.round(u, 4))
        yb, yt = _bawah(p, u), _atas(p, u)
        sabuk = np.clip(p["cowl_h"], yb, yt)
        cincin = []
        for k in range(len(u)):
            titik = []
            for y in (yb[k], sabuk[k], yt[k]):
                z = _setengah_lebar(p, u[k], y)
                titik += [(0.5 - u[k], y, z), (0.5 - u[k], y, -z)]
            cincin.append(titik)
        hasil = [np.array(cincin[k] + cincin[k + 1]) for k in range(len(u) - 1)]
        r = p["r"]
        for X, _ in _sumbu_roda(p):
            for s in (1, -1):
                z = s * (p["W"] / 2 + 0.006)
                hasil.append(np.r_[_lingkaran(X, r, z, r), _lingkaran(X, r, z - s * LEBAR_RODA, r)])
        return hasil

    def titik(self, p, s):
        """Titik acuan; s = +1 jika sisi kanan mobil yang menghadap kamera."""
        hw = lambda u, y: _setengah_lebar(p, float(u), float(y))
        luar = p["W"] / 2 + 0.006
        xd, xb = 0.5 - p["df"], 0.5 - p["dr"]
        h_atas = p["H"] - 0.02
        hasil = {
            "roda_depan": (xd, p["r"], s * luar),
            "roda_belakang": (xb, p["r"], s * luar),
            "roda_depan_jauh": (xd, p["r"], -s * luar),
        }
        for nama, t in (("dekat", s), ("jauh", -s)):
            hasil["kaca_bawah_" + nama] = (0.5 - p["cowl_u"], p["cowl_h"],
                                           t * hw(p["cowl_u"], p["cowl_h"]) * 0.97)
            hasil["kaca_atas_" + nama] = (0.5 - p["wt_u"], h_atas, t * hw(p["wt_u"], h_atas) * 0.97)
            hasil["lampu_depan_" + nama] = (0.452, p["nose"] - 0.012, t * hw(0.048, p["nose"]) * 0.8)
        hasil["atap_belakang"] = (0.5 - p["re_u"], h_atas, s * hw(p["re_u"], h_atas) * 0.97)
        hasil["lampu_belakang"] = (-0.49, p["rb_h"] - 0.015, s * hw(0.99, p["rb_h"]) * 0.92)
        return hasil

    def garis_tepi(self, p, s):
        """Garis yang di foto mobil hampir selalu berupa tepi tajam."""
        hw = lambda u, y: _setengah_lebar(p, float(u), float(y))
        hasil = []
        luar = s * (p["W"] / 2 + 0.006)
        for X, _ in _sumbu_roda(p):
            for r in (p["r"], p["r"] * 0.68):                     # tepi ban dan pelek
                lingkar = _lingkaran(X, p["r"], luar, r, 24)
                hasil.append(np.r_[lingkar, lingkar[:1]])
        atas = p["H"] - 0.022

        def ruas(a, b, n=10):
            return np.linspace(a, b, n)

        pojok = [(0.5 - u, y, t * hw(u, y) * 0.95) for u, y, t in
                 ((p["cowl_u"], p["cowl_h"], 1), (p["cowl_u"], p["cowl_h"], -1),
                  (p["wt_u"], atas, -1), (p["wt_u"], atas, 1))]      # bingkai kaca depan
        hasil += [ruas(pojok[k], pojok[(k + 1) % 4]) for k in range(4)]
        for y in (p["cowl_h"] + 0.004, p["H"] - 0.045):            # batas bawah dan atas kaca samping
            u = np.linspace(p["wt_u"] if y > p["cowl_h"] + 0.02 else p["cowl_u"] + 0.05, p["re_u"] - 0.04, 14)
            hasil.append(np.array([(0.5 - a, y, s * hw(a, y)) for a in u]))
        return hasil

    garis = [("roda_depan", "roda_belakang"), ("kaca_bawah_dekat", "kaca_bawah_jauh"),
             ("kaca_bawah_jauh", "kaca_atas_jauh"), ("kaca_atas_jauh", "kaca_atas_dekat"),
             ("kaca_atas_dekat", "kaca_bawah_dekat"), ("kaca_atas_dekat", "atap_belakang"),
             ("atap_belakang", "lampu_belakang"), ("lampu_depan_dekat", "lampu_depan_jauh"),
             ("lampu_depan_dekat", "kaca_bawah_dekat")]

    def petunjuk_warna(self, p, s):
        """Titik yang di foto mobil biasanya gelap (ban, kaca) dan terang (cat badan).

        Hasil: (ban, kaca, badan). Kaca dibandingkan dengan badan di dekatnya, supaya
        letak kabin ikut terkunci.
        """
        ban = [_lingkaran(X, p["r"], s * (p["W"] / 2 + 0.006), p["r"] * 0.84, 20)
               for X, _ in _sumbu_roda(p)]
        hw = lambda u, y: _setengah_lebar(p, float(u), float(y))
        kaca, badan = [], []
        naik = p["H"] - p["cowl_h"]
        for a in (0.2, 0.4, 0.6, 0.8):                            # kaca depan
            u = p["cowl_u"] + (p["wt_u"] - p["cowl_u"]) * a
            y = p["cowl_h"] + naik * a
            kaca += [(0.5 - u, y, hw(u, y) * f) for f in (-0.7, -0.35, 0.0, 0.35, 0.7)]
        for u in np.linspace(p["wt_u"] + 0.02, p["re_u"] - 0.07, 9):   # kaca samping
            for a in (0.3, 0.6):
                y = p["cowl_h"] + naik * a
                kaca.append((0.5 - u, y, s * hw(u, y)))
        for u in np.linspace(p["wt_u"] - 0.06, p["re_u"] - 0.05, 9):   # pintu
            badan.append((0.5 - u, p["cowl_h"] - 0.035, s * hw(u, p["cowl_h"] - 0.035)))
        for u in np.linspace(0.08, max(p["cowl_u"] - 0.02, 0.09), 3):  # kap mesin
            y = float(_atas(p, u)) - 0.002
            badan += [(0.5 - u, y, hw(u, y) * f) for f in (-0.6, -0.2, 0.2, 0.6)]
        for u in np.linspace(p["wt_u"] + 0.03, p["re_u"] - 0.05, 6):   # tepi atap / pilar atas
            badan.append((0.5 - u, p["H"] - 0.014, s * hw(u, p["H"] - 0.014)))
        gril = [(0.497, p["nose"] - dy, p["W"] * f) for dy in (0.045, 0.065)
                for f in (-0.2, -0.1, 0.1, 0.2)]
        for u, dy in ((0.035, 0.008), (0.048, 0.016), (0.06, 0.02)):      # lampu depan
            y = p["nose"] - dy
            gril += [(0.5 - u, y, t * hw(u, y) * f) for t in (1, -1) for f in (0.66, 0.8)]
        return np.concatenate(ban), np.array(kaca), np.array(badan), np.array(gril)


class Kotak:
    ke_app = np.array([[0.0, 0, -1], [0, 1, 0], [1, 0, 0]])       # muka depan ke arah +z
    setel = SETEL_KOTAK
    garis = [(a, b) for a, b in (
        ("dekat_bawah_depan", "dekat_atas_depan"), ("jauh_bawah_depan", "jauh_atas_depan"),
        ("dekat_bawah_depan", "jauh_bawah_depan"), ("dekat_atas_depan", "jauh_atas_depan"),
        ("dekat_bawah_depan", "dekat_bawah_belakang"), ("dekat_atas_depan", "dekat_atas_belakang"),
        ("dekat_bawah_belakang", "dekat_atas_belakang"), ("dekat_atas_belakang", "jauh_atas_belakang"),
        ("jauh_atas_depan", "jauh_atas_belakang"))]

    def __init__(self, jenis=None):
        self.awal = dict(H=1.0, D=0.7)          # lebar muka depan = 1

    @staticmethod
    def rapikan(p):
        return dict(H=float(np.clip(p["H"], 0.1, 6)), D=float(np.clip(p["D"], 0.05, 4)))

    def tengah(self, p):
        return np.array([0.0, p["H"] / 2, 0.0])

    def _sudut(self, p, x, y, z):
        return (x * p["D"] / 2, y * p["H"], z * 0.5)

    def gugus(self, p):
        return [np.array([self._sudut(p, x, y, z) for x in (-1, 1) for y in (0, 1) for z in (-1, 1)])]

    def titik(self, p, s):
        hasil = {}
        for x, bagian in ((1, "depan"), (-1, "belakang")):
            for y, tinggi in ((0, "bawah"), (1, "atas")):
                for z, sisi in ((s, "dekat"), (-s, "jauh")):
                    nama = f"{sisi}_{tinggi}_{bagian}"
                    if nama != "jauh_bawah_belakang":            # selalu tersembunyi
                        hasil[nama] = self._sudut(p, x, y, z)
        return hasil

    def petunjuk_warna(self, p, s):
        return None

    def garis_tepi(self, p, s):
        return [np.linspace(self._sudut(p, *a), self._sudut(p, *b), 14) for a, b in (
            ((1, 0, s), (1, 1, s)), ((1, 0, -s), (1, 1, -s)), ((1, 1, s), (1, 1, -s)), ((1, 0, s), (1, 0, -s)),
            ((1, 1, s), (-1, 1, s)), ((1, 0, s), (-1, 0, s)), ((-1, 0, s), (-1, 1, s)))]


# ---------------------------------------------------------------- bayangan lantai
def bayangan_lantai(rgba):
    """Bayangan lembut di bawah benda (abu-abu, gradasi halus, menyambung ke latar)."""
    rgb = rgba[..., :3]
    objek = rgba[..., 3] > 127
    baris = np.flatnonzero(objek.any(1))
    if not len(baris):
        return np.zeros(objek.shape, bool)
    abu = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (0, 0), max(objek.shape) / 300).astype(np.float32)
    k = max(3, round(max(objek.shape) / 160) | 1)
    lompat = cv2.morphologyEx(abu, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    pucat = np.ptp(rgb.astype(np.int16), axis=2) < 20
    halus = (lompat < 17) & pucat & (abu > 65)
    halus[: int(baris[-1] - 0.3 * (baris[-1] - baris[0]))] = False
    _, label = cv2.connectedComponents((halus | ~objek).astype(np.uint8), connectivity=4)
    hasil = halus & objek & np.isin(label, np.unique(label[~objek]))
    buka = cv2.morphologyEx(hasil.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    return buka > 0


# ---------------------------------------------------------------- kamera
def kamera(az, el):
    a, e = math.radians(az), math.radians(el)
    ca, sa, ce, se = math.cos(a), math.sin(a), math.cos(e), math.sin(e)
    return np.array([[sa, 0.0, -ca], [-se * ca, ce, -se * sa], [ce * ca, se, ce * sa]])


def proyeksi(P, pose, tengah):
    """pose = (az, el, roll, k perspektif, skala, cx, cy). Hasil piksel (n, 2)."""
    az, el, roll, k, skala, cx, cy = pose
    q = (np.asarray(P) - tengah) @ kamera(az, el).T
    c, s = np.cos(np.radians(roll)), np.sin(np.radians(roll))
    x, y = c * q[:, 0] - s * q[:, 1], s * q[:, 0] + c * q[:, 1]
    bagi = np.maximum(1 - k * q[:, 2], 0.2)
    return np.c_[cx + skala * x / bagi, cy - skala * y / bagi]


def _siluet(model, p, pose, ukuran):
    gambar = np.zeros(ukuran, np.uint8)
    t = model.tengah(p)
    for gugus in model.gugus(p):
        pts = proyeksi(gugus, pose, t)
        cv2.fillConvexPoly(gambar, cv2.convexHull(np.round(pts * 4).astype(np.int32)), 1, cv2.LINE_8, 2)
    return gambar > 0


class Cocok:
    """Pencarian sudut kamera dan ukuran cetakan untuk satu foto."""

    def __init__(self, model, rgba, arah, sisi):
        self.model, self.s = model, sisi
        self.arah = arah
        h, w = rgba.shape[:2]
        self.sk = 300 / max(h, w)
        kecil = cv2.resize(rgba, (max(2, round(w * self.sk)), max(2, round(h * self.sk))),
                           interpolation=cv2.INTER_AREA)
        self.mask = kecil[..., 3] > 127
        ragu = cv2.resize(bayangan_lantai(rgba).astype(np.uint8), self.mask.shape[::-1],
                          interpolation=cv2.INTER_NEAREST) > 0
        self.mask &= ~ragu
        self.peduli = ~ragu                  # daerah bayangan tidak ikut dinilai
        abu = cv2.cvtColor(kecil[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        self.abu = cv2.GaussianBlur(abu, (0, 0), 0.7)
        gx, gy = cv2.Sobel(self.abu, cv2.CV_32F, 1, 0), cv2.Sobel(self.abu, cv2.CV_32F, 0, 1)
        kuat = max(float(np.percentile(np.hypot(gx, gy)[self.mask], 88)), 1e-3)
        self.gx, self.gy = gx / kuat, gy / kuat
        ys, xs = np.nonzero(self.mask)
        self.bbox = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        self.nama = list(model.setel)

    def par(self, x):
        p = dict(self.model.awal)
        for k, nama in enumerate(self.nama):
            p[nama] = self.model.awal[nama] + x[7 + k] * self.model.setel[nama]
        return self.model.rapikan(p)

    def nilai(self, x):
        """Semakin besar semakin cocok: tumpang tindih siluet + petunjuk warna - hukuman."""
        p = self.par(x)
        sil = _siluet(self.model, p, x[:7], self.mask.shape) & self.peduli
        gabung = np.count_nonzero(sil | self.mask)
        iou = np.count_nonzero(sil & self.mask) / max(gabung, 1)
        warna = 0.0
        petunjuk = self.model.petunjuk_warna(p, self.s)
        if petunjuk is not None:
            t = self.model.tengah(p)
            gelap = []
            for titik in petunjuk:
                xy = proyeksi(titik, x[:7], t).astype(int)
                xy[:, 0] = np.clip(xy[:, 0], 0, self.abu.shape[1] - 1)
                xy[:, 1] = np.clip(xy[:, 1], 0, self.abu.shape[0] - 1)
                g = 1 - self.abu[xy[:, 1], xy[:, 0]]
                g[~self.mask[xy[:, 1], xy[:, 0]]] = 0.0
                gelap.append(float(g.mean()))
            ban, kaca, badan, gril = gelap
            warna = 0.16 * ban + 0.22 * (kaca - badan) + 0.07 * (gril - badan)
        warna += 0.3 * self._tepi(p, x)
        hukum = 0.0016 * float(np.sum(x[7:] ** 2))
        hukum += 0.02 * ((x[0] - self.arah) / 30) ** 2 * 0.3 + 0.004 * ((x[1] - 10) / 10) ** 2
        hukum += 0.003 * (x[2] / 2) ** 2 + 0.004 * ((x[3] - 0.18) / 0.15) ** 2
        return iou + warna - hukum, iou

    def _tepi(self, p, x):
        """Seberapa banyak garis cetakan jatuh tepat di tepi pada foto (arah tegak lurus)."""
        t = self.model.tengah(p)
        total = []
        h, w = self.mask.shape
        for garis in self.model.garis_tepi(p, self.s):
            xy = proyeksi(garis, x[:7], t)
            arah = np.gradient(xy, axis=0)
            arah /= np.maximum(np.linalg.norm(arah, axis=1, keepdims=True), 1e-6)
            ix = np.clip(np.round(xy[:, 0]).astype(int), 0, w - 1)
            iy = np.clip(np.round(xy[:, 1]).astype(int), 0, h - 1)
            g = np.abs(-arah[:, 1] * self.gx[iy, ix] + arah[:, 0] * self.gy[iy, ix])
            total.append(np.minimum(g, 1.0))
        return float(np.concatenate(total).mean())

    def pas_bingkai(self, az, el, k=0.18):
        """Skala dan posisi supaya siluet cetakan menempati kotak objek pada foto."""
        t = self.model.tengah(self.model.awal)
        pts = np.concatenate(self.model.gugus(self.model.awal))
        xy = proyeksi(pts, (az, el, 0, k, 100, 0, 0), t)
        lo, hi = xy.min(0), xy.max(0)
        x0, y0, x1, y1 = self.bbox
        skala = 100 * np.sqrt((x1 - x0) / (hi[0] - lo[0]) * (y1 - y0) / (hi[1] - lo[1]))
        f = skala / 100
        return np.r_[az, el, 0, k, skala, (x0 + x1) / 2 - f * (lo[0] + hi[0]) / 2,
                     (y0 + y1) / 2 - f * (lo[1] + hi[1]) / 2, np.zeros(len(self.nama))]

    def optimalkan(self, x, putaran, lapor, hukuman=None):
        langkah = np.r_[5, 3, 1.5, 0.05, 0, 4, 4, np.full(len(self.nama), 0.9)]
        langkah[4] = 0.05 * x[4]
        fungsi = lambda x_: -(self.nilai(x_)[0] - (hukuman(x_) if hukuman else 0.0))
        terbaik = fungsi(x)
        for k in range(putaran):
            berubah = False
            for i in range(len(x)):                       # turun per parameter
                for arah in (1, -1):
                    coba = x.copy()
                    coba[i] += arah * langkah[i]
                    coba[3] = np.clip(coba[3], 0, 0.45)
                    n = fungsi(coba)
                    while n < terbaik - 1e-5:
                        x, terbaik, berubah = coba.copy(), n, True
                        coba[i] += arah * langkah[i]
                        coba[3] = np.clip(coba[3], 0, 0.45)
                        n = fungsi(coba)
            if not berubah:
                langkah *= 0.55
                if langkah[0] < 0.25:
                    break
            if k % 4 == 0:
                lapor(f"Mencocokkan cetakan, putaran {k + 1}: siluet cocok {100 * self.nilai(x)[1]:.1f}%")
        return x

    def jajaki(self, rentang, elevasi, lapor):
        """Semua sudut kamera dicoba secara kasar. Hasil: [(nilai, x)] terbaik dulu."""
        calon = []
        for az in np.arange(self.arah - rentang, self.arah + rentang + 1, 4):
            lapor(f"Mencari sudut kamera: {az:.0f}°")
            for el in elevasi:
                x = self.pas_bingkai(float(az), float(el))
                calon.append((self.nilai(x)[0], az, el, x))
        calon.sort(key=lambda c: -c[0])
        pilih = []
        for c in calon:                                   # kandidat yang sudutnya berbeda
            if all(abs(c[1] - d[1]) >= 8 or abs(c[2] - d[2]) >= 8 for d in pilih):
                pilih.append(c)
            if len(pilih) == 3:
                break
        return [(c[0], c[3]) for c in pilih]

    def perhalus(self, awal, ulang, lapor):
        """Setel halus tiap kandidat, lalu coba lagi berkali-kali dari sekitar yang terbaik."""
        terbaik, nilai = None, -np.inf
        for k, x in enumerate(awal):
            x = self.optimalkan(x, 24, lambda t: None)
            n = self.nilai(x)[0]
            if n > nilai:
                terbaik, nilai = x, n
            lapor(f"Menyetel cetakan {k + 1}/{len(awal)}: siluet cocok {100 * self.nilai(terbaik)[1]:.1f}%")
        acak = np.random.default_rng(3)
        for k in range(ulang):
            x = terbaik.copy()
            x[0] += acak.normal(0, 4)
            x[1] += acak.normal(0, 3)
            x[3] = np.clip(x[3] + acak.normal(0, 0.07), 0, 0.45)
            x[4] *= 1 + acak.normal(0, 0.03)
            x[5:7] += acak.normal(0, 4, 2)
            x[7:] += acak.normal(0, 0.7, len(x) - 7) * (acak.random(len(x) - 7) < 0.5)
            x = self.optimalkan(x, 18, lambda t: None)
            n = self.nilai(x)[0]
            if n > nilai:
                terbaik, nilai = x, n
            lapor(f"Mencocokkan ulang {k + 1}/{ulang}: siluet cocok {100 * self.nilai(terbaik)[1]:.1f}%")
        return terbaik

    def titik_2d(self, x):
        """Titik acuan dalam piksel foto asli."""
        p = self.par(x)
        d = self.model.titik(p, self.s)
        xy = proyeksi(list(d.values()), x[:7], self.model.tengah(p)) / self.sk
        return dict(zip(d, xy))

    def dari_titik(self, x, titik_px, bobot, lapor):
        """Sesuaikan sudut dan ukuran supaya titik acuan jatuh di posisi yang diminta."""
        nama = [n for n in self.model.titik(self.par(x), self.s) if n in titik_px]
        target = np.array([titik_px[n] for n in nama]) * self.sk
        w = np.array([bobot[n] for n in nama])[:, None]
        skala = 0.012 * max(self.mask.shape)

        def sisa(x_):
            p = self.par(x_)
            d = self.model.titik(p, self.s)
            xy = proyeksi([d[n] for n in nama], x_[:7], self.model.tengah(p))
            prior = np.r_[0.5 * x_[7:], x_[2] / 3, (x_[3] - 0.18) / 0.15, (x_[1] - 10) / 25]
            return np.r_[((xy - target) * w / skala).ravel(), prior]

        lapor("Menyesuaikan cetakan dengan titik acuan...")
        bawah = np.r_[-200, -5, -12, 0, 1, -1e4, -1e4, np.full(len(self.nama), -4)]
        atas = np.r_[200, 55, 12, 0.45, 1e5, 1e4, 1e4, np.full(len(self.nama), 4)]
        x0 = np.clip(x, bawah + 1e-3, atas - 1e-3)
        r = least_squares(sisa, x0, bounds=(bawah, atas), loss="soft_l1", f_scale=2.0, max_nfev=300)
        return r.x


# ---------------------------------------------------------------- pilihan sudut
SUDUT_MOBIL = {   # pusat pencarian (0 = tepat dari depan), rentang, daftar elevasi
    "depan34": (36, 28, (2, 7, 12, 18)),
    "samping": (90, 8, (0, 4, 8)),
    "belakang34": (144, 28, (2, 7, 12, 18)),
    "depan": (0, 8, (0, 5, 10, 16)),
    "belakang": (180, 8, (0, 5, 10, 16)),
}


def _cari(rgba, p, lapor):
    mobil = p["cetakan"] == "mobil"
    model = Mobil(p.get("jenis_mobil", "suv")) if mobil else Kotak()
    pusat, rentang, elevasi = (SUDUT_MOBIL.get(p.get("sudut"), SUDUT_MOBIL["depan34"]) if mobil
                               else (35, 28, (0, 6, 12, 20, 28)))
    # hidung ke kiri gambar = sudut negatif; "otomatis" mencoba keduanya
    arah_hidung = dict(kiri=(-1,), kanan=(1,)).get(p.get("kepala"), (-1, 1))
    if pusat in (0, 180):
        arah_hidung = (1,)
    calon = []
    for tanda in arah_hidung:
        arah = tanda * pusat
        c = Cocok(model, rgba, arah, 1 if math.sin(math.radians(arah)) >= 0 else -1)
        calon += [(n, c, x) for n, x in c.jajaki(rentang, elevasi, lapor)]
    calon.sort(key=lambda a: -a[0])
    c = calon[0][1]
    awal = [x for _, d, x in calon if d is c][:3]
    return c, c.perhalus(awal, 14 if mobil else 6, lapor)


_INGAT = {}


def _cocok_awal(rgba, p, lapor):
    kunci = (hashlib.md5(rgba.tobytes()).hexdigest(), p["cetakan"], p.get("jenis_mobil"),
             p.get("kepala"), p.get("sudut"))
    if kunci not in _INGAT:
        _INGAT.clear()
        _INGAT[kunci] = _cari(rgba, p, lapor)
    return _INGAT[kunci]


def titik_editor(rgba, p, lapor=lambda teks: None):
    """rgba: foto utama yang sudah dirapatkan. Titik dinormalkan ke ukuran gambar."""
    c, x = _cocok_awal(rgba, p, lapor)
    h, w = rgba.shape[:2]
    titik = {n: [round(float(a[0]) / w, 4), round(float(a[1]) / h, 4)] for n, a in c.titik_2d(x).items()}
    bentuk = [["garis", a, b] for a, b in c.model.garis if a in titik and b in titik]
    return dict(titik=titik, bentuk=bentuk)


# ---------------------------------------------------------------- mesh
def _medan_grid(batas, res, fungsi):
    """Volume untuk mesher.surface_nets: F[x, y, z] dalam sumbu aplikasi."""
    lo, hi = batas
    s = float(max(hi - lo)) / res
    sumbu = [np.arange(lo[i] - 2 * s, hi[i] + 2 * s + 1e-9, s, dtype=np.float32) for i in range(3)]
    F = fungsi(*sumbu, s).astype(np.float32)
    for a in range(3):
        for i in (0, -1):
            tepi = [slice(None)] * 3
            tepi[a] = i
            F[tuple(tepi)] = -s
    return F, np.array([sumbu[0][0], sumbu[1][0], sumbu[2][0]]), s


def _halus_min(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


class _Badan:
    def __init__(self, p):
        self.p = p
        u = np.linspace(0, 1, 160)
        poli = np.r_[np.c_[u, _atas(p, u)], np.c_[u[::-1], _bawah(p, u[::-1])]]
        self.n = 800                                  # piksel per satuan panjang
        kanvas = np.zeros((int((p["H"] + 0.12) * self.n), int(1.12 * self.n)), np.uint8)
        cv2.fillPoly(kanvas, [np.round((poli + [0.06, 0.04]) * self.n).astype(np.int32)], 1)
        self.sdf = mesher.jarak_bertanda(kanvas > 0) / self.n

    def medan(self, res):
        p = self.p

        def F(x, y, z, s):
            X = -x                                    # app -> lokal (hidung ke -x)
            u = 0.5 - X
            U, Yg = np.meshgrid(u, y, indexing="ij")
            sisi = cv2.remap(self.sdf, ((U + 0.06) * self.n).astype(np.float32),
                             ((Yg + 0.04) * self.n).astype(np.float32), cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=-0.1)
            lebar = _setengah_lebar(p, U, Yg)
            az = np.abs(z)[None, None, :]
            hasil = _halus_min(sisi[:, :, None], lebar[:, :, None] - az, 0.028)
            for Xa, _ in _sumbu_roda(p):              # lubang roda
                d = np.sqrt((X[:, None] - Xa) ** 2 + (y[None, :] - p["r"]) ** 2) - p["r"] * 1.16
                lubang = np.maximum(d[:, :, None], (p["W"] / 2 - LEBAR_RODA - 0.012) - az)
                hasil = np.minimum(hasil, lubang)
            return hasil

        lo = np.array([-0.5, p["c"] - 0.01, -p["W"] / 2])
        hi = np.array([0.5, p["H"] + 0.01, p["W"] / 2])
        return _medan_grid((lo, hi), res, F)


class _Silinder:
    """Roda: sumbu sejajar lebar mobil."""

    def __init__(self, x, y, z, r, lebar):
        self.c, self.r, self.lebar = np.array([x, y, z]), r, lebar

    def medan(self, res):
        c, r, L = self.c, self.r, self.lebar

        def F(x, y, z, s):
            radial = r - np.sqrt((x[:, None] - c[0]) ** 2 + (y[None, :] - c[1]) ** 2)
            aksial = L / 2 - np.abs(z - c[2])
            return _halus_min(radial[:, :, None], aksial[None, None, :], 0.016)

        ukuran = np.array([r, r, L / 2])
        return _medan_grid((c - ukuran, c + ukuran), res, F)


class _Balok:
    def __init__(self, p):
        self.p = p

    def medan(self, res):
        H, D = self.p["H"], self.p["D"]
        k = 0.04 * min(1.0, H, D)

        def F(x, y, z, s):
            fx = (0.5 - np.abs(x))[:, None, None]
            fy = (H / 2 - np.abs(y - H / 2))[None, :, None]
            fz = (D / 2 - np.abs(z))[None, None, :]
            return _halus_min(_halus_min(fx, fy, k), fz, k)

        return _medan_grid((np.array([-0.5, 0.0, -D / 2]), np.array([0.5, H, D / 2])), res, F)


# ---------------------------------------------------------------- tekstur
def _lembar_buatan(T, warna_badan, mobil):
    """Petak kedua: muka belakang/depan tiruan dan contoh warna polos."""
    s = T // 2
    lembar = np.full((T, T, 3), warna_badan, np.uint8)
    kaca, ban = (38, 46, 58), (24, 24, 26)
    for x0, lampu in ((0, (170, 20, 24)), (s, (232, 236, 240))):     # belakang, depan
        muka = lembar[0:s, x0:x0 + s]
        if not mobil:
            continue
        cv2.rectangle(muka, (s // 8, s // 14), (s - s // 8, int(s * 0.42)), kaca, -1)
        for a in (s // 14, s - s // 14 - s // 6):
            cv2.rectangle(muka, (a, int(s * 0.5)), (a + s // 6, int(s * 0.62)), lampu, -1)
        cv2.rectangle(muka, (int(s * 0.36), int(s * 0.62)), (int(s * 0.64), int(s * 0.72)), (210, 212, 214), -1)
        cv2.rectangle(muka, (0, int(s * 0.82)), (s, s), (32, 32, 34), -1)
    for k, warna in enumerate((warna_badan, kaca, ban, (45, 45, 48), (188, 192, 198))):
        cv2.rectangle(lembar, (k * T // 5, s), ((k + 1) * T // 5 - 1, T - 1), [int(a) for a in warna], -1)
    return lembar


def _terlihat_kamera(pts, normal, pose, tengah, sel):
    R = kamera(pose[0], pose[1])
    q = (pts - tengah) @ R.T
    hadap = normal @ R[2]
    return hadap, mesher._terlihat(q, 2, 1, sel)


def _tekstur(v, q, p, model, pose, rgba, sk, jenis_bagian):
    """v: verteks dalam sumbu lokal. Hasil: uv (quad, 4, 2), petak, atlas."""
    T = int(p["tekstur"]) * (2 if int(p["tekstur"]) < 2048 else 1)
    T = min(T, 2048)
    h, w = rgba.shape[:2]
    foto = mesher.ubah_ukuran(mesher.rembes(rgba), T, T)
    par = pose["par"]
    kam, tengah = pose["kamera"], model.tengah(par)
    sudut = v[q]
    pusat = sudut.mean(1)
    n = np.cross(sudut[:, 2] - sudut[:, 0], sudut[:, 3] - sudut[:, 1])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    sel = 1.4 * np.linalg.norm(v[q[:, 1]] - v[q[:, 0]], axis=1).mean()
    cermin = np.array([1, 1, -1])

    hadap, depan = _terlihat_kamera(pusat, n, kam, tengah, sel)
    hadap2, _ = _terlihat_kamera(pusat * cermin, n * cermin, kam, tengah, sel)
    # untuk cerminan, penghalang dihitung pada benda yang sama (bentuknya simetris)
    R = kamera(kam[0], kam[1])
    z_asli = (pusat - tengah) @ R.T
    z_cermin = (pusat * cermin - tengah) @ R.T
    iu = ((z_asli[:, 0] - z_asli[:, 0].min()) / sel).astype(int)
    iv = ((z_asli[:, 1] - z_asli[:, 1].min()) / sel).astype(int)
    buffer = np.full((iu.max() + 1, iv.max() + 1), -np.inf)
    np.maximum.at(buffer, (iu, iv), z_asli[:, 2])
    ju = np.clip(((z_cermin[:, 0] - z_asli[:, 0].min()) / sel).astype(int), 0, iu.max())
    jv = np.clip(((z_cermin[:, 1] - z_asli[:, 1].min()) / sel).astype(int), 0, iv.max())
    depan2 = z_cermin[:, 2] >= buffer[ju, jv] - 3 * sel

    xy = lambda P: proyeksi(P.reshape(-1, 3), kam, tengah).reshape(-1, 4, 2) / sk
    px1, px2 = xy(sudut), xy(sudut * cermin)
    # hanya piksel yang memang bagian objek
    objek = (rgba[..., 3] > 127) & ~bayangan_lantai(rgba)
    alpha = cv2.erode(objek.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    def di_objek(px):
        c = px.mean(1)
        x = np.clip(c[:, 0].astype(int), 0, w - 1)
        y = np.clip(c[:, 1].astype(int), 0, h - 1)
        dalam = (c[:, 0] >= 0) & (c[:, 0] < w) & (c[:, 1] >= 0) & (c[:, 1] < h)
        return dalam & alpha[y, x]

    nilai1 = np.where((hadap > 0.12) & depan & di_objek(px1), hadap, -1)
    nilai2 = np.where((hadap2 > 0.12) & depan2 & di_objek(px2), hadap2 * 0.92, -1)
    # separuh yang jauh dari kamera lebih tajam bila diambil dari cerminan separuh yang dekat
    s_dekat = 1 if math.sin(math.radians(kam[0])) >= 0 else -1
    lebar = par.get("W", par.get("D", 1.0))
    jauh = (pusat[:, 2] * s_dekat < -0.3 * lebar) & (nilai2 > 0.25) & (np.abs(n[:, 0]) < 0.6)
    langsung = (nilai1 >= nilai2) & (nilai1 > 0) & ~jauh
    pantul = (nilai2 > 0) & ~langsung
    if p["cetakan"] == "mobil":
        # ban dan kolong: foto di sini hampir selalu meleset ke lantai atau cat badan
        jari = np.min([np.hypot(pusat[:, 0] - X, pusat[:, 1] - par["r"]) for X, _ in _sumbu_roda(par)], axis=0)
        polos = ((jenis_bagian > 0) & ((jari > par["r"] * 0.66) | (np.abs(n[:, 2]) < 0.8))) | (
            (jenis_bagian == 0) & ((pusat[:, 1] < par["c"] + 0.036) | (n[:, 1] < -0.55)
                                   | (jari < par["r"] * 1.3)))
        langsung &= ~polos
        pantul &= ~polos

    px = np.where(langsung[:, None, None], px1, px2)
    uv = np.clip(px / [w, h], 0, 1)
    petak = np.zeros(len(q), int)

    # warna badan: nilai tengah dari sisi samping yang terlihat
    c = px.mean(1)
    ci = np.clip((c / [w, h] * (T - 1)).astype(int), 0, T - 1)
    sampel = foto[ci[:, 1], ci[:, 0]]
    samping = (langsung | pantul) & (np.abs(n[:, 2]) > 0.8) & (jenis_bagian == 0)
    if p["cetakan"] == "mobil":
        samping &= (pusat[:, 1] < par["cowl_h"]) & (pusat[:, 1] > par["c"] + 0.05)
    if samping.sum() < 10:
        samping = (langsung | pantul) & (jenis_bagian == 0)
    terang = sampel[samping]
    if len(terang):
        lum = terang.sum(1)
        warna_badan = np.median(terang[lum >= np.percentile(lum, 45)], axis=0).astype(np.uint8)
    else:
        warna_badan = np.array([150, 150, 155], np.uint8)

    # sisi yang sama sekali tidak terfoto
    sisa = ~(langsung | pantul)
    petak[sisa] = 1
    s = 0.5
    contoh = lambda k: np.array([(k + 0.5) / 5, 0.75])
    pilih_warna = np.zeros(len(q), int)                        # 0 = badan
    if p["cetakan"] == "mobil":
        atas_sabuk = (pusat[:, 1] > par["cowl_h"] + 0.012) & (np.abs(n[:, 1]) < 0.75) & (jenis_bagian == 0)
        pilih_warna[atas_sabuk] = 1                            # kaca
        pilih_warna[jenis_bagian > 0] = 2                      # ban
        pelek = (jenis_bagian > 0) & (np.abs(n[:, 2]) > 0.8)
        jarak = np.min([np.hypot(pusat[:, 0] - X, pusat[:, 1] - par["r"]) for X, _ in _sumbu_roda(par)], axis=0)
        pilih_warna[pelek & (jarak < par["r"] * 0.55)] = 4
        pilih_warna[(jenis_bagian == 0) & ((n[:, 1] < -0.55) | (pusat[:, 1] < par["c"] + 0.036)
                                          | (jarak < par["r"] * 1.3))] = 3
    uv[sisa] = np.array([contoh(k) for k in pilih_warna[sisa]])[:, None, :]
    if p["cetakan"] == "mobil":
        # muka depan/belakang yang tidak terfoto: gambar tiruan (kaca, lampu, pelat)
        for arah, x0 in ((-1, 0.0), (1, s)):
            muka = sisa & (n[:, 0] * arah > 0.72) & (jenis_bagian == 0) & (pusat[:, 1] >= par["c"] + 0.036)
            if muka.any():
                zz = sudut[muka][..., 2] * arah * -1 / par["W"] + 0.5
                tinggi = (par["cowl_h"] + par["H"]) / 2 + 0.05
                yy = 1 - (sudut[muka][..., 1] - par["c"]) / max(tinggi - par["c"], 0.1)
                uv[muka] = np.stack([x0 + np.clip(zz, 0.01, 0.99) * s, np.clip(yy, 0.01, 0.99) * s], -1)

    atlas = np.concatenate([foto, _lembar_buatan(T, warna_badan, p["cetakan"] == "mobil")], axis=1)
    uv = uv.copy()
    uv[..., 0] = (uv[..., 0] + petak[:, None]) / 2
    return uv, petak, atlas, int((langsung).sum()), int(pantul.sum())


# ---------------------------------------------------------------- alur utama
def bangun(tampilan, p, lapor=lambda teks, persen: None):
    rgba = mesher.rapatkan(tampilan["depan"])[0]
    h, w = rgba.shape[:2]
    lapor("Mencari sudut kamera dan ukuran cetakan...", 10)
    c, x = _cocok_awal(rgba, p, lambda t: lapor(t, 30))
    mobil = p["cetakan"] == "mobil"

    titik = p.get("titik")
    if titik:
        auto = c.titik_2d(x)
        px = {n: np.array([u[0] * w, u[1] * h]) for n, u in titik.items()}
        geser = {n: np.linalg.norm(px[n] - auto[n]) > 0.008 * max(w, h) for n in px if n in auto}
        if any(geser.values()):
            # titik yang digeser pengguna dipegang kuat; sisanya hanya penahan
            bobot = {n: (3.0 if g else 0.35) for n, g in geser.items()}
            x = c.dari_titik(x, {n: px[n] for n in geser}, bobot, lambda t: lapor(t, 45))
    par = c.par(x)
    cocok = c.nilai(x)[1]
    model = c.model

    target = int(np.clip(p["poligon"], 2000, 50000))
    if p["topologi"] == "tri":
        target //= 2
    bagian = []                                     # (bentuk, jatah quad, nomor sendi)
    if mobil:
        bagian.append((_Badan(par), 0.76, 0))
        for k, (X, _) in enumerate(_sumbu_roda(par)):
            for s in (1, -1):                       # sumbu aplikasi: x = -X, z = -Z
                z = s * (par["W"] / 2 + 0.006 - LEBAR_RODA / 2)
                bagian.append((_Silinder(-X, par["r"], -z, par["r"], LEBAR_RODA), 0.06, k + 1))
    else:
        bagian.append((_Balok(par), 1.0, 0))

    v_semua, q_semua, sendi, jenis = [], [], [], []
    geser = 0
    for n, (bentuk, jatah, j) in enumerate(bagian):
        lapor(f"Membentuk bagian {n + 1} dari {len(bagian)}...", 50 + 25 * n // len(bagian))
        v, q = mesher.bangun_mesh(bentuk, max(int(target * jatah), 150), 3)
        v_semua.append(v)
        q_semua.append(q + geser)
        sendi.append(np.full(len(v), j))
        jenis.append(np.full(len(q), j))
        geser += len(v)
    v_app = np.concatenate(v_semua)
    q = np.concatenate(q_semua)
    sendi, jenis = np.concatenate(sendi), np.concatenate(jenis)

    lapor("Menempelkan foto ke permukaan...", 76)
    balik = model.ke_app.T                          # aplikasi -> lokal
    v_lokal = v_app @ balik.T
    pose = dict(par=par, kamera=x[:7])
    uv, petak, atlas, n_langsung, n_cermin = _tekstur(v_lokal, q, p, model, pose, rgba, c.sk, jenis)

    # satuan akhir: meter, alas di y = 0
    tinggi = np.ptp(v_app[:, 1])
    skala = float(p["tinggi_cm"]) / 100 / tinggi
    pusat = (v_app.max(0) + v_app.min(0)) / 2
    pusat[1] = v_app[:, 1].min()
    v = (v_app - pusat) * skala

    tri = mesher.segitigakan(v, q)
    if p["topologi"] == "tri":
        induk = np.repeat(np.arange(len(q)), 2)
        muka = tri
        cocokan = q[induk][:, None, :] == tri[:, :, None]
        uv_muka, sisi_muka = uv[induk[:, None], cocokan.argmax(axis=2)], petak[induk]
    else:
        muka, uv_muka, sisi_muka = q, uv, petak
    nv = mesher.normal_verteks(v, tri)

    rig = None
    if p.get("gerak", True):
        lapor("Membuat gerakan...", 82)
        nama, induk_j, pos, rinci = ["akar"], [-1], [np.zeros(3)], []
        if mobil:
            for k, (X, n) in enumerate(_sumbu_roda(par)):
                nama.append(n)
                induk_j.append(0)
                pos.append((np.array([-X, par["r"], 0.0]) - pusat) * skala)
                rinci.append(dict(nama=n, sendi=k + 1, arah=-1))
        pos = np.array(pos)
        idx = np.zeros((len(v), 4), np.uint8)
        idx[:, 0] = sendi
        bobot = np.zeros((len(v), 4), np.float32)
        bobot[:, 0] = 1
        k = gerak.Kerangka(nama, induk_j, pos, pos + [0, 1, 0], [], v, idx, bobot, (0, 0, 1))
        klip, benda = mekanik.klip_mekanik(k, "kendaraan" if mobil else "statis",
                                           [n for n in p.get("gerakan") or []
                                            if n in (("Drive", "Steer", "Brake") if mobil else ("Spin", "Lift", "Push"))],
                                           rinci)
        rig = dict(nama=nama, induk=induk_j, pos=pos, idx=idx, bobot=bobot, klip=klip, properti=benda)

    sisi_tepi = np.sort(np.stack([muka, np.roll(muka, -1, axis=1)], -1).reshape(-1, 2), axis=1)
    tepi, pakai = np.unique(sisi_tepi, axis=0, return_counts=True)
    normal_datar = np.zeros_like(atlas)
    normal_datar[:] = (128, 128, 255)
    return dict(
        v=v, muka=muka, uv=uv_muka, sisi=sisi_muka, normal=nv, atlas=atlas,
        peta_normal=normal_datar[::4, ::4], tepi=tepi, param=p, rig=rig,
        statistik=dict(
            polygon=len(muka), jenis="triangle" if p["topologi"] == "tri" else "quad",
            verteks=len(v), segitiga_glb=len(muka) if p["topologi"] == "tri" else 2 * len(muka),
            tertutup_rapat=bool((pakai == 2).all()),
            ukuran_cm=[round(float(a) * 100, 1) for a in np.ptp(v, axis=0)],
            tampilan=["depan"], bagian=len(bagian), tulang=0 if rig is None else len(rig["nama"]),
            gerakan=0 if rig is None else len(rig["klip"]) - 1, siluet=None, miring=[],
            cetakan=dict(jenis=p["cetakan"], cocok=round(100 * float(cocok), 1),
                         sudut=round(float(x[0])), elevasi=round(float(x[1])),
                         terfoto=round(100 * (n_langsung + n_cermin) / len(q)))))
