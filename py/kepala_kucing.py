"""Kepala kucing anatomis (tanpa AI).

Perbandingan wajah mengikuti foto: tinggi mata-hidung-mulut-dagu-ubun, jarak dan ukuran mata, lebar
kepala, dan ujung telinga. Kedalaman (profil samping) diambil dari cetakan anatomi anak kucing, yang
ditarik tegak supaya tiap ciri jatuh di tempat yang sama dengan pada foto. Wajah depan dan mata dilukis
dari foto; sisi yang tidak terlihat dilukis per titik permukaan.

Satuan cetakan: tinggi kepala h (dagu sampai ubun-ubun, tanpa telinga). x ke kanan gambar, y ke atas,
z ke arah wajah. Titik nol di tengah tengkorak.
"""

import cv2
import numpy as np
from scipy import ndimage

import mesher

Y_UBUN, Y_MATA, Y_HIDUNG, Y_DAGU = 0.52, 0.02, -0.255, -0.47
HIDUNG = np.array([0.0, -0.25, 0.485])


def _halus_min(a, b, k):
    """Gabungan halus (positif di dalam)."""
    h = np.clip(0.5 + 0.5 * (a - b) / k, 0, 1)
    return b * (1 - h) + a * h + k * h * (1 - h)


def _lonjong(x, y, z, c, r):
    q = np.sqrt(((x - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2 + ((z - c[2]) / r[2]) ** 2)
    return (1 - q) * min(r)


def _segmen(p, a, b):
    ab = b - a
    t = np.clip((p - a) @ ab / max(float(ab @ ab), 1e-12), 0, 1)
    return np.linalg.norm(p - a - t[..., None] * ab, axis=-1)


def _segitiga(p, a, b, c):
    """Jarak titik-titik p ke segitiga abc."""
    n = np.cross(b - a, c - a)
    n = n / np.linalg.norm(n)
    proj = p - ((p - a) @ n)[..., None] * n
    dalam = np.ones(p.shape[:-1], bool)
    for u, v in ((a, b), (b, c), (c, a)):
        dalam &= (np.cross(v - u, proj - u) @ n) >= 0
    tepi = np.minimum(np.minimum(_segmen(p, a, b), _segmen(p, b, c)), _segmen(p, c, a))
    return np.where(dalam, np.abs((p - a) @ n), tepi)


def ukur(rgb, mask, mata):
    """Ukuran wajah pada foto yang sudah ditegakkan."""
    H, W = mask.shape
    (x0, y0), (x1, y1) = mata
    cx, ym, d = (x0 + x1) / 2, (y0 + y1) / 2, float(np.hypot(x1 - x0, y1 - y0))

    # hidung: bercak paling kemerahan di bawah dan di antara kedua mata
    a, b = int(np.clip(ym + 0.3 * d, 0, H - 2)), int(np.clip(ym + 0.85 * d, 1, H - 1))
    c, e = int(max(cx - 0.22 * d, 0)), int(min(cx + 0.22 * d, W - 1))
    petak = rgb[a:b + 1, c:e + 1].astype(np.float32)
    merah = cv2.GaussianBlur(petak[..., 0] - (petak[..., 1] + petak[..., 2]) / 2, (0, 0), max(d * 0.03, 1))
    yh, xh = ym + 0.55 * d, cx
    if merah.size and merah.max() - np.median(merah) > 8:
        iy, ix = np.nonzero(merah > merah.max() - 0.35 * (merah.max() - np.median(merah)))
        yh, xh = a + float(iy.mean()), c + float(ix.mean())

    baris = np.arange(int(ym), int(min(yh + 1, H)))
    lebar = [np.ptp(np.flatnonzero(mask[r])) for r in baris if mask[r].any()]
    setengah = float(np.clip(0.93 * np.median(lebar) / 2 if lebar else 1.35 * d, 0.95 * d, 1.8 * d))
    tengah = mask[:, max(int(cx - 0.12 * d), 0):int(cx + 0.12 * d) + 1].any(axis=1)
    atas = float(np.clip(np.argmax(tengah) if tengah.any() else ym - d, ym - 1.3 * d, ym - 0.65 * d))
    dagu = yh + 0.66 * d

    # bercak gelap tiap mata: letak tengah dan setengah lebar/tinggi
    abu = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    bola = []
    for px, py in mata:
        r = int(max(0.36 * d, 4))
        x_a, y_a = max(int(px) - r, 0), max(int(py) - r, 0)
        petak = abu[y_a:int(py) + r + 1, x_a:int(px) + r + 1]
        ambang = 0.55 * np.percentile(petak, 8) + 0.45 * np.percentile(petak, 92)
        label, n = ndimage.label(ndimage.binary_opening(petak < ambang))
        hasil = (float(px), float(py), 0.22 * d, 0.15 * d)
        if n:
            besar = 1 + int(np.argmax(ndimage.sum(np.ones_like(petak), label, range(1, n + 1))))
            ys, xs = np.nonzero(label == besar)
            lw, lh = (np.ptp(xs) + 1) / 2, (np.ptp(ys) + 1) / 2
            if 0.1 * d < lw < 0.34 * d and 0.07 * d < lh < 0.26 * d:
                hasil = (x_a + (xs.min() + xs.max()) / 2, y_a + (ys.min() + ys.max()) / 2, float(lw), float(lh))
        bola.append(hasil)

    telinga = []
    for tanda in (-1, 1):
        kol = np.arange(W)
        sisi = mask & ((kol - cx) * tanda > 0.3 * d)[None, :] & ((kol - cx) * tanda < 1.9 * d)[None, :]
        sisi[int(ym):] = False
        ys, xs = np.nonzero(sisi)
        if len(ys):
            puncak = ys <= ys.min() + 0.04 * d
            telinga.append((abs(float(xs[puncak].mean()) - cx), float(ys.min())))
        else:
            telinga.append((0.95 * setengah, ym - 1.35 * d))
    return dict(cx=cx, mata=ym, hidung=yh, hidung_x=xh, atas=atas, dagu=dagu, d=d, setengah=setengah,
                telinga=telinga, bola=bola)


class Kepala:
    def __init__(self, u, h, pusat):
        """u: hasil ukur(); h: tinggi kepala dalam satuan model; pusat: letak tengah tengkorak."""
        self.u, self.h, self.pusat = u, float(h), np.asarray(pusat, float)
        d = u["d"]
        # piksel foto per satuan h (sama untuk mendatar dan tegak, supaya wajah tidak melar)
        self.s = float(np.clip((u["dagu"] - u["atas"]) / 1.05, 1.9 * d, 2.7 * d))
        s = self.s
        self.a = a = float(np.clip((u["setengah"] / s - 0.05) / 1.02, 0.55, 0.70))   # dikurangi tebal bulu pipi

        # tinggi ciri wajah pada foto, lalu pasangannya pada cetakan
        hidung = float(np.clip(Y_MATA - (u["hidung"] - u["mata"]) / s, Y_HIDUNG, -0.09))
        dagu = float(np.clip(Y_MATA - (u["dagu"] - u["mata"]) / s, -0.52, -0.40))
        ubun = float(np.clip(Y_MATA + (u["mata"] - u["atas"]) / s, 0.48, 0.64))
        mulut = hidung - 0.375 * (hidung - dagu)
        self.y_model = [dagu - 0.15, dagu, mulut, hidung, Y_MATA, ubun, ubun + 0.5]
        self.y_cetak = [Y_DAGU - 0.15, Y_DAGU, -0.345, Y_HIDUNG, Y_MATA, Y_UBUN, Y_UBUN + 0.5]

        # mata: bukaan di permukaan berada tepat di letak mata pada foto
        lebar = np.mean([b[2] for b in u["bola"]]) / s
        self.rm = float(np.clip(lebar / 0.8, 0.095, 0.14))
        self.ex = float(np.clip(d / 2 / s, 0.19, 0.6 * a))

        tip_x = float(np.clip(np.mean([t[0] for t in u["telinga"]]) / s, 0.6 * a, 1.0 * a))
        self.tip_y = float(np.clip(Y_MATA + np.mean([u["mata"] - t[1] for t in u["telinga"]]) / s, 0.6, 0.78))
        self.telinga = []
        for sisi in (-1, 1):
            self.telinga.append(dict(
                s=sisi,
                A=np.array([sisi * 0.42 * a, 0.42, 0.05]),           # pangkal depan dalam
                B=np.array([sisi * 0.93 * a, 0.21, -0.22]),          # pangkal depan luar
                K=np.array([sisi * 0.55 * a, 0.34, -0.40]),          # pangkal belakang
                T=np.array([sisi * tip_x, self.tip_y - 0.025, -0.14])))      # ujung

        self.pusat_mata, self.arah_mata, self.titik_mata = [], [], []
        for sisi in (-1, 1):
            g = np.array([sisi * 0.46, 0.0, 0.888])
            z = np.linspace(0.1, 0.7, 241)
            isi = self._dasar(np.full_like(z, sisi * self.ex), np.full_like(z, Y_MATA), z)
            zm = float(z[np.nonzero(isi > 0)[0].max()]) if (isi > 0).any() else 0.34
            self.arah_mata.append(g)
            p0 = np.array([sisi * self.ex, Y_MATA, zm])                 # titik permukaan tengah mata
            self.titik_mata.append(p0)
            self.pusat_mata.append(p0 - g * self.rm)

        # garis mulut dalam koordinat cetakan
        self.mulut = [self._tempel(np.array(t), self._cetak) for t in (
            [(0, -0.29, 0.49), (0, -0.345, 0.465)])]
        self.mulut_sisi = [[self._tempel(np.array((sisi * x, y, z)), self._cetak) for x, y, z in
                            ((0.0, -0.345, 0.465), (0.055, -0.372, 0.45), (0.11, -0.372, 0.415))] for sisi in (-1, 1)]

    def ke_cetak(self, y):
        return np.interp(y, self.y_model, self.y_cetak)

    def ke_model(self, y):
        return np.interp(y, self.y_cetak, self.y_model)

    def _dasar(self, x, y, z):
        return self._cetak(x, self.ke_cetak(y), z)

    def _mata(self, P, i):
        """Letak titik terhadap bukaan mata ke-i: (mendatar, tegak) satuan h, dan jaraknya (1 = tepi)."""
        g = self.arah_mata[i]
        r = np.cross([0, 1, 0], g)
        naik = np.cross(g, r)
        q = P - self.titik_mata[i]
        mendatar, tegak = q @ r, q @ naik
        lebar = self.rm * 0.8
        e = np.sqrt((mendatar / (1.15 * lebar)) ** 2 + (tegak / (0.82 * lebar)) ** 2)
        return mendatar, tegak, np.where((q @ g) > -0.09, e, 9.0)

    def _daun(self, P):
        """Titik yang termasuk daun telinga."""
        jarak = np.full(len(P), 9.0)
        for t in self.telinga:
            jarak = np.minimum(jarak, np.minimum(_segitiga(P, t["A"], t["K"], t["T"]),
                                                 _segitiga(P, t["K"], t["B"], t["T"])))
        luar = P[:, 1] - np.interp(np.abs(P[:, 0]), [0, 0.38 * self.a, 0.95 * self.a], [0.45, 0.43, 0.21])
        return (jarak < 0.085) & (luar > 0.01)

    # ---------------- bentuk (satuan h)
    def _cetak(self, x, y, z):
        a = self.a
        f = _lonjong(x, y, z, (0, 0.08, -0.12), (0.88 * a, 0.44, 0.42))                    # tengkorak
        f = _halus_min(f, _lonjong(x, y, z, (0, -0.01, 0.05), (0.68 * a, 0.38, 0.31)), 0.07)   # dahi
        for s in (-1, 1):
            f = _halus_min(f, _lonjong(x, y, z, (s * 0.48 * a, -0.17, -0.05), (0.54 * a, 0.25, 0.28)), 0.07)  # pipi
        f = _halus_min(f, _lonjong(x, y, z, (0, -0.30, 0.07), (0.52 * a, 0.18, 0.30)), 0.07)   # rahang
        f = _halus_min(f, _lonjong(x, y, z, (0, -0.17, 0.19), (0.2, 0.19, 0.21)), 0.06)       # tengah wajah
        f = _halus_min(f, _lonjong(x, y, z, (0, 0.17, 0.09), (0.46 * a, 0.21, 0.28)), 0.06)   # tonjolan dahi
        p = np.stack([x, y, z], -1)
        atas, bawah = np.array([0.0, 0.0, 0.275]), np.array([0.0, -0.215, 0.41])
        t = np.clip((p - atas) @ (bawah - atas) / float((bawah - atas) @ (bawah - atas)), 0, 1)
        batang = (0.084 - 0.018 * t) - np.linalg.norm(p - atas - t[..., None] * (bawah - atas), axis=-1)
        f = _halus_min(f, batang, 0.05)                                                   # batang hidung
        for s in (-1, 1):
            f = _halus_min(f, _lonjong(x, y, z, (s * 0.08, -0.312, 0.34), (0.12, 0.092, 0.125)), 0.035)  # moncong
        f = _halus_min(f, _lonjong(x, y, z, (0, -0.405, 0.27), (0.105, 0.064, 0.12)), 0.035)     # dagu
        return _halus_min(f, _lonjong(x, y, z, (0, -0.252, 0.435), (0.062, 0.044, 0.048)), 0.022)  # ujung hidung

    def _bentuk(self, x, y, z):
        f = self._dasar(x, y, z)
        if hasattr(self, "pusat_mata"):
            for c, g in zip(self.pusat_mata, self.arah_mata):
                besar = 1.6 * self.rm                                      # cekungan mata yang landai
                luar = c + g * (self.rm - 0.026 + besar)
                lekuk = besar - np.sqrt((x - luar[0]) ** 2 + (y - luar[1]) ** 2 + (z - luar[2]) ** 2)
                f = np.minimum(f, -lekuk)
                bola = self.rm - np.sqrt((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2)
                f = np.maximum(f, bola)
        p = np.stack([x, y, z], -1)
        for t in self.telinga:
            titik = np.array([t[n] for n in "ABKT"])
            dekat = np.all((p > titik.min(0) - 0.12) & (p < titik.max(0) + 0.12), axis=-1)
            if not dekat.any():
                continue
            q = p[dekat]
            jarak = np.minimum(_segitiga(q, t["A"], t["K"], t["T"]), _segitiga(q, t["K"], t["B"], t["T"]))
            naik = np.clip((q[:, 1] - 0.3) / (self.tip_y - 0.3), 0, 1)
            f[dekat] = np.maximum(f[dekat], 0.046 - 0.014 * naik - jarak)      # daun telinga cekung
            bulat = 0.064 - np.linalg.norm(q - (t["T"] + [0, -0.045, 0]), axis=-1)
            f[dekat] = np.maximum(f[dekat], bulat)
        return f

    def _tempel(self, p, medan=None):
        """Geser titik ke permukaan."""
        medan = medan or self._dasar
        p = np.asarray(p, float)
        for _ in range(12):
            e = 0.004
            q = p + np.vstack([np.zeros(3), np.eye(3) * e])
            f = medan(q[:, 0], q[:, 1], q[:, 2])
            grad = (f[1:] - f[0]) / e
            p = p - grad * f[0] / max(float(grad @ grad), 1e-9)
        return p

    # ---------------- antarmuka satuan model
    def kotak(self):
        lo = np.array([-1.12 * self.a, -0.62, -0.62])
        hi = np.array([1.12 * self.a, self.tip_y + 0.08, 0.66])
        return self.pusat + lo * self.h, self.pusat + hi * self.h

    def isi(self, x, y, z):
        """Jarak bertanda (positif di dalam) dalam satuan model."""
        q = [(k - c) / self.h for k, c in zip((x, y, z), self.pusat)]
        return self._bentuk(*q) * self.h

    def lokal(self, v):
        return (v - self.pusat) / self.h

    # ---------------- koordinat foto
    def ke_foto(self, x, y):
        u = self.u
        hidung = self.y_model[3]
        geser = (u["hidung_x"] - u["cx"]) * np.clip(1 - np.abs(y - hidung) / 0.2, 0, 1)
        return u["cx"] + x * self.s + geser, u["mata"] - (y - Y_MATA) * self.s

    # ---------------- warna per titik permukaan
    def warnai(self, P, N, rgb, topeng, warna_bulu):
        """P: titik (n, 3) satuan h; N: normalnya. Hasil (n, 3) dan bobot foto."""
        u, a = self.u, self.a
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        d = u["d"]
        H, W = topeng.shape
        def ambil(peta, kol, bar):                                   # cv2.remap dibatasi 32767 baris
            kol, bar = (np.asarray(t, np.float32).reshape(-1, 1) for t in (kol, bar))
            return np.concatenate([
                cv2.remap(peta, kol[i:i + 30000], bar[i:i + 30000], cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE).reshape(len(kol[i:i + 30000]), -1)
                for i in range(0, len(kol), 30000)])

        def campur(dasar, warna, bobot):
            return dasar + (np.asarray(warna, np.float32) - dasar) * np.clip(bobot, 0, 1)[:, None]

        rgbf = rgb.astype(np.float32)
        kol, bar = self.ke_foto(x, y)

        # samping dan belakang: corak pipi pada foto, diteruskan mengelilingi kepala
        mata = np.zeros((H, W), np.uint8)
        for bx, by, lw, lh in u["bola"]:
            cv2.ellipse(mata, (int(round(bx)), int(round(by))), (int(1.25 * lw + 1), int(1.3 * lh + 1)),
                        0, 0, 360, 255, -1)
        bersih = cv2.inpaint(rgb, mata, 5, cv2.INPAINT_TELEA).astype(np.float32)
        kecil = cv2.GaussianBlur(bersih, (0, 0), 0.05 * d)
        kol_s = u["cx"] + np.where(x < 0, -1, 1) * np.clip(np.abs(kol - u["cx"]), 0.55 * u["setengah"],
                                                           0.72 * u["setengah"])
        bar_s = np.clip(bar, u["mata"] - 0.45 * d, u["hidung"] + 0.1 * d)
        samping = 0.45 * ambil(kecil, kol_s, bar_s) + 0.55 * np.asarray(warna_bulu, np.float32)
        warna = campur(samping, warna_bulu, np.clip((-z - 0.02) / 0.2, 0, 1))

        # wajah depan: foto asli
        dalam = cv2.distanceTransform(topeng.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
        aman = ambil(dalam, kol, bar)[:, 0]
        daun = self._daun(P)
        yt = self.ke_cetak(y)
        Pt = np.stack([x, yt, z], 1)                                  # koordinat cetakan untuk garis wajah
        muka = np.where(daun, 1.0, np.clip((z - 0.05) / 0.15, 0, 1))
        tepi_foto = np.where(daun, (aman - 0.08 * d) / (0.1 * d), aman / (0.08 * d))   # hindari warna latar
        w = np.clip((N[:, 2] - 0.3) / 0.45, 0, 1) * muka * np.clip(tepi_foto, 0, 1)
        warna = campur(warna, ambil(bersih, kol, bar), w)

        # warna acuan dari foto
        def median(cx_, cy_, r):
            yy, xx = np.ogrid[0:H, 0:W]
            s = rgbf[((xx - cx_) ** 2 + (yy - cy_) ** 2 <= r * r) & topeng]
            return np.median(s, axis=0) if len(s) else np.asarray(warna_bulu, np.float32)

        hidung = median(u["hidung_x"], u["hidung"], 0.07 * d)
        hidung = 0.55 * hidung + 0.45 * np.array([196, 112, 112], np.float32)
        # bagian dalam telinga: merah muda pada permukaan cekung yang menghadap depan
        for t in self.telinga:
            jarak = np.minimum(_segitiga(P, t["A"], t["K"], t["T"]), _segitiga(P, t["K"], t["B"], t["T"]))
            tepi = np.minimum(_segmen(P, t["A"], t["T"]), _segmen(P, t["B"], t["T"]))
            depan = N @ np.array([0.62 * t["s"], 0.05, 0.78])
            bobot = ((jarak < 0.085) & daun) * np.clip((depan - 0.05) / 0.35, 0, 1) * \
                np.clip((tepi - 0.04) / 0.07, 0, 1)
            warna = campur(warna, 0.25 * warna + 0.75 * np.array([200, 138, 136], np.float32),
                           bobot * (1 - 0.8 * w))

        # hidung dan lubang hidung
        e = np.sqrt((x / 0.068) ** 2 + ((yt + 0.248) / 0.042) ** 2 + ((z - 0.475) / 0.07) ** 2)
        warna = campur(warna, hidung, np.clip((1.15 - e) / 0.3, 0, 1) * (1 - w))
        for s in (-1, 1):
            r = np.linalg.norm(Pt - np.array([s * 0.04, -0.258, 0.475]), axis=1)
            warna = campur(warna, (86, 46, 48), np.clip((0.022 - r) / 0.008, 0, 1) * (1 - w))

        # garis mulut: dari hidung turun, lalu ke belakang di kedua sisi
        jarak = _segmen(Pt, *self.mulut)
        for jalur in self.mulut_sisi:
            for i in range(len(jalur) - 1):
                jarak = np.minimum(jarak, _segmen(Pt, jalur[i], jalur[i + 1]))
        warna = campur(warna, (140, 108, 106), np.clip((0.015 - jarak) / 0.009, 0, 1) * np.clip(1 - 2.5 * w, 0, 1))

        # titik akar kumis pada bantalan moncong
        for s in (-1, 1):
            for bx, by in ((0.1, -0.3), (0.15, -0.295), (0.11, -0.33), (0.165, -0.325)):
                r = np.hypot(x - s * bx, yt - by) + 10 * (z < 0.3)
                warna = campur(warna, (150, 122, 116), np.clip((0.011 - r) / 0.005, 0, 1) * (1 - w))

        # mata: diambil dari mata pada foto, menempel pada bola mata
        for i, (bx, by, _, _) in enumerate(u["bola"]):
            mendatar, tegak, e = self._mata(P, i)
            bobot = np.clip((1.35 - e) / 0.35, 0, 1)
            isi = ambil(rgbf, bx + mendatar * 0.93 * self.s, by - tegak * self.s)
            warna = warna + (isi - warna) * bobot[:, None]
            w = np.maximum(w, bobot)

        # bayangan lembut di bawah dagu
        warna = warna * (1 - 0.1 * np.clip((-N[:, 1] - 0.3) / 0.5, 0, 1) * (y < -0.3))[:, None]
        return np.clip(warna, 0, 255), w

    # ---------------- bulu pada kepala
    def bulu(self, v):
        """Panjang (satuan h) dan arah bulu untuk verteks kepala (v dalam satuan model)."""
        P = self.lokal(v)
        x, y, z = P[:, 0], self.ke_cetak(P[:, 1]), P[:, 2]
        Pt = np.stack([x, y, z], 1)
        panjang = np.full(len(P), 0.065)
        depan = np.clip((z + 0.04) / 0.28, 0, 1)
        panjang = panjang * (1 - depan) + 0.02 * depan                        # wajah berbulu pendek
        pipi = (np.abs(x) > 0.55 * self.a) & (y < -0.05) & (z < 0.16)
        panjang[pipi] = 0.075
        panjang[(y < -0.38) & (z < 0.2)] = 0.07                               # bawah dagu dan leher
        profil = (np.abs(x) < 0.17) & (z > 0.2) & (y > -0.36) & (y < 0.2)    # batang hidung dan moncong
        panjang[profil] = 0.009
        panjang[(y < -0.34) & (z >= 0.15)] = 0.018                             # dagu
        panjang[np.linalg.norm(Pt - HIDUNG, axis=1) < 0.085] = 0
        for i in range(2):
            e = self._mata(P, i)[2]
            panjang[e < 1.5] = np.minimum(panjang[e < 1.5], 0.01)
            panjang[e < 1.05] = 0
        for jalur in self.mulut_sisi:
            for i in range(len(jalur) - 1):
                panjang[_segmen(Pt, jalur[i], jalur[i + 1]) < 0.02] = 0
        daun = self._daun(P)
        panjang[daun] = np.where(P[daun, 2] < -0.2, 0.032, 0.007)             # telinga tipis, dalamnya bersih
        arah = Pt - HIDUNG
        arah[daun] = [0.0, 1.0, -0.15]
        return panjang * self.h, arah

    def kumis(self, benih=4):
        """Helai kumis sebagai pita runcing: (titik (n,3) satuan model, segitiga)."""
        rng = np.random.default_rng(benih)
        titik, muka = [], []

        def helai(akar, arah, panjang, lebar, turun):
            arah = arah / np.linalg.norm(arah)
            sisi = np.cross(arah, [0, 0, 1.0])
            sisi /= np.linalg.norm(sisi)
            n, awal = 7, len(titik)
            for i in range(n):
                t = i / (n - 1)
                p = akar + arah * panjang * t + np.array([0, -turun * t * t, -0.06 * t * t])
                r = lebar * (1 - 0.85 * t) / 2
                titik.extend([p - sisi * r, p + sisi * r])
            for i in range(n - 1):
                k = awal + 2 * i
                muka.extend([[k, k + 1, k + 3], [k, k + 3, k + 2], [k + 1, k, k + 3], [k + 3, k, k + 2]])

        for s in (-1, 1):
            for i in range(8):
                akar = self._tempel(np.array([s * (0.1 + 0.07 * (i % 3) / 2), self.ke_model(-0.29 - 0.012 * (i % 4)), 0.42]))
                arah = np.array([s * (0.8 + 0.2 * rng.random()), 0.26 - 0.07 * i + 0.05 * rng.random(), 0.3])
                helai(akar, arah, 0.28 + 0.18 * rng.random(), 0.0045, 0.05 + 0.08 * rng.random())
            t = self.telinga[0 if s < 0 else 1]
            for i in range(16):                                         # rumbai dalam telinga
                akar = t["A"] + (t["B"] - t["A"]) * (0.12 + 0.55 * rng.random()) + np.array([0, 0.03, -0.07])
                arah = t["T"] - akar + rng.normal(0, 0.12, 3) + np.array([0, 0, 0.3])
                helai(akar, arah, 0.09 + 0.1 * rng.random(), 0.0045, -0.02)
            for i in range(3):                                          # alis
                akar = self._tempel(np.array([s * (self.ex - 0.05 + 0.04 * i), Y_MATA + 1.25 * self.rm, 0.36]))
                helai(akar, np.array([s * (0.35 + 0.15 * i), 0.8, 0.45]), 0.11 + 0.05 * rng.random(), 0.0035, -0.01)
        return np.array(titik) * self.h + self.pusat, np.array(muka)


def lukis(kepala, v, q, normal, rgb, topeng, warna_bulu, warna_badan, dekat_badan, T):
    """Tekstur kepala T x T berisi 6 petak proyeksi, dan UV (0..1) tiap sudut quad kepala.

    dekat_badan(P): 0..1, seberapa dekat titik dengan badan (warna dilebur ke bulu badan).
    """
    L = kepala.lokal(v)
    pusat = L[q].mean(1)
    n = np.cross(L[q][:, 2] - L[q][:, 0], L[q][:, 3] - L[q][:, 1])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    lo, hi = L[q].reshape(-1, 3).min(0) - 0.01, L[q].reshape(-1, 3).max(0) + 0.01
    lw, lh = T // 3, T // 2
    utama = np.abs(n).argmax(1)
    tanda = n[np.arange(len(q)), utama] >= 0
    uv = np.zeros((len(q), 4, 2))
    pos, nor = np.zeros((T, T, 3), np.float32), np.zeros((T, T, 3), np.float32)
    isi = np.zeros((T, T), bool)
    sumbu_petak = {0: (2, 1), 1: (0, 2), 2: (0, 1)}
    for sumbu in range(3):
        i, j = sumbu_petak[sumbu]
        for positif in (True, False):
            petak = sumbu * 2 + (0 if positif else 1)
            pilih = np.flatnonzero((utama == sumbu) & (tanda == positif))
            if not len(pilih):
                continue
            ox, oy = (petak % 3) * lw, (petak // 3) * lh
            sudut = L[q[pilih]]
            px = ox + 3 + (sudut[..., i] - lo[i]) / (hi[i] - lo[i]) * (lw - 6)
            py = oy + 3 + (hi[j] - sudut[..., j]) / (hi[j] - lo[j]) * (lh - 6)
            uv[pilih] = np.stack([px / T, py / T], -1)
            # yang paling luar digambar terakhir
            urut = np.argsort(pusat[pilih, sumbu] * (1 if positif else -1))
            for k in urut:
                for tri in ((0, 1, 2), (0, 2, 3)):
                    ax, ay = px[k, tri], py[k, tri]
                    x0, x1 = int(ax.min()) - 1, int(ax.max()) + 2
                    y0, y1 = int(ay.min()) - 1, int(ay.max()) + 2
                    luas = (ax[1] - ax[0]) * (ay[2] - ay[0]) - (ax[2] - ax[0]) * (ay[1] - ay[0])
                    if abs(luas) < 1e-6:
                        continue
                    gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
                    b1 = ((gx - ax[0]) * (ay[2] - ay[0]) - (ax[2] - ax[0]) * (gy - ay[0])) / luas
                    b2 = ((ax[1] - ax[0]) * (gy - ay[0]) - (gx - ax[0]) * (ay[1] - ay[0])) / luas
                    b0 = 1 - b1 - b2
                    di = (b0 > -0.08) & (b1 > -0.08) & (b2 > -0.08)
                    if not di.any():
                        continue
                    bob = np.stack([b0[di], b1[di], b2[di]], 1)
                    yy, xx = (gy[di]).astype(int), (gx[di]).astype(int)
                    idx = q[pilih[k]][list(tri)]
                    pos[yy, xx] = bob @ L[idx]
                    nor[yy, xx] = bob @ normal[idx]
                    isi[yy, xx] = True

    P, N = pos[isi].astype(float), nor[isi].astype(float)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    warna, w = kepala.warnai(P, N, rgb, topeng, warna_bulu)
    leher = dekat_badan(P) * (1 - w)
    warna = warna + (np.asarray(warna_badan) - warna) * leher[:, None]
    gambar = np.zeros((T, T, 3), np.float32)
    gambar[:] = warna_bulu
    gambar[isi] = warna
    rng = np.random.default_rng(8)
    serat = cv2.GaussianBlur(rng.standard_normal((T, T)).astype(np.float32), (0, 0), 0.9, sigmaY=2.5)
    gambar *= 1 + (serat / max(float(serat.std()), 1e-6) * 0.018)[..., None]
    _, (iy, ix) = ndimage.distance_transform_edt(~isi, return_indices=True)     # isi tepi petak
    return np.clip(gambar[iy, ix], 0, 255).astype(np.uint8), uv
