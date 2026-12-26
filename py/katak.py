"""Cetakan katak tampak depan (tanpa AI).

Dari satu foto depan diambil: letak dan ukuran kedua mata, garis mulut, garis luar, dan ujung tiap jari.
Badan dibentuk dari cetakan anatomi katak duduk (kepala lebar, mata menonjol, kantung leher, perut,
punggung, dua kaki depan berjari empat, dua kaki belakang terlipat berjari lima) yang disetel ke ukuran
tersebut. Permukaan yang terlihat di foto memakai foto; sisanya meneruskan warna di sekitarnya dengan
corak kulit katak.

Satuan cetakan: jarak antar mata = 1. X ke kanan gambar, Y ke atas (tanah = 0), Z ke arah kamera.
Kamera foto memandang agak menunduk, sehingga baris pada foto = tanah + MIRING * Z - Y.
"""

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

import gerak
import mesher
import perkiraan

MIRING = 0.42           # kemiringan di dekat tanah (telapak); di atasnya hampir datar supaya wajah tidak gepeng
MIRING_ATAS = 0.08
KEPALA, LEHER, PERUT, PUNGGUNG, MATA_A, MATA_B, LENGAN_A, LENGAN_B, TANGAN_A, TANGAN_B, \
    PAHA_A, PAHA_B, TAPAK_A, TAPAK_B, BAWAH_A, BAWAH_B, BETIS_A, BETIS_B = range(18)
NAMA_BAGIAN = 18                 # tiap tulang anggota badan punya bagian sendiri supaya lipatan tidak terpelintir


# ---------------------------------------------------------------- ukuran pada foto
def _mata(rgb, mask, x0, y0, x1, y1):
    """Dua pupil (bercak gelap seukuran di bagian atas), lalu lingkar bola matanya."""
    terang = rgb.max(2).astype(np.float32)
    atas = mask & (np.arange(mask.shape[0])[:, None] < y0 + 0.5 * (y1 - y0))
    luas = float(mask.sum())
    terbaik, nilai = None, 0.0
    for ambang in (45, 65, 90):
        gelap = ndimage.binary_opening((terang < ambang) & atas, np.ones((3, 3)))
        label, n = ndimage.label(gelap)
        calon = []
        for i, kotak in enumerate(ndimage.find_objects(label), 1):
            isi = label[kotak] == i
            h, w = isi.shape
            a = int(isi.sum())
            if 0.0008 * luas < a < 0.035 * luas and 0.55 < w / h < 1.9 and a > 0.55 * w * h:
                ys, xs = np.nonzero(isi)
                calon.append((kotak[1].start + xs.mean(), kotak[0].start + ys.mean(), a))
        for i, p in enumerate(calon):
            for q in calon[i + 1:]:
                ki, ka = sorted((p, q))
                dx, dy = ka[0] - ki[0], ka[1] - ki[1]
                rasio = min(p[2], q[2]) / max(p[2], q[2])
                if not 0.18 * (x1 - x0) < dx < 0.8 * (x1 - x0) or abs(dy) > 0.35 * dx or rasio < 0.35:
                    continue
                s = (p[2] + q[2]) * rasio
                if s > nilai:
                    terbaik, nilai = (ki, ka), s
        if terbaik:
            break
    if terbaik is None:
        r = 0.075 * (x1 - x0)
        y = y0 + 0.14 * (y1 - y0)
        return [(x0 + 0.34 * (x1 - x0), y, r), (x0 + 0.66 * (x1 - x0), y, r)], False

    r_, g_, b_ = (rgb[..., i].astype(np.float32) for i in range(3))
    kulit = (g_ > 1.1 * r_) & (g_ > 1.05 * b_) & (g_ > 50)
    bukan = ndimage.binary_opening(mask & ~kulit, np.ones((3, 3)))
    label, _ = ndimage.label(bukan)
    bola = []
    for x, y, a in terbaik:
        rp = float(np.sqrt(a / np.pi))
        yy, xx = np.ogrid[:mask.shape[0], :mask.shape[1]]
        dekat = (xx - x) ** 2 + (yy - y) ** 2 <= (2.3 * rp) ** 2
        ke = label[int(y), int(x)]
        cx, cy, R = x, y, 1.75 * rp
        if ke:
            ys, xs = np.nonzero((label == ke) & dekat)
            lebar, tinggi = np.ptp(xs) / 2, np.ptp(ys) / 2
            R2 = (lebar + tinggi) / 2
            if 1.25 * rp < R2 < 2.2 * rp:
                cx, cy, R = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, R2
        bola.append((float(cx), float(cy), float(R)))
    return bola, True


def _garis_mulut(abu, mask, cx, ey, d):
    """Lengkung tergelap yang mendatar di bawah mata (jalur termurah dari kiri ke kanan)."""
    H, W = abu.shape
    kol = np.arange(max(int(cx - 0.7 * d), 0), min(int(cx + 0.7 * d), W - 1))
    baris = np.arange(max(int(ey + 0.3 * d), 0), min(int(ey + 0.72 * d), H - 1))
    if len(kol) < 10 or len(baris) < 5:
        return np.stack([kol, np.full(len(kol), ey + 0.46 * d)], 1)
    halus = cv2.GaussianBlur(abu, (0, 0), 1.0)
    lembah = cv2.GaussianBlur(abu, (0, 0), 0.025 * d, sigmaY=0.025 * d) - halus
    biaya = -lembah[np.ix_(baris, kol)] + 40.0 * ~mask[np.ix_(baris, kol)]
    n, m = biaya.shape
    total, asal = biaya[:, 0].copy(), np.zeros((n, m), int)
    for j in range(1, m):
        pilihan = np.stack([np.roll(total, k) + abs(k) * 1.5 for k in (-2, -1, 0, 1, 2)])
        for k, (lo, hi) in zip((-2, -1, 0, 1, 2), ((n - 2, n), (n - 1, n), (0, 0), (0, 1), (0, 2))):
            pilihan[k + 2, lo:hi] = 1e9
        terbaik = pilihan.argmin(0)
        asal[:, j] = np.clip(np.arange(n) - (terbaik - 2), 0, n - 1)
        total = pilihan[terbaik, np.arange(n)] + biaya[:, j]
    i = int(total.argmin())
    jalur = np.zeros(m, int)
    for j in range(m - 1, -1, -1):
        jalur[j] = i
        i = asal[i, j]
    return np.stack([kol, baris[jalur]], 1).astype(float)


def _jari(mask, cx, ey, d):
    """Jari = bagian tipis di bawah. Hasil per anggota badan: pangkal dan daftar ujung (piksel foto)."""
    k = int(max(0.28 * d, 5)) | 1
    tebal = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    tipis = mask & ~tebal
    label, n = ndimage.label(tipis)
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    tepi_tebal = cv2.dilate(tebal.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    kumpulan = {}
    for i, kotak in enumerate(ndimage.find_objects(label), 1):
        ys, xs = np.nonzero(label[kotak] == i)
        ys, xs = ys + kotak[0].start, xs + kotak[1].start
        if len(ys) < 0.006 * d * d or ys.mean() < ey + 0.8 * d:
            continue
        sisi = -1 if xs.mean() < cx else 1
        jenis = "blk" if abs(xs.mean() - cx) > 1.05 * d else "depan"
        kumpulan.setdefault((jenis, sisi), []).append((ys, xs))
    hasil = {}
    for (jenis, sisi), daftar in kumpulan.items():
        ys, xs = (np.concatenate([a[i] for a in daftar]) for i in (0, 1))
        menempel = tepi_tebal[ys, xs]
        if not menempel.any():
            continue
        pangkal = np.array([xs[menempel].mean(), ys[menempel].mean()])
        P = np.stack([xs, ys], 1).astype(float)
        jauh = np.linalg.norm(P - pangkal, axis=1)
        ujung = []
        for i in np.argsort(-jauh):
            if jauh[i] < 0.2 * d or len(ujung) >= (4 if jenis == "depan" else 5):
                break
            if all(np.linalg.norm(P[i] - q) > 0.2 * d for q, _ in ujung):
                dekat = np.linalg.norm(P - P[i], axis=1) < 0.13 * d
                r = float(np.clip(dt[ys[dekat], xs[dekat]].max(), 0.045 * d, 0.08 * d))
                arah = (pangkal - P[i]) / max(np.linalg.norm(pangkal - P[i]), 1e-6)
                ujung.append((P[i] + arah * r, r))
        hasil[(jenis, sisi)] = dict(pangkal=pangkal, ujung=ujung)
    return hasil


def _lubang_hidung(abu, mask, bola, d):
    """Sepasang bintik gelap kecil di moncong, di antara mata dan mulut, setangkup terhadap sumbu kepala
    (kepala boleh miring: sumbu diambil dari garis antar mata)."""
    beda = cv2.GaussianBlur(abu, (0, 0), 0.07 * d) - cv2.GaussianBlur(abu, (0, 0), 0.018 * d)
    H, W = abu.shape
    beda = np.where(mask, beda, -50.0)
    for x, y, R in bola:                                    # pinggiran mata bukan lubang hidung
        yy, xx = np.ogrid[:H, :W]
        beda[(xx - x) ** 2 + (yy - y) ** 2 < (1.2 * R) ** 2] = -50.0
    a, b = np.array(bola[0][:2]), np.array(bola[1][:2])
    tengah, kanan = (a + b) / 2, (b - a) / max(np.linalg.norm(b - a), 1e-6)
    bawah = np.array([-kanan[1], kanan[0]])
    k = max(3, int(0.09 * d)) | 1                           # kepala sedikit menoleh: tidak persis setangkup
    dekat = cv2.dilate(beda.astype(np.float32), np.ones((k, k), np.uint8))       # toleransi kecil
    u, v = np.meshgrid(np.arange(0.09 * d, 0.3 * d, 2.0), np.arange(0.08 * d, 0.3 * d, 2.0))
    nilai, titik = [], []
    for s in (-1, 1):
        P = tengah + (s * u)[..., None] * kanan + v[..., None] * bawah
        xi = np.clip(P[..., 0].round().astype(int), 0, W - 1)
        yi = np.clip(P[..., 1].round().astype(int), 0, H - 1)
        nilai.append(dekat[yi, xi])
        titik.append(P)
    jumlah = np.minimum(nilai[0], nilai[1]) * 2 + np.maximum(nilai[0], nilai[1])
    i = np.unravel_index(int(jumlah.argmax()), jumlah.shape)
    if min(nilai[0][i], nilai[1][i]) < 7:
        return []
    # sisi yang paling jelas dipakai sebagai patokan, sisi lain dicerminkan (kilap sering menutupi salah satu)
    j = int(nilai[1][i] > nilai[0][i])
    x, y = titik[j][i].round().astype(int)
    r = k // 2
    petak = beda[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1]
    dy, dx = np.unravel_index(int(petak.argmax()), petak.shape)
    nyata = np.array([max(x - r, 0) + dx, max(y - r, 0) + dy], float)
    cermin = nyata - 2 * ((nyata - tengah) @ kanan) * kanan
    return [tuple(map(float, nyata)), tuple(map(float, cermin))]


def ukur(rgba):
    mask = rgba[..., 3] > 127
    rgb = mesher.rembes(rgba)
    ys, xs = np.nonzero(mask)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    bola, terbaca = _mata(rgb, mask, x0, y0, x1, y1)
    d = float(np.hypot(bola[1][0] - bola[0][0], bola[1][1] - bola[0][1]))
    cx, ey = (bola[0][0] + bola[1][0]) / 2, (bola[0][1] + bola[1][1]) / 2
    abu = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mulut = _garis_mulut(abu, mask, cx, ey, d)
    return dict(rgb=rgb, mask=mask, bola=bola, terbaca=terbaca, d=d, cx=float(cx), ey=float(ey),
                mulut=mulut, jari=_jari(mask, cx, ey, d), kotak=(x0, y0, x1, y1),
                hidung=_lubang_hidung(abu, mask, bola, d))


def _miring(Y):
    return MIRING + (MIRING_ATAS - MIRING) * np.clip(Y / 0.6, 0, 1)


def _tinggi(dasar, z):
    """Y yang memenuhi Y = dasar + _miring(Y) * z (dasar = tanah - baris foto)."""
    y = dasar + 0.2 * z
    for _ in range(12):
        y = dasar + _miring(y) * z
    return y


# ---------------------------------------------------------------- bentuk
def _lonjong(P, c, r):
    q = np.sqrt((((P - c) / r) ** 2).sum(1))
    return (1 - q) * min(r)


def _kelopak(P, c, R, g):
    return np.minimum(R - np.linalg.norm(P - c, axis=1), R * 0.22 - (P - c) @ g)


def _bentuk(P, prim):
    if prim[0] == "E":
        return _lonjong(P, prim[1], prim[2])
    if prim[0] == "L":
        return _kelopak(P, *prim[1:])
    return _kapsul(P, *prim[1:])


def _kapsul(P, a, b, ra, rb):
    ab = b - a
    t = np.clip((P - a) @ ab / max(float(ab @ ab), 1e-12), 0, 1)
    return ra + (rb - ra) * t - np.linalg.norm(P - a - t[:, None] * ab, axis=1)


class Katak:
    def __init__(self, u):
        self.u = u
        d, cx, ey = u["d"], u["cx"], u["ey"]
        jari = u["jari"]
        bawah = [q[1] + r for (jenis, _), j in jari.items() if jenis == "depan" for q, r in j["ujung"]]
        paling_bawah = max(bawah) if bawah else ey + 1.95 * d
        self.tanah = paling_bawah / d - MIRING * 0.62            # baris foto (satuan d) saat Z = 0 di tanah
        self.bagian = [[] for _ in range(NAMA_BAGIAN)]
        self.sendi, self.ujung = {}, {}
        self.mata = []

        def W(x, baris, z):                                       # x, baris relatif titik tengah mata (satuan d)
            # kemiringan kamera hanya berarti untuk bagian depan; yang di belakang tidak boleh tenggelam ke tanah
            return np.array([x, _tinggi(self.tanah - (ey / d + baris), max(z, -0.15)), z])

        def dari_foto(titik, z):
            return np.array([(titik[0] - cx) / d, _tinggi(self.tanah - titik[1] / d, z), z])

        def E(bag, c, r):
            self.bagian[bag].append(("E", np.asarray(c, float), np.asarray(r, float)))

        def K(bag, a, b, ra, rb):
            self.bagian[bag].append(("K", np.asarray(a, float), np.asarray(b, float), ra, rb))

        # lebar kepala dari garis mulut dan garis luar
        baris_mulut = float(np.median(u["mulut"][:, 1]))
        self.mulut_baris = (baris_mulut - ey) / d
        kol = np.flatnonzero(u["mask"][int(np.clip(baris_mulut, 0, u["mask"].shape[0] - 1))])
        setengah = (kol.max() - kol.min()) / 2 / d if len(kol) else 0.75
        a = float(np.clip(setengah, 0.66, 0.78))
        mm = float(np.clip(self.mulut_baris, 0.36, 0.62))

        E(KEPALA, W(0, mm - 0.14, -0.02), (a * 0.98, 0.36, 0.52))
        E(KEPALA, W(0, mm - 0.13, 0.18), (a * 0.84, 0.23, 0.45))          # moncong
        E(KEPALA, W(0, mm + 0.05, 0.10), (a * 0.97, 0.15, 0.47))          # rahang
        K(KEPALA, W(-0.42, 0.08, -0.08), W(0.42, 0.08, -0.08), 0.15, 0.15)
        E(KEPALA, W(0, 0.17, -0.20), (0.46, 0.21, 0.36))                  # ubun-ubun membulat
        # badan dari samping berbentuk baji: tebal di dada, mengecil ke belakang, perut tidak menggantung
        E(LEHER, W(0, mm + 0.29, 0.00), (a * 0.88, 0.33, 0.39))
        E(LEHER, W(0, 0.91, -0.05), (0.62, 0.37, 0.36))
        E(PERUT, W(0.03, 1.20, -0.08), (0.67, 0.34, 0.31))
        E(PERUT, W(0.02, 0.94, -0.40), (0.57, 0.31, 0.42))
        for baris, z, r in ((0.40, -0.27, (0.50, 0.27, 0.32)), (0.62, -0.42, (0.58, 0.32, 0.38)),
                            (0.81, -0.68, (0.55, 0.31, 0.38)), (1.00, -0.95, (0.47, 0.26, 0.35)),
                            (1.12, -1.18, (0.35, 0.21, 0.29))):
            E(PUNGGUNG, W(0, baris, z), r)                                  # punggung melandai ke pangkal paha

        def di_punggung(x, baris, z):
            """Titik tepat di kulit punggung di atas (x, z), supaya rigi menempel dan tidak menjadi rak."""
            t = W(x, baris, z)
            y = np.linspace(t[1] - 0.25, t[1] + 0.6, 171)
            P = np.stack([np.full(len(y), x), y, np.full(len(y), t[2])], 1)
            isi = np.flatnonzero(self.isi(P, (KEPALA, LEHER, PERUT, PUNGGUNG)) > 0)
            return np.array([x, y[isi[-1]] - 0.012, t[2]]) if len(isi) else t

        for s in (-1, 1):                                                   # dua rigi sisi punggung
            rigi = [di_punggung(s * x, baris, z) for x, baris, z in
                    ((0.34, 0.36, -0.34), (0.36, 0.50, -0.56), (0.35, 0.68, -0.78), (0.28, 0.86, -1.00),
                     (0.18, 1.04, -1.18))]
            for i, (a, b) in enumerate(zip(rigi, rigi[1:])):
                K(PUNGGUNG, a, b, (0.03, 0.04, 0.04, 0.035)[i], (0.04, 0.04, 0.035, 0.026)[i])

        # mata: bola menonjol dan kelopak belakangnya
        for i, (mx, my, R) in enumerate(u["bola"]):
            s = -1 if i == 0 else 1
            r = float(np.clip(R / d, 0.13, 0.23))
            c = dari_foto((mx, my), 0.10)
            g = np.array([s * 0.55, 0.12, 0.83])
            g /= np.linalg.norm(g)
            self.mata.append((c, g, r, (mx, my), R))
            E(MATA_A + i, c, (r, r, r))
            self.bagian[MATA_A + i].append(("L", c, r * 1.2, g))           # kelopak: cangkang di belakang mata
            K(MATA_A + i, c - g * r * 0.45 + [0, -r * 0.3, 0], c + [-s * r * 0.6, -r * 1.1, -r * 0.7],
              r * 0.9, r * 0.85)

        for i, s in enumerate((-1, 1)):
            huruf = "AB"[i]
            # ---------- kaki depan
            j = jari.get(("depan", s))
            if j and len(j["ujung"]) >= 2:
                pangkal = j["pangkal"]
                ujung = j["ujung"]
            else:
                pangkal = np.array([cx + s * 0.74 * d, (self.tanah + MIRING * 0.35) * d - 0.1 * d])
                ujung = [(np.array([pangkal[0] + dx * d, paling_bawah - 0.08 * d]), 0.065 * d)
                         for dx in (-0.3, -0.05, 0.22, 0.42 * s)]
            z_telapak = float(np.clip((pangkal[1] / d - self.tanah + 0.11) / MIRING, 0.15, 0.5))
            telapak = dari_foto(pangkal, z_telapak)
            telapak[1] = max(telapak[1], 0.09)
            wx = (pangkal[0] - cx) / d
            pergelangan = W(wx - s * 0.03, (pangkal[1] - ey) / d - 0.16, z_telapak - 0.08)
            pergelangan[1] = max(pergelangan[1], 0.2)
            bahu = W(s * 0.60, 0.86, -0.08)
            siku = W(wx + s * 0.13 if abs(wx) > 0.5 else s * 0.9, 0.98, -0.02)
            K(LENGAN_A + i, bahu, siku, 0.19, 0.165)
            K(BAWAH_A + i, siku, pergelangan, 0.17, 0.115)
            K(TANGAN_A + i, pergelangan, telapak, 0.11, 0.095)
            self._jari(TANGAN_A + i, telapak, ujung, dari_foto, K, E)
            self.sendi.update({f"kaki_depan{huruf}0": bahu, f"kaki_depan{huruf}1": siku})
            self.ujung[f"kaki_depan{huruf}1"] = pergelangan

            # ---------- kaki belakang terlipat
            j = jari.get(("blk", s))
            if j and len(j["ujung"]) >= 1:
                pangkal = j["pangkal"]
                ujung = j["ujung"]
            else:
                pangkal = np.array([cx + s * 1.35 * d, (self.tanah - 0.12) * d])
                ujung = [(pangkal + np.array([s * dx, dy]) * d, 0.06 * d)
                         for dx, dy in ((0.3, -0.02), (0.22, 0.07), (0.05, 0.1))]
            baris_lutut = int(np.clip(ey + 1.08 * d, 0, u["mask"].shape[0] - 1))
            kol = np.flatnonzero(u["mask"][baris_lutut])
            tepi = ((kol.min() if s < 0 else kol.max()) - cx) / d if len(kol) else s * 1.45
            lx = s * float(np.clip(abs(tepi) - 0.2, 0.95, 1.55))
            pinggul = W(s * 0.34, 1.12, -1.15)
            lutut = W(lx, 0.98, -0.42)
            z_tapak = float(np.clip((pangkal[1] / d - self.tanah + 0.1) / MIRING, -0.45, 0.2))
            tumit = W(s * float(np.clip(abs(lx) - 0.2, 0.85, 1.25)), (pangkal[1] - ey) / d - 0.02, z_tapak - 0.95)
            tumit[1] = max(tumit[1], 0.17)
            telapak = dari_foto(pangkal, z_tapak)
            telapak[1] = max(telapak[1], 0.08)
            K(PAHA_A + i, pinggul, lutut, 0.25, 0.18)
            K(BETIS_A + i, lutut, tumit, 0.18, 0.13)
            K(TAPAK_A + i, tumit, telapak, 0.135, 0.105)
            self._jari(TAPAK_A + i, telapak, ujung, dari_foto, K, E)
            self.sendi.update({f"kaki_blk{huruf}0": pinggul, f"kaki_blk{huruf}1": lutut,
                               f"kaki_blk{huruf}2": tumit})
            self.ujung[f"kaki_blk{huruf}2"] = telapak

        self.sendi["akar"] = W(0, 1.1, -0.75)
        self.sendi["leher0"] = W(0, 0.85, -0.4)
        self.sendi["leher1"] = W(0, mm - 0.1, -0.1)
        self.ujung["leher1"] = W(0, mm - 0.14, 0.6)

    def _jari(self, bag, telapak, ujung, dari_foto, K, E):
        d = self.u["d"]
        for titik, r_px in ujung:
            r = r_px / d
            z = float(np.clip((r * 0.8 + titik[1] / d - self.tanah) / MIRING, -0.8, 0.85))
            T = dari_foto(titik, z)
            T[1] = max(T[1], r * 0.7)
            tengah = (telapak + T) / 2 + [0, 0.035, 0]
            K(bag, telapak, tengah, 0.082, 0.056)
            K(bag, tengah, T, 0.056, 0.042)
            E(bag, T, (r * 1.3, r * 0.85, r * 1.3))                        # bantalan lengket

    # ---------------- medan jarak
    def nilai_bagian(self, P, bag):
        hasil = np.full(len(P), -9.0)
        for prim in self.bagian[bag]:
            f = _bentuk(P, prim)
            np.maximum(hasil, f, out=hasil)
        return hasil

    def kotak(self, aktif=None):
        lo, hi = np.full(3, 9.0), np.full(3, -9.0)
        for bag, daftar in enumerate(self.bagian):
            if aktif is not None and bag not in aktif:
                continue
            for prim in daftar:
                if prim[0] == "L":
                    lo, hi = np.minimum(lo, prim[1] - prim[2]), np.maximum(hi, prim[1] + prim[2])
                elif prim[0] == "E":
                    lo, hi = np.minimum(lo, prim[1] - prim[2]), np.maximum(hi, prim[1] + prim[2])
                else:
                    r = max(prim[3], prim[4])
                    lo = np.minimum(lo, np.minimum(prim[1], prim[2]) - r)
                    hi = np.maximum(hi, np.maximum(prim[1], prim[2]) + r)
        lo[1] = max(lo[1], -0.02)                                    # alas rata
        return lo - 0.03, hi + 0.03

    def isi(self, P, aktif=None):
        hasil = np.full(len(P), -9.0)
        for bag, daftar in enumerate(self.bagian):
            if aktif is not None and bag not in aktif:
                continue
            for prim in daftar:
                if prim[0] in "EL":
                    c, r = prim[1], prim[2]
                    lo, hi = c - r - 0.15, c + r + 0.15
                else:
                    r = max(prim[3], prim[4]) + 0.15
                    lo, hi = np.minimum(prim[1], prim[2]) - r, np.maximum(prim[1], prim[2]) + r
                dekat = np.flatnonzero(((P > lo) & (P < hi)).all(1))
                if not len(dekat):
                    continue
                Q = P[dekat]
                f = _bentuk(Q, prim)
                lunak = 0.012 if bag in (TANGAN_A, TANGAN_B, TAPAK_A, TAPAK_B) else \
                    0.03 if bag in (MATA_A, MATA_B, LENGAN_A, LENGAN_B, PAHA_A, PAHA_B, BAWAH_A, BAWAH_B, BETIS_A, BETIS_B) else 0.13
                lama = hasil[dekat]
                h = np.clip(0.5 + 0.5 * (f - lama) / lunak, 0, 1)
                hasil[dekat] = lama * (1 - h) + f * h + lunak * h * (1 - h) * 0.5
        return np.minimum(hasil, P[:, 1] + 0.0)                      # tidak menembus tanah

    def medan(self, res, aktif=None, tinggi=2.0):
        lo, hi = self.kotak(aktif)
        s = tinggi / res * 1.6
        n = np.ceil((hi - lo) / s).astype(int) + 3
        asal = lo - s
        sumbu = [asal[i] + np.arange(n[i]) * s for i in range(3)]
        F = np.empty(n, np.float32)
        for i in range(n[0]):                                        # per irisan agar hemat memori
            Y, Z = np.meshgrid(sumbu[1], sumbu[2], indexing="ij")
            P = np.stack([np.full(Y.size, sumbu[0][i]), Y.ravel(), Z.ravel()], 1)
            F[i] = self.isi(P, aktif).reshape(n[1], n[2])
        return F, asal, s

    # ---------------- foto
    def ke_foto(self, P):
        u = self.u
        return u["cx"] + P[:, 0] * u["d"], (self.tanah + _miring(P[:, 1]) * P[:, 2] - P[:, 1]) * u["d"]


class _Kelompok:
    """Sebagian bagian sebagai satu jaring tertutup sendiri."""

    def __init__(self, k, aktif):
        self.k, self.aktif = k, aktif

    def medan(self, res):
        lo, hi = self.k.kotak(self.aktif)
        return self.k.medan(res, self.aktif, max(float((hi - lo).max()), 0.3))


def _jaring(k, target, lapor):
    """Badan satu jaring; paha, betis, dan telapak belakang jaring terpisah, supaya saat kaki terentang
    tiap ruas tetap utuh (tidak terpelintir)."""
    badan = [b for b in range(NAMA_BAGIAN) if b not in (PAHA_A, PAHA_B, BETIS_A, BETIS_B, TAPAK_A, TAPAK_B)]
    kelompok = [badan] + [[b] for b in (PAHA_A, PAHA_B, BETIS_A, BETIS_B, TAPAK_A, TAPAK_B)]
    jatah = (0.64, 0.075, 0.075, 0.045, 0.045, 0.06, 0.06)
    V, Q, G = [], [], []
    awal = 0
    for i, (aktif, bagi) in enumerate(zip(kelompok, jatah)):
        v, q = mesher.bangun_mesh(_Kelompok(k, aktif), max(int(target * bagi), 120), 1)
        V.append(v)
        Q.append(q + awal)
        G.append(np.full(len(v), i))
        awal += len(v)
        lapor("Membentuk badan dan ruas kaki...", 35 + i * 3)
    v = np.concatenate(V)
    v[:, 1] = np.maximum(v[:, 1], 0.0)
    return v, np.concatenate(Q), np.concatenate(G), kelompok


# ---------------------------------------------------------------- warna
def _ambil(peta, kol, bar):
    kol, bar = (np.asarray(t, np.float32).reshape(-1, 1) for t in (kol, bar))
    return np.concatenate([
        cv2.remap(peta, kol[i:i + 30000], bar[i:i + 30000], cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_REPLICATE).reshape(len(kol[i:i + 30000]), -1)
        for i in range(0, len(kol), 30000)])


def _kedalaman(k, v, tri):
    """Peta Z terdepan per piksel foto, dari titik-titik rapat pada tiap segitiga."""
    H, W = k.u["mask"].shape
    n = 10
    bary = np.array([(i, j, n - i - j) for i in range(n + 1) for j in range(n + 1 - i)], np.float32) / n
    peta = np.full(H * W, -9.0, np.float32)
    for awal in range(0, len(tri), 6000):
        P = np.einsum("sc,tcx->tsx", bary, v[tri[awal:awal + 6000]]).reshape(-1, 3)
        kol, bar = k.ke_foto(P)
        kol, bar = np.round(kol).astype(int), np.round(bar).astype(int)
        di = (kol >= 0) & (kol < W) & (bar >= 0) & (bar < H)
        np.maximum.at(peta, bar[di] * W + kol[di], P[di, 2].astype(np.float32))
    return cv2.dilate(peta.reshape(H, W), np.ones((3, 3), np.uint8))


def _bising(P, skala, benih):
    """Bercak 3D halus (0 rata-rata) berukuran skala."""
    rng = np.random.default_rng(benih)
    kisi = rng.standard_normal((32, 32, 32)).astype(np.float32)
    Q = (P / skala) % 32
    return ndimage.map_coordinates(kisi, Q.T, order=1, mode="grid-wrap")


def _median(rgb, mask, pilih, cadangan):
    s = rgb[mask & pilih]
    return np.median(s, axis=0) if len(s) > 20 else np.asarray(cadangan, float)


KELOMPOK_WARNA = ([KEPALA, LEHER, PERUT, PUNGGUNG, MATA_A, MATA_B],
                  [LENGAN_A, BAWAH_A, TANGAN_A], [LENGAN_B, BAWAH_B, TANGAN_B],
                  [PAHA_A, BETIS_A, TAPAK_A], [PAHA_B, BETIS_B, TAPAK_B])


def _dari_foto(k, P, N, M, depan_z):
    """Warna foto, bobotnya, dan seberapa titik itu berada di bola mata."""
    u = k.u
    d, cx, ey = u["d"], u["cx"], u["ey"]
    rgb, mask = u["rgb"], u["mask"]
    H, W = mask.shape
    rgbf = rgb.astype(np.float32)
    kol, bar = k.ke_foto(P)

    pandang = np.array([0.0, 0.18, 1.0])
    pandang /= np.linalg.norm(pandang)
    zb = _ambil(depan_z, kol, bar)[:, 0]
    terlihat = np.clip(1 - (zb - P[:, 2] - 0.07) / 0.12, 0, 1)
    jarak = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
    badan_ = M[:, [KEPALA, LEHER, PERUT, PUNGGUNG, MATA_A, MATA_B]].sum(1)
    jari_ = M[:, [TANGAN_A, TANGAN_B, TAPAK_A, TAPAK_B]].sum(1)
    mata_ = np.zeros(len(P))                              # 1 = di permukaan bola mata
    for c, g, r, _, _ in k.mata:
        np.maximum(mata_, np.clip((1.22 * r - np.linalg.norm(P - c, axis=1)) / (0.1 * r), 0, 1), out=mata_)
    tepi_min = (0.018 + 0.017 * jari_) * d
    aman = np.clip((_ambil(jarak, kol, bar)[:, 0] - 0.006 * d) / tepi_min, 0, 1)
    hadap = np.clip((N @ pandang - 0.3 - 0.15 * mata_) / 0.38, 0, 1)
    foto = _ambil(rgbf, kol, bar)
    # permukaan yang menghadap ke atas atau miring hanya tergambar sebaris tipis di foto: kalau ditarik jadi
    # coreng, dan kilap lampunya menempel sebagai bercak putih. Di situ dipakai foto yang dilembutkan.
    halus_ = _ambil(cv2.GaussianBlur(rgbf, (0, 0), 0.04 * d), kol, bar)
    f = N @ pandang
    lembut = np.clip((0.75 - f) / 0.3, 0, 1) * (1 - mata_)
    foto = foto + (halus_ - foto) * lembut[:, None]
    atas = np.clip((0.66 - f) / 0.25, 0, 1) * np.clip((N[:, 1] - 0.2) / 0.3, 0, 1)
    pucat_kilap = np.clip((halus_.min(1) - 85) / 60, 0, 1) * np.clip((0.7 - f) / 0.2, 0, 1) \
        * np.clip((N[:, 1] - 0.15) / 0.3, 0, 1) * (1 - mata_)
    w = terlihat * aman * hadap * (1 - 0.9 * atas) * (1 - pucat_kilap)
    # bola mata: bagian yang menghadap kamera memakai foto utuh sampai ke tepinya (kalau dicampur dengan
    # mata buatan, pupilnya jadi dua)
    w_mata = terlihat * np.clip((f - 0.3) / 0.2, 0, 1) * (_ambil(jarak, kol, bar)[:, 0] > 0)
    w += (w_mata - w) * mata_
    return foto, w, mata_


def _porsi_kelompok(M):
    return np.stack([M[:, kel].sum(1) for kel in KELOMPOK_WARNA], 1)      # badan, kaki depan, kaki belakang


def acuan_isian(k, v, q, normal, porsi, depan_z):
    """Titik yang jelas terlihat di foto, dikumpulkan dari SELURUH permukaan, satu pohon per kelompok.
    Harus sekali untuk semua petak: kalau tiap potongan petak mencari acuan sendiri, warnanya belang."""
    t = np.array([0.12, 0.5, 0.88])
    a, b = (x.ravel() for x in np.meshgrid(t, t))
    bobot = np.stack([(1 - a) * (1 - b), a * (1 - b), a * b, (1 - a) * b], 1)
    P, N, M = (np.einsum("tc,qcx->qtx", bobot, x, optimize=True).reshape(-1, x.shape[-1])
               for x in (v[q], normal[q], porsi[q]))
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    foto, w, mata_ = _dari_foto(k, P, N, M, depan_z)
    kilap = (foto.max(1) > 185) & (foto.max(1) - foto.min(1) < 90)
    utama = _porsi_kelompok(M).argmax(1)
    hasil = []
    for g in range(len(KELOMPOK_WARNA)):
        yakin = np.flatnonzero((w > 0.75) & ~kilap & (mata_ == 0) & (utama == g))
        yakin = yakin[::max(1, len(yakin) // 20000)]
        hasil.append((cKDTree(P[yakin]), foto[yakin]) if len(yakin) >= 30 else None)
    return hasil


def warnai(k, P, N, M, depan_z, acuan):
    """Warna tiap titik (n, 3) dan bobot foto. M (n, NAMA_BAGIAN): porsi tiap bagian badan di titik itu."""
    u = k.u
    d, cx, ey = u["d"], u["cx"], u["ey"]
    rgb, mask = u["rgb"], u["mask"]
    H, W = mask.shape
    rgbf = rgb.astype(np.float32)
    foto, w, mata_ = _dari_foto(k, P, N, M, depan_z)
    badan_ = M[:, [KEPALA, LEHER, PERUT, PUNGGUNG, MATA_A, MATA_B]].sum(1)
    jari_ = M[:, [TANGAN_A, TANGAN_B, TAPAK_A, TAPAK_B]].sum(1)

    # warna acuan dari foto
    yy, xx = np.mgrid[0:H, 0:W]
    r_, g_, b_ = rgbf[..., 0], rgbf[..., 1], rgbf[..., 2]
    hijau = (g_ > 1.12 * r_) & (g_ > 1.1 * b_)
    punggung = _median(rgb, mask, hijau, (90, 140, 50))
    daerah_perut = (np.abs(xx - cx) < 0.4 * d) & (yy > ey + 1.0 * d) & (yy < ey + 1.4 * d)
    perut = _median(rgb, mask, daerah_perut, punggung * 0.4 + 140)
    bantal = np.zeros((H, W), bool)
    for j in u["jari"].values():
        for q, r in j["ujung"]:
            bantal |= (xx - q[0]) ** 2 + (yy - q[1]) ** 2 < r * r
    ujung_jari = _median(rgb, mask, bantal, (170, 125, 70))
    sisi_bawah = 0.55 * ujung_jari + 0.45 * perut

    # corak kulit untuk bagian yang tidak terlihat
    n = len(P)
    besar, sedang, halus = _bising(P, 0.22, 1), _bising(P, 0.075, 2), _bising(P, 0.028, 3)
    dasar = np.tile(punggung, (n, 1)) * (1 + 0.10 * besar + 0.07 * sedang)[:, None]
    bintil = np.clip((halus - 0.55) / 0.5, 0, 1)
    dasar += bintil[:, None] * 18
    bercak = np.clip((_bising(P, 0.13, 7) - 0.85) / 0.35, 0, 1)
    dasar *= (1 - 0.35 * bercak)[:, None]

    for prim in k.bagian[PUNGGUNG]:                       # rigi punggung kekuningan
        if prim[0] == "K" and prim[3] < 0.1:
            garis = np.clip((_kapsul(P, *prim[1:]) + 0.045) / 0.035, 0, 1) * M[:, PUNGGUNG]
            dasar += (punggung * 0.55 + np.array([120, 110, 40]) - dasar) * (garis * 0.6)[:, None]

    # perut dan sisi bawah: butiran pucat
    butir = _bising(P, 0.04, 4)
    pucat = np.tile(perut, (n, 1)) * (1 + 0.13 * np.clip(butir, -1.2, 1.2))[:, None]
    bawah = np.clip((-N[:, 1] - 0.1) / 0.4, 0, 1)
    depan_bawah = (M[:, LEHER] + M[:, PERUT]) * np.clip((N[:, 2] + 0.2) / 0.4, 0, 1)
    t = badan_ * np.maximum(bawah, depan_bawah)
    dasar += (pucat - dasar) * t[:, None]
    dasar += (sisi_bawah * (1 + 0.08 * sedang)[:, None] - dasar) * (bawah * (1 - badan_))[:, None]
    ke_ujung = np.zeros(n)
    for b in (TANGAN_A, TANGAN_B, TAPAK_A, TAPAK_B):
        for prim in k.bagian[b]:
            if prim[0] == "E":
                jauh = np.linalg.norm(P - prim[1], axis=1)
                np.maximum(ke_ujung, np.clip((0.13 - jauh) / 0.06, 0, 1), out=ke_ujung)
    dasar += (0.6 * ujung_jari + 0.4 * punggung - dasar) * (jari_ * 0.55)[:, None]
    dasar += (ujung_jari - dasar) * (jari_ * ke_ujung)[:, None]

    # teruskan warna dari permukaan terdekat yang terlihat (garis sisi, corak kaki)
    G = _porsi_kelompok(M)
    campuran = np.zeros_like(dasar)
    for g in range(len(KELOMPOK_WARNA)):
        sasaran = np.flatnonzero(G[:, g] > 0.01)
        if not len(sasaran):
            continue
        warna = dasar[sasaran]
        tutup = np.flatnonzero((w[sasaran] < 1) & (mata_[sasaran] < 1))
        if acuan[g] is not None and len(tutup):
            pohon, warna_acuan = acuan[g]
            isi = sasaran[tutup]
            jauh, i = pohon.query(P[isi], 8, distance_upper_bound=0.6)
            ada = np.isfinite(jauh)
            bobot = np.where(ada, 1 / (jauh + 0.03) ** 2, 0)
            jumlah = bobot.sum(1)
            rata = (warna_acuan[np.minimum(i, len(warna_acuan) - 1)] * bobot[..., None]).sum(1) \
                / np.maximum(jumlah, 1e-9)[:, None]
            jangkau, kuat = (0.34, 1.0) if g == 0 else (0.16, 0.7)
            campur = kuat * np.clip(1 - jauh[:, 0] / jangkau, 0, 1) * (jumlah > 0) * (1 - mata_[isi])
            detail = (1 + 0.08 * sedang[isi] + 0.15 * bintil[isi])[:, None]
            warna[tutup] += (rata * detail - warna[tutup]) * campur[:, None]
        campuran[sasaran] += warna * G[sasaran, g][:, None]
    jumlah_g = np.where(G > 0.01, G, 0).sum(1)
    dasar = campuran / jumlah_g[:, None]

    # mata bagian yang tidak terlihat: iris keemasan, pupil mendatar, kelopak hijau
    for i, (c, g, r, (mx, my), R) in enumerate(k.mata):
        m = np.linalg.norm(P - c, axis=1) < 1.22 * r
        if not m.any():
            continue
        yy_, xx_ = np.ogrid[:H, :W]
        lingkar = (xx_ - mx) ** 2 + (yy_ - my) ** 2 < (0.85 * R) ** 2
        emas = 0.45 * _median(rgb, mask, lingkar & (rgb.max(2) > 90), (185, 160, 70)) + 0.55 * np.array([196, 168, 52])
        # pupil buatan diletakkan TEPAT di arah pupil pada foto, supaya dari sudut mana pun hanya ada satu pupil
        abu = rgbf.mean(2)
        gy_, gx_ = np.nonzero(lingkar & (abu < 55))
        if len(gx_) > 20:
            px, py = np.median(gx_), np.median(gy_)
            rp = float(np.clip(np.sqrt(len(gx_) / np.pi) / R, 0.3, 0.55))
        else:
            px, py, rp = mx, my, 0.4
        dx, dy = float(np.clip((px - mx) / R, -0.7, 0.7)), float(np.clip((my - py) / R, -0.7, 0.7))
        lihat = np.array([dx, dy, np.sqrt(max(1 - dx * dx - dy * dy, 0.2))])
        lihat /= np.linalg.norm(lihat)
        s = -1 if i == 0 else 1
        muka = 0.6 * lihat + 0.4 * np.array([float(s), 0.0, 0.0])     # arah bukaan kelopak
        muka /= np.linalg.norm(muka)
        arah = (P[m] - c) / np.maximum(np.linalg.norm(P[m] - c, axis=1), 1e-9)[:, None]

        def sumbu(z):
            x = np.cross([0, 1, 0], z)
            x /= np.linalg.norm(x)
            return x, np.cross(z, x)

        x_, y_ = sumbu(muka)
        sm = arah @ muka
        e = np.sqrt(((arah @ x_) / 0.93) ** 2 + ((arah @ y_) / 0.86) ** 2)
        warna = np.tile(emas, (m.sum(), 1)) * (1 + 0.22 * _bising(P[m], 0.012, 5))[:, None]
        # pupil katak lonjong mendatar: memanjang dari arah pupil foto ke samping, jadi dari samping pun terlihat
        tuju = 0.7 * lihat + 0.3 * np.array([float(s), 0.0, 0.0])
        tuju /= np.linalg.norm(tuju)
        x_, y_ = sumbu(tuju)
        pupil = np.sqrt(((arah @ x_) / (rp * 1.6)) ** 2 + ((arah @ y_) / (rp * 0.9)) ** 2) + 9 * (arah @ tuju < 0)
        warna += (np.array([14, 12, 10]) - warna) * np.clip((1.1 - pupil) / 0.2, 0, 1)[:, None]
        warna += (np.array([30, 34, 16]) - warna) * np.clip((e - 0.86) / 0.1, 0, 1)[:, None]
        buka = np.clip((1.04 - e) / 0.1, 0, 1) * (sm > 0) * mata_[m]
        dasar[m] += (warna - dasar[m]) * buka[:, None]

    hasil = dasar + (foto - dasar) * w[:, None]
    # lubang hidung: digambar di tempat yang terukur di foto, juga bila moncong di situ terlalu miring
    if u["hidung"]:
        kol, bar = k.ke_foto(P)
        depan = (N @ np.array([0.0, 0.18, 0.98]) > 0.25) & (P[:, 2] > 0.1)
        for hx, hy in u["hidung"]:
            jauh = np.hypot((kol - hx) / 1.35, bar - hy) / (0.03 * d)
            gelap = np.clip((1.35 - jauh) / 0.6, 0, 1) * depan
            hasil += (hasil * 0.3 - hasil) * gelap[:, None]
    hasil *= (1 - 0.12 * np.clip((-N[:, 1] - 0.3) / 0.6, 0, 1))[:, None]
    return np.clip(hasil, 0, 255), w


def _lukis(k, v, q, normal, porsi, depan_z, sisi_atlas=2048):
    """Tiap quad mendapat petak tekstur sendiri: tidak ada bagian yang saling menimpa."""
    n_q = len(q)
    kol = int(np.ceil(np.sqrt(n_q)))
    s = sisi_atlas // kol
    atlas = np.zeros((sisi_atlas, sisi_atlas, 3), np.uint8)
    t = np.clip((np.arange(s) + 0.5 - 2.0) / (s - 4.0), 0, 1)
    a, b = np.meshgrid(t, t)
    a, b = a.ravel(), b.ravel()
    bobot = np.stack([(1 - a) * (1 - b), a * (1 - b), a * b, (1 - a) * b], 1)     # (s*s, 4)
    pusat = v[q].mean(1)
    g = ((pusat - pusat.min(0)) / max(float(np.ptp(pusat, axis=0).max()), 1e-9) * 63).astype(np.int64)
    kode = sum(((g[:, i] >> bit) & 1) << (3 * bit + i) for bit in range(6) for i in range(3))
    letak = np.empty(n_q, int)
    letak[np.argsort(kode, kind="stable")] = np.arange(n_q)
    ox, oy = (letak % kol) * s, (letak // kol) * s
    uv = np.zeros((n_q, 4, 2))
    sudut = np.array([[2, 2], [s - 2, 2], [s - 2, s - 2], [2, s - 2]], float)
    uv[..., 0] = (ox[:, None] + sudut[None, :, 0]) / sisi_atlas
    uv[..., 1] = (oy[:, None] + sudut[None, :, 1]) / sisi_atlas
    gx, gy = np.meshgrid(np.arange(s), np.arange(s))
    gx, gy = gx.ravel(), gy.ravel()
    jumlah_w = np.zeros(n_q)
    acuan = acuan_isian(k, v, q, normal, porsi, depan_z)
    for awal in range(0, n_q, 1500):
        idx = slice(awal, min(awal + 1500, n_q))
        P = np.einsum("tc,qcx->qtx", bobot, v[q[idx]]).reshape(-1, 3)
        N = np.einsum("tc,qcx->qtx", bobot, normal[q[idx]]).reshape(-1, 3)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
        M = np.einsum("tc,qcb->qtb", bobot, porsi[q[idx]], optimize=True).reshape(-1, NAMA_BAGIAN)
        warna, w = warnai(k, P, N, M, depan_z, acuan)
        m = len(range(*idx.indices(n_q)))
        atlas[(oy[idx][:, None] + gy[None, :]).ravel(), (ox[idx][:, None] + gx[None, :]).ravel()] = warna
        jumlah_w[idx] = w.reshape(m, -1).mean(1)
    terisi = np.zeros(atlas.shape[:2], bool)
    terisi[(oy[:, None] + gy[None, :]).ravel(), (ox[:, None] + gx[None, :]).ravel()] = True
    atlas[~terisi] = atlas[terisi].mean(0).astype(np.uint8)      # sisa atlas diisi warna rata-rata, bukan hitam
    return atlas, uv, jumlah_w


# ---------------------------------------------------------------- bangun
def _bobot(k, v, grup, nama):
    """Tiap titik hanya mengikuti tulang bagian badannya (jari tidak menarik perut)."""
    nomor = {nm: i for i, nm in enumerate(nama)}
    boleh = {
        KEPALA: ("leher1",), LEHER: ("leher0", "leher1", "akar"), PERUT: ("akar",), PUNGGUNG: ("akar", "leher0"),
        MATA_A: ("leher1",), MATA_B: ("leher1",),
    }
    for i, h in enumerate("AB"):
        boleh[LENGAN_A + i] = (f"kaki_depan{h}0",)
        boleh[BAWAH_A + i] = (f"kaki_depan{h}1",)
        boleh[TANGAN_A + i] = (f"kaki_depan{h}1",)
        boleh[PAHA_A + i] = (f"kaki_blk{h}0",)
        boleh[BETIS_A + i] = (f"kaki_blk{h}1",)
        boleh[TAPAK_A + i] = (f"kaki_blk{h}2",)
    nilai = np.stack([k.nilai_bagian(v, b) for b in range(NAMA_BAGIAN)], 1)
    nilai[np.ix_(grup == 0, (PAHA_A, PAHA_B, BETIS_A, BETIS_B, TAPAK_A, TAPAK_B))] = -9.0
    porsi = np.exp((nilai - nilai.max(1, keepdims=True)) / 0.032)
    porsi[porsi < 0.03] = 0
    W = np.zeros((len(v), len(nama)))
    for b in range(NAMA_BAGIAN):
        tulang = boleh[b]
        jarak = []
        for nm in tulang:
            a = k.sendi[nm]
            anak = k.ujung.get(nm)
            if anak is None:
                lanjut = nm[:-1] + str(int(nm[-1]) + 1) if nm[-1].isdigit() else None
                anak = k.sendi.get(lanjut, a)
            ab = anak - a
            t = np.clip((v - a) @ ab / max(float(ab @ ab), 1e-9), 0, 1)
            jarak.append(np.linalg.norm(v - a - t[:, None] * ab, axis=1))
        jarak = np.stack(jarak, 1)
        u = np.exp(-(jarak - jarak.min(1, keepdims=True)) / 0.09)
        u /= u.sum(1, keepdims=True)
        for j, nm in enumerate(tulang):
            W[:, nomor[nm]] += porsi[:, b] * u[:, j]
    W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
    for i, tulang in enumerate(("kaki_blkA0", "kaki_blkB0", "kaki_blkA1", "kaki_blkB1",
                                "kaki_blkA2", "kaki_blkB2"), 1):
        di = grup == i
        W[di] = 0
        W[di, nomor[tulang]] = 1
    for h in "AB":                       # bahu beralih perlahan dari badan
        for tulang, jangkau in ((f"kaki_depan{h}0", 0.35),):
            j, a = nomor[tulang], nomor["akar"]
            jauh = np.linalg.norm(v - k.sendi[tulang], axis=1)
            pindah = W[:, j] * np.clip(1 - jauh / jangkau, 0, 1)
            W[:, j] -= pindah
            W[:, a] += pindah
    idx = np.argsort(-W, axis=1)[:, :4]
    bobot = np.take_along_axis(W, idx, 1)
    bobot = (bobot / bobot.sum(1, keepdims=True)).astype(np.float32)
    return np.where(bobot > 0, idx, 0).astype(np.uint8), bobot


def titik_editor(rgba, p):
    return dict(titik={}, bentuk=[])


def bangun(tampilan, p, lapor=lambda teks, persen: None):
    import alur

    rgba = mesher.rapatkan(tampilan["depan"])[0]
    lapor("Mengenali mata, mulut, dan jari katak...", 12)
    u = ukur(rgba)
    k = Katak(u)

    target = int(np.clip(p["poligon"], 2000, 50000))
    if p["topologi"] == "tri":
        target //= 2
    lapor("Membentuk badan, mata, dan kaki...", 35)
    v, q, grup, kelompok = _jaring(k, target, lapor)

    lapor("Melukis kulit katak...", 62)
    tri = mesher.segitigakan(v, q)
    normal = mesher.normal_verteks(v, tri)
    nilai = np.stack([k.nilai_bagian(v, b) for b in range(NAMA_BAGIAN)], 1)
    for i, aktif in enumerate(kelompok):                     # tiap jaring hanya memakai bagiannya sendiri
        luar = np.setdiff1d(np.arange(NAMA_BAGIAN), aktif)
        nilai[np.ix_(grup == i, luar)] = -99.0
    porsi = np.exp((nilai - nilai.max(1, keepdims=True)) / 0.035)
    porsi /= porsi.sum(1, keepdims=True)
    atlas, uv, w = _lukis(k, v, q, normal, porsi, _kedalaman(k, v, tri))

    lapor("Memasang rangka...", 78)
    nama, induk, _, rantai = alur._susun_rantai("katak", p, {})
    idx, bobot = _bobot(k, v, grup, nama)
    ujung = {}
    for j, nm in enumerate(nama):
        lanjut = nm[:-1] + str(int(nm[-1]) + 1) if nm[-1].isdigit() else None
        ujung[nm] = k.ujung.get(nm, k.sendi.get(lanjut, k.sendi[nm] + [0, 0.3, 0]))

    # ---------------- satuan akhir: meter, alas di y = 0
    skala = float(p["tinggi_cm"]) / 100 / np.ptp(v[:, 1])
    geser = (v.max(0) + v.min(0)) / 2
    geser[1] = v[:, 1].min()
    pos = (np.array([k.sendi[nm] for nm in nama]) - geser) * skala
    ujung3 = (np.array([ujung[nm] for nm in nama]) - geser) * skala
    ujung3[0] = pos[0] + [0, 0.2 * skala, 0]
    v = (v - geser) * skala
    petak = np.zeros(len(q), int)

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
        kk = gerak.Kerangka(nama, induk, pos, ujung3, rantai, v, idx, bobot, (0, 0, 1))
        klip = gerak.klip_hewan(kk, "katak", [g for g in (p.get("gerakan") or []) if g in gerak.G])
        rig = dict(nama=nama, induk=induk, pos=pos, idx=idx, bobot=bobot, klip=klip, properti={})

    sisi_tepi = np.sort(np.stack([muka, np.roll(muka, -1, axis=1)], -1).reshape(-1, 2), axis=1)
    tepi, pakai = np.unique(sisi_tepi, axis=0, return_counts=True)
    bahan = (p.get("kira") or {}).get("bahan") or dict(pola="bintil", ukuran=0.022, kuat=0.45)
    T = atlas.shape[0]
    normal_datar = np.zeros((T // 2, T // 2, 3), np.uint8)
    normal_datar[:] = (128, 128, 255)
    dx, dy = perkiraan.normal_bahan(perkiraan.corak(bahan["pola"], T // 2, T // 2, 9), 0.25)
    normal_datar = perkiraan.gabung_normal(normal_datar, dx, dy)
    return dict(
        v=v, muka=muka, uv=uv_muka, sisi=sisi_muka, normal=mesher.normal_verteks(v, tri), atlas=atlas,
        peta_normal=normal_datar, tepi=tepi, param=dict(p, kasar=min(float(p.get("kasar", 0.45)), 0.5)),
        rig=rig, helai=None,
        statistik=dict(
            polygon=len(muka), jenis="triangle" if p["topologi"] == "tri" else "quad",
            verteks=len(v), segitiga_glb=len(muka) if p["topologi"] == "tri" else 2 * len(muka),
            tertutup_rapat=bool((pakai == 2).all()), helai=0,
            ukuran_cm=[round(float(a) * 100, 1) for a in np.ptp(v, axis=0)],
            tampilan=["depan"], bagian=1, tulang=0 if rig is None else len(rig["nama"]),
            gerakan=0 if rig is None else len(rig["klip"]) - 1, siluet=None, miring=[],
            cetakan=dict(jenis="katak", terfoto=round(100 * float((w > 0.5).mean())),
                         mata_terbaca=bool(u["terbaca"]), jari=sum(len(j["ujung"]) for j in u["jari"].values()))))
