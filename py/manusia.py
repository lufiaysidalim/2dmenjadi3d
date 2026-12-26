"""Cetakan manusia berlapis dari satu foto tampak depan.

Foto depan tidak memuat samping, belakang, atas, dan bawah, jadi bentuknya tidak "dipompa" dari siluet,
melainkan disusun bagian demi bagian menurut anatomi, lalu ukurannya disesuaikan dengan foto:
kepala (rongga mata, hidung, bibir), bola mata, telinga, rambut / topi / tudung, leher, badan, lengan,
telapak dan lima jari, tungkai, sepatu bersol, serta pakaian sebagai lapisan sendiri yang punya tebal
(kerah, sabuk, lengan baju, celana, rok atau mantel).

Sisi yang tidak terlihat diisi warna bagian itu sendiri pada ketinggian yang sama (gradasi ikut),
serat dari foto, corak bahan, dan jahitan. Model menghadap +z, alas di y = 0.
Sisi "A" = kiri gambar, "B" = kanan gambar.
"""

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

import mesher
import perkiraan
import pose
import rangka

TINGGI = 1000                  # tinggi sosok pada foto, dalam satuan model
ARAH = dict(x=np.array([1.0, 0, 0]), y=np.array([0, 1.0, 0]), z=np.array([0, 0, 1.0]))
UJUNG_KAIN = ["ujungDA", "ujungDB", "ujungBA", "ujungBB"]     # depan/belakang, kiri/kanan
PILIHAN = dict(rambut=("botak", "pendek", "sebahu", "panjang", "kuncir", "topi", "tudung"),
               bawah=("panjang", "pendek", "rok"), lengan=("panjang", "pendek", "tanpa"),
               luar=("tanpa", "mantel"), sepatu=("sepatu", "telanjang"))


def _n(a):
    a = np.asarray(a, float)
    return a / max(float(np.linalg.norm(a)), 1e-9)


def _jepit(a, lo, hi):
    return float(min(max(a, lo), hi))


def _tangga(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _g(x, c, s):
    return np.exp(-((x - c) / s) ** 2)


# ================================================================ membaca foto
class _Foto:
    def __init__(self, rgba):
        rgba = mesher.rapatkan(rgba)[0]
        m = rgba[..., 3] > 127
        ys, xs = np.nonzero(m)
        rgba = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        h, w = rgba.shape[:2]
        self.skala = TINGGI / h
        self.W, self.H = max(8, int(round(w * self.skala))), TINGGI
        self.rgba = cv2.resize(rgba, (self.W, self.H),
                               interpolation=cv2.INTER_AREA if self.skala < 1 else cv2.INTER_CUBIC)
        label, n = ndimage.label(self.rgba[..., 3] > 127, np.ones((3, 3)))
        if n > 1:
            self.mask = label == 1 + np.argmax(np.bincount(label.ravel())[1:])
        else:
            self.mask = label > 0
        self.rgb = self.rgba[..., :3].copy()
        self.lab = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        ycc = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2YCrCb)
        self.mirip_kulit = ((ycc[..., 0] > 55) & (ycc[..., 1] >= 136) & (ycc[..., 1] <= 180)
                            & (ycc[..., 2] >= 77) & (ycc[..., 2] <= 132) & self.mask)

    def median(self, x, y, r=8, saring=None):
        """Warna tengah (Lab) di sekitar titik; None bila di luar sosok."""
        x, y, r = int(round(x)), int(round(y)), int(r)
        a, b = max(0, y - r), min(self.H, y + r + 1)
        c, d = max(0, x - r), min(self.W, x + r + 1)
        if a >= b or c >= d:
            return None
        m = self.mask[a:b, c:d] if saring is None else self.mask[a:b, c:d] & saring[a:b, c:d]
        return np.median(self.lab[a:b, c:d][m], axis=0) if m.sum() >= 6 else None

    def lari(self, y, x):
        """Rentang baris y yang terisi dan memuat (atau terdekat ke) kolom x."""
        y = int(_jepit(y, 0, self.H - 1))
        return rangka._deret(self.mask[y], x)

    def lebar_tegak(self, p, arah, jauh):
        """Jarak dari p ke tepi siluet pada kedua arah tegak lurus: (plus, minus)."""
        n = np.array([-arah[1], arah[0]])
        hasil = []
        for t in (1, -1):
            d = 0.0
            while d < jauh:
                q = p + t * n * (d + 2)
                xi, yi = int(q[0]), int(q[1])
                if not (0 <= xi < self.W and 0 <= yi < self.H) or not self.mask[yi, xi]:
                    break
                d += 2
            hasil.append(d + 1)
        return hasil[0], hasil[1]


def _beda(a, b):
    """Beda warna; terang-gelap diberi bobot kecil supaya bayangan tidak dianggap bahan lain."""
    if a is None or b is None:
        return 0.0
    d = a - b
    return float(np.hypot(0.45 * d[0], np.hypot(d[1], d[2])))


def _batas_warna(foto, a, b, dari=0.1, sampai=0.95, ambang=11.0, r=9):
    """Letak (0..1) perubahan warna paling tegas di sepanjang ruas a-b, atau None."""
    t = np.linspace(dari, sampai, 40)
    w = [foto.median(*(a + (b - a) * f), r) for f in t]
    terbaik, di = ambang, None
    for i in range(5, len(t) - 4):
        kiri = [c for c in w[i - 5:i] if c is not None]
        kanan = [c for c in w[i:i + 5] if c is not None]
        if len(kiri) < 3 or len(kanan) < 3:
            continue
        d = _beda(np.median(kiri, 0), np.median(kanan, 0))
        if d > terbaik:
            terbaik, di = d, float(t[i])
    return di


def _titik_wajah(foto, s):
    """Perkiraan mata, mulut, dan dagu (piksel): dari perbandingan tubuh, lalu dihaluskan dengan foto.

    Warna kulit saja tidak dipakai untuk mencari wajah, karena tudung atau baju cokelat mirip kulit.
    """
    H = foto.H
    cx = float((s["kepala_atas"][0] + s["leher"][0]) / 2)
    bahu = (s["bahuA"][1] + s["bahuB"][1]) / 2
    dagu = _jepit(bahu - 0.082 * H, s["kepala_atas"][1] + 0.095 * H, bahu - 0.04 * H)
    abu = cv2.GaussianBlur(cv2.cvtColor(foto.rgb, cv2.COLOR_RGB2GRAY), (0, 0), 1.6).astype(float)
    c, d = int(max(cx - 0.012 * H, 0)), int(min(cx + 0.012 * H, foto.W - 1)) + 1
    baris = abu[:, c:d].mean(1)
    # dagu: batas tegas dari kulit yang terang ke bayangan di bawahnya
    calon = np.arange(int(dagu - 0.018 * H), int(dagu + 0.018 * H))
    calon = calon[(calon > 8) & (calon < H - 8)]
    if len(calon):
        nilai = np.array([baris[y - 7:y].mean() - baris[y + 1:y + 8].mean() for y in calon])
        nilai -= 0.6 * np.abs(calon - dagu)
        if nilai.max() > 6:
            dagu = float(calon[nilai.argmax()])

    def tergelap(x, y, rx, ry):
        a, b = int(max(y - ry, 0)), int(min(y + ry, H - 1)) + 1
        k, m = int(max(x - rx, 0)), int(min(x + rx, foto.W - 1)) + 1
        petak = abu[a:b, k:m]
        if not petak.size:
            return float(x), float(y)
        yy, xx = np.mgrid[0:petak.shape[0], 0:petak.shape[1]]
        nilai = petak + 30 * (((yy - petak.shape[0] / 2) / petak.shape[0]) ** 2
                              + ((xx - petak.shape[1] / 2) / petak.shape[1]) ** 2)
        iy, ix = np.unravel_index(nilai.argmin(), nilai.shape)
        return float(k + ix), float(a + iy)

    mata = [tergelap(cx + t * 0.019 * H, dagu - 0.06 * H, 0.008 * H, 0.008 * H) for t in (-1, 1)]
    y_mata = (mata[0][1] + mata[1][1]) / 2
    mulut = tergelap(cx, dagu - 0.029 * H, 0.006 * H, 0.007 * H)
    jarak = _jepit(mata[1][0] - mata[0][0], 0.028 * H, 0.04 * H)
    tengah = _jepit((mata[0][0] + mata[1][0]) / 2, cx - 0.008 * H, cx + 0.008 * H)
    hasil = dict(mata_kiri=np.array([tengah - jarak / 2, y_mata]), mata_kanan=np.array([tengah + jarak / 2, y_mata]),
                 mulut=np.array([tengah, mulut[1]]), dagu=np.array([tengah, dagu]))

    # bila mata terlihat jelas (sepasang titik gelap yang simetris), ukuran wajah diambil dari sana
    isi = cv2.cvtColor(mesher.rembes(np.dstack([foto.rgb, foto.mask.astype(np.uint8) * 255])),
                       cv2.COLOR_RGB2GRAY).astype(np.float32)             # latar tidak dianggap gelap
    halus = cv2.GaussianBlur(isi, (0, 0), 0.0025 * H)
    kontras = cv2.GaussianBlur(isi, (0, 0), 0.011 * H) - halus
    atas = s["kepala_atas"][1]
    # hanya dicari di sekitar perkiraan dari proporsi tubuh, supaya sudut rahang tidak dikira mata
    ys = np.arange(int(max(atas + 0.035 * H, y_mata - 0.045 * H)), int(min(bahu - 0.07 * H, y_mata + 0.045 * H)))
    ds = np.arange(int(0.012 * H), int(0.03 * H))
    ys = ys[(ys > 0) & (ys < H)]
    xm = int(round(cx))
    if len(ys) and len(ds) and ds[-1] < xm < foto.W - ds[-1]:
        kiri, kanan = kontras[np.ix_(ys, xm - ds)], kontras[np.ix_(ys, xm + ds)]
        nilai = np.minimum(kiri, kanan) - np.maximum(kontras[ys, xm], 0)[:, None]
        # di antara kedua mata (pangkal hidung) harus kulit, dan titiknya harus jauh di dalam siluet
        dalam = cv2.erode(foto.mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        nilai = np.where(foto.mirip_kulit[ys, xm][:, None] & dalam[np.ix_(ys, xm - ds)]
                         & dalam[np.ix_(ys, xm + ds)], nilai, 0)
        pipi = np.clip(ys + int(0.016 * H), 0, H - 1)                  # di bawah mata selalu pipi
        nilai = np.where(foto.mirip_kulit[pipi][:, xm - ds] & foto.mirip_kulit[pipi][:, xm + ds], nilai, 0)
        nilai = nilai - 800 / H * np.abs(ds - 0.02 * H)[None, :] - 200 / H * np.abs(ys - y_mata)[:, None]
        if nilai.max() > 28:                      # hanya mata yang benar-benar jelas; bila tidak, pakai proporsi
            kuat = np.argwhere(nilai > 0.6 * nilai.max())
            # alis juga sepasang gelap: mata adalah pasangan kuat yang lebih bawah
            paling_bawah = ys[kuat[:, 0]].max()
            pilih = kuat[ys[kuat[:, 0]] >= paling_bawah - 0.006 * H]
            i, j = pilih[np.argmax(nilai[pilih[:, 0], pilih[:, 1]])]
            ym, d = float(ys[i]), float(ds[j])
            yb = np.arange(int(ym + 1.1 * d), int(min(ym + 2.6 * d, H - 1)))
            if len(yb):
                gelap = kontras[yb, xm] - 0.3 * np.abs(yb - (ym + 1.75 * d))
                y_mulut = float(yb[gelap.argmax()]) if gelap.max() > 2 else ym + 1.75 * d
                hasil = dict(mata_kiri=np.array([cx - d, ym]), mata_kanan=np.array([cx + d, ym]),
                             mulut=np.array([cx, y_mulut]),
                             dagu=np.array([cx, y_mulut + 0.68 * (y_mulut - ym)]))
    return hasil


def titik_editor(rgba, p):
    foto = _Foto(rgba)
    s = {k: np.array([u * foto.W, v * foto.H]) for k, (u, v) in rangka.sendi_otomatis(foto.rgba[..., 3]).items()}
    s.update(_titik_wajah(foto, s))
    titik = {k: [round(_jepit(a[0] / foto.W, 0, 1), 4), round(_jepit(a[1] / foto.H, 0, 1), 4)] for k, a in s.items()}
    garis = [["garis", rangka.INDUK[j], j] for j in rangka.SENDI if j in rangka.INDUK]
    garis += [["garis", "kepala", "kepala_atas"], ["garis", "mata_kiri", "mata_kanan"], ["garis", "mulut", "dagu"]]
    for sisi in "AB":
        garis += [["garis", f"tangan{sisi}", f"ujung_tangan{sisi}"], ["garis", f"kaki{sisi}", f"ujung_kaki{sisi}"]]
    return dict(titik=titik, bentuk=garis)


def _kenali(foto, s, opsi):
    """Tebak pakaian, rambut, dan alas kaki dari foto. Pilihan pengguna selalu menang."""
    H = foto.H
    wajah = None
    for f in (0.32, 0.45, 0.2, 0.7):
        wajah = foto.median(s["dagu"][0], s["mata_kiri"][1] + f * (s["dagu"][1] - s["mata_kiri"][1]), 9,
                            foto.mirip_kulit)
        if wajah is not None:
            break
    if wajah is None:
        wajah = np.array([150.0, 145, 148], np.float32)
    kulit = lambda w: w is not None and _beda(w, wajah) < 12 and abs(w[0] - wajah[0]) < 70
    k = dict(warna_wajah=wajah)

    dada = foto.median((s["bahuA"][0] + s["dada"][0]) / 2, s["dada"][1], 14)
    # lengan
    ujung_lengan = []
    for sisi in "AB":
        a, b, c = s["bahu" + sisi], s["siku" + sisi], s["tangan" + sisi]
        jalur = [a + (b - a) * f for f in np.linspace(0.25, 1, 8)] + [b + (c - b) * f for f in np.linspace(0.15, 0.85, 6)]
        jenis = [kulit(foto.median(*q, 6)) for q in jalur]
        awal = len(jenis)
        while awal and jenis[awal - 1]:
            awal -= 1
        ujung_lengan.append(awal / len(jenis))
    r = float(np.mean(ujung_lengan))
    k["lengan"] = "tanpa" if r < 0.12 else "pendek" if r < 0.62 else "panjang"
    k["akhir_lengan"] = _jepit(r, 0.2, 0.55) if k["lengan"] == "pendek" else 1.0

    # mantel / rok: kain yang menjuntai di luar kedua tungkai
    jarak_kaki = abs(s["pahaB"][0] - s["pahaA"][0])
    batas = jarak_kaki + 0.135 * H
    y_bawah, y = None, s["pinggul"][1] + 0.05 * H
    cx = s["pinggul"][0]
    while y < s["kakiA"][1] - 0.03 * H:
        xs = np.flatnonzero(foto.mask[int(y)])
        xs = xs[np.abs(xs - cx) < 0.24 * H]
        if len(xs) and xs.max() - xs.min() > batas:
            y_bawah = y
        y += 0.01 * H
    k["ujung_luar"] = y_bawah
    k["warna_celana"] = foto.median(*(s["pahaA"] + (s["lututA"] - s["pahaA"]) * 0.45), 10)
    y_paha = s["pinggul"][1] + 0.1 * H
    tengah = foto.lari(y_paha, cx)
    celah = not foto.mask[int(y_paha), int(_jepit(cx, 0, foto.W - 1))]
    luar, rok = "tanpa", False
    if y_bawah is not None and y_bawah > s["pinggul"][1] + 0.09 * H:
        f = (y_paha - s["pahaA"][1]) / max(s["lututA"][1] - s["pahaA"][1], 1)
        kaki = foto.median(*(s["pahaA"] + (s["lututA"] - s["pahaA"]) * f), 10)
        tepi = foto.median(min(tengah[0] + 0.012 * H, cx - 0.1 * H) if not celah else cx - 0.11 * H, y_paha, 8)
        antara = foto.median(cx, y_paha, 6)
        if _beda(kaki, tepi) > 10:
            luar = "mantel"
        elif not celah and _beda(antara, tepi) < 10:
            rok = True
    k["luar"] = luar

    # celana panjang / pendek
    pendek = []
    for sisi in "AB":
        a, b = s["lutut" + sisi], s["kaki" + sisi]
        pendek.append(kulit(foto.median(*(a + (b - a) * 0.35), 9)) and kulit(foto.median(*(a + (b - a) * 0.6), 9)))
    k["bawah"] = "rok" if rok else "pendek" if all(pendek) else "panjang"
    k["akhir_celana"] = 0.9 if k["bawah"] == "pendek" else None

    # alas kaki
    telapak = [foto.median(*((s["kaki" + t] + s["ujung_kaki" + t]) / 2), 8) for t in "AB"]
    k["sepatu"] = "telanjang" if all(kulit(w) for w in telapak) else "sepatu"
    bot = []
    for sisi in "AB":
        a, b = s["lutut" + sisi], s["kaki" + sisi]
        f = _batas_warna(foto, a - (b - a) * 0.35, b, 0.05, 1.0, 11.0, 12)
        if f is not None and f * 1.35 - 0.35 < 0.85:
            bot.append(f * 1.35 - 0.35)
    k["awal_sepatu"] = float(np.mean(bot)) if bot and k["sepatu"] == "sepatu" and k["bawah"] != "pendek" else 0.93

    # rambut / penutup kepala
    atas, y_mata = s["kepala_atas"][1], s["mata_kiri"][1]
    tinggi = 2 * (s["dagu"][1] - y_mata)
    cxk = s["dagu"][0]
    puncak = foto.median(cxk, atas + 0.09 * tinggi, max(5, 0.07 * tinggi))
    lebar_wajah = 0.7 * tinggi
    bahu = (s["bahuA"][1] + s["bahuB"][1]) / 2
    baris_kepala = np.arange(atas + 0.06 * H, min(atas + 0.14 * H, bahu - 0.055 * H), 0.008 * H)
    lebar_bawah = max((b - a for a, b in (foto.lari(y, cxk) for y in baris_kepala)), default=0)
    kain = [foto.median(*q, 14) for q in ((s["bahuA"] + s["dada"]) / 2, (s["bahuB"] + s["dada"]) / 2,
                                          (s["bahuA"] + s["sikuA"]) / 2, (s["bahuB"] + s["sikuB"]) / 2)]
    kain = [w for w in kain if w is not None]
    sewarna = puncak is not None and any(np.hypot(*(puncak[1:] - w[1:])) < 11 and abs(puncak[0] - w[0]) < 90 for w in kain)
    # rambut panjang: warna puncak kepala muncul lagi di kedua sisi leher, di bawah dagu
    sisi_rambut = [False, False]
    if puncak is not None:
        for i, t in enumerate((-1, 1)):
            for y in np.arange(s["dagu"][1] - 0.01 * H, s["dagu"][1] + 0.06 * H, 0.008 * H):
                for x in np.arange(0.4, 0.85, 0.08):
                    w = foto.median(cxk + t * x * lebar_wajah, y, 4)
                    if w is not None and _beda(w, puncak) < 9 and abs(w[0] - puncak[0]) < 30:
                        sisi_rambut[i] = True
    if sewarna and lebar_bawah > 0.128 * H:              # kepala bertudung jauh lebih lebar daripada kepala biasa
        rambut = "tudung"
    elif puncak is None or kulit(puncak):
        rambut = "botak"
    elif all(sisi_rambut) and _beda(puncak, dada) > 12:
        rambut = "panjang"
    else:
        rambut = "pendek"
    k["rambut"], k["warna_rambut"] = rambut, puncak

    for nama, sah in PILIHAN.items():
        pilih = (opsi or {}).get(nama)
        if pilih in sah:
            k[nama] = pilih
    if k["lengan"] == "pendek" and k["akhir_lengan"] >= 1:
        k["akhir_lengan"] = 0.42
    if k["bawah"] == "pendek":
        k["akhir_celana"] = 0.9
        k["awal_sepatu"] = 0.93
    if (k["luar"] == "mantel" or k["bawah"] == "rok") and k["ujung_luar"] is None:
        k["ujung_luar"] = s["lututA"][1] + 0.02 * H
    return k


# ================================================================ bentuk dasar
def _volume(v, q):
    a, b, c, d = (v[q[:, i]] for i in range(4))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() + np.einsum("ij,ij->i", a, np.cross(c, d)).sum())


def _tutup(baris, nu, balik):
    """Tutup lubang cincin bergaris nu (genap) dengan quad."""
    q = [[baris + i, baris + i + 1, baris + nu - 2 - i, baris + nu - 1 - i] for i in range(nu // 2 - 1)]
    return [r[::-1] for r in q] if balik else q


def _tabung(G):
    """G (nv, nu, 3): cincin demi cincin, melingkar. Hasil: verteks, quad, uv."""
    nv, nu = G.shape[:2]
    no = np.arange(nv * nu).reshape(nv, nu)
    j, i = np.mgrid[0:nv - 1, 0:nu]
    k = (i + 1) % nu
    q = np.stack([no[j, i], no[j, k], no[j + 1, k], no[j + 1, i]], -1).reshape(-1, 4)
    ui, vj = i / nu, j / (nv - 1)
    uv = np.stack([np.stack([ui, vj], -1), np.stack([ui + 1 / nu, vj], -1),
                   np.stack([ui + 1 / nu, vj + 1 / (nv - 1)], -1), np.stack([ui, vj + 1 / (nv - 1)], -1)], 2
                  ).reshape(-1, 4, 2)
    awal = np.array(_tutup(0, nu, True))
    akhir = np.array(_tutup((nv - 1) * nu, nu, False))
    uv_t = lambda f, vv: np.stack([(f % nu) / nu, np.full(f.shape, vv)], -1)
    q = np.concatenate([q, awal, akhir])
    uv = np.concatenate([uv, uv_t(awal, 0.0), uv_t(akhir, 1.0)])
    return G.reshape(-1, 3), q, uv


def _lembar(luar, dalam, lingkar):
    """Lembaran bertebal (kain, rambut, tudung): permukaan luar, lapisan dalam, dan tepinya."""
    nv, nu = luar.shape[:2]
    no = np.arange(nv * nu).reshape(nv, nu)
    kolom = nu if lingkar else nu - 1
    j, i = np.mgrid[0:nv - 1, 0:kolom]
    k = (i + 1) % nu
    atas = np.stack([no[j, i], no[j, k], no[j + 1, k], no[j + 1, i]], -1).reshape(-1, 4)
    u0, u1 = i / kolom, (i + 1) / kolom
    v0, v1 = j / (nv - 1), (j + 1) / (nv - 1)
    uv = np.stack([np.stack([u0, v0], -1), np.stack([u1, v0], -1),
                   np.stack([u1, v1], -1), np.stack([u0, v1], -1)], 2).reshape(-1, 4, 2)
    D = nv * nu
    muka = [atas, atas[:, ::-1] + D]
    uvs = [uv * [1, 0.5], (uv * [1, 0.5] + [0, 0.5])[:, ::-1]]       # separuh bawah petak = lapisan dalam

    def pita(urut, u, v):
        urut = np.asarray(urut)
        a, b = urut[:-1], urut[1:]
        muka.append(np.stack([a, a + D, b + D, b], -1))
        u_, v_ = np.asarray(u), np.asarray(v)
        atas_ = np.stack([u_[:-1], v_[:-1]], -1), np.stack([u_[1:], v_[1:]], -1)
        uvs.append(np.stack([atas_[0], atas_[0], atas_[1], atas_[1]], 1) * [1, 0.5])

    u_baris = np.arange(kolom + 1) / kolom
    sel = np.arange(kolom + 1) % nu
    pita(no[0, sel], u_baris, np.zeros(kolom + 1))
    pita(no[-1, sel][::-1], u_baris[::-1], np.ones(kolom + 1))
    if not lingkar:
        v_kol = np.arange(nv) / (nv - 1)
        pita(no[::-1, 0], np.zeros(nv), v_kol[::-1])
        pita(no[:, -1], np.ones(nv), v_kol)
    v = np.concatenate([luar.reshape(-1, 3), dalam.reshape(-1, 3)])
    return v, np.concatenate(muka), np.concatenate(uvs)


class Bagian:
    def __init__(self, nama, jenis, grid, bahan, lingkar=True, dalam=None, prio=0, warna="baris", petak=(256, 256),
                 bobot=None, polos=None):
        self.nama, self.jenis, self.grid, self.lingkar = nama, jenis, np.asarray(grid, float), lingkar
        self.dalam = None if dalam is None else np.asarray(dalam, float)
        self.bahan, self.prio, self.warna, self.petak = bahan, prio, warna, petak
        self.fungsi_bobot, self.polos = bobot, polos
        if self.dalam is None:
            self.v, self.q, self.uv = _tabung(self.grid)
        else:
            self.v, self.q, self.uv = _lembar(self.grid, self.dalam, lingkar)
        if _volume(self.v, self.q) < 0:
            self.q, self.uv = self.q[:, ::-1], self.uv[:, ::-1]


def _cincin(n_u, pusat, ax, az, rx, depan, belakang, e=2.0, sudut=None):
    """Satu cincin penampang superelips: sudut 0 = depan."""
    t = np.arange(n_u) * 2 * np.pi / n_u if sudut is None else sudut
    s, c = np.sin(t), np.cos(t)
    x = np.sign(s) * np.abs(s) ** (2 / e) * rx
    z = np.sign(c) * np.abs(c) ** (2 / e) * np.where(c >= 0, depan, belakang)
    return pusat + np.outer(x, ax) + np.outer(z, az)


def _genap(n, minimum=6):
    return max(minimum, int(round(n / 2)) * 2)


def _jalur(titik, f):
    """Titik pada garis patah menurut pecahan panjang f (array)."""
    titik = np.asarray(titik, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(titik, axis=0), axis=1))]
    f = np.asarray(f) * s[-1]
    return np.stack([np.interp(f, s, titik[:, i]) for i in range(3)], -1), s


def _pipa(titik, jari, f, nu, pipih=1.0, acuan=None, gelombang=None):
    """Grid tabung menyusuri garis patah. jari: [(pecahan, r)]."""
    P, _ = _jalur(titik, f)
    T = np.gradient(P, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    acuan = ARAH["z"] if acuan is None else _n(acuan)
    r = np.interp(f, *zip(*jari))
    if gelombang is not None:
        r = r * gelombang(f)
    G = []
    for p, t, rr in zip(P, T, r):
        az = acuan - t * (acuan @ t)
        az = _n(az) if np.linalg.norm(az) > 1e-3 else _n(np.cross(t, ARAH["x"]))
        ax = _n(np.cross(t, az))
        G.append(_cincin(nu, p, ax, az, rr, rr * pipih, rr * pipih))
    return np.array(G)


# ================================================================ rancangan tubuh
class _Tubuh:
    """Ukuran dan titik 3D dari foto (x kanan gambar, y atas, z depan)."""

    def __init__(self, foto, s, k):
        self.foto, self.k = foto, k
        H = float(foto.H)
        self.H = H
        self.cx = float(s["pinggul"][0])
        self.P = {n: np.array([a[0] - self.cx, H - a[1], 0.0]) for n, a in s.items()}
        P = self.P
        mata = (P["mata_kiri"] + P["mata_kanan"]) / 2
        jarak = abs(P["mata_kanan"][0] - P["mata_kiri"][0])
        self.y_dagu, self.y_mata = float(P["dagu"][1]), float(mata[1])
        self.hh = _jepit(2 * (self.y_mata - self.y_dagu), 0.105 * H, 0.165 * H)
        self.a = _jepit(jarak / 0.41 / 2, 0.29 * self.hh, 0.4 * self.hh)      # setengah lebar tengkorak
        self.hx = float(mata[0])
        self.ex = _jepit(jarak / 2 / self.a, 0.3, 0.5)
        self.ey = _jepit((self.y_mata - self.y_dagu) / self.hh, 0.44, 0.56)
        self.my = _jepit((P["mulut"][1] - self.y_dagu) / self.hh, 0.14, 0.3)
        self.ny = self.my + (self.ey - self.my) * 0.4
        self.zk = 0.12 * self.a                                                # pusat kepala agak maju

        self.bahu = abs(P["bahuB"][0] - P["bahuA"][0]) / 2
        lebar = lambda y: (lambda a, b: (b - a) / 2)(*foto.lari(H - y, self.cx))
        self.dada = _jepit(lebar(P["dada"][1] - 0.01 * H), 0.075 * H, max(0.078 * H, 0.88 * self.bahu))
        self.pinggang = _jepit(lebar(P["perut"][1]), 0.064 * H, self.dada * 1.02)
        self.pinggul = _jepit(lebar(P["pinggul"][1] + 0.01 * H), self.pinggang * 0.98, self.dada * 1.08)
        self.dalam = self.dada * 0.66                                          # setengah tebal dada
        self.y_pinggul = float(P["pinggul"][1])
        self.y_selangkang = self.y_pinggul - 0.055 * H
        self.y_bahu = float((P["bahuA"][1] + P["bahuB"][1]) / 2)
        self.y_leher = max(float(P["leher"][1]) - 0.005 * H, self.y_bahu + 0.025 * H)
        self.leher = _jepit(0.56 * self.a, 0.024 * H, 0.04 * H)

        # sabuk / batas baju dan celana
        atas = np.array([self.cx, H - P["dada"][1]])
        bawah = np.array([self.cx, H - self.y_pinggul + 0.02 * H])
        f = _batas_warna(foto, atas, bawah, 0.45, 1.0, 9.0, 10)
        y = P["perut"][1] - 0.02 * H if f is None else H - (atas[1] + (bawah[1] - atas[1]) * f)
        self.y_sabuk = _jepit(y, self.y_pinggul - 0.01 * H, P["perut"][1] + 0.03 * H)
        if k["luar"] == "mantel":
            self.y_sabuk = float(P["perut"][1])

        # profil badan: (tinggi, setengah lebar, tebal depan, tebal belakang, geser x)
        d = self.dalam
        x = lambda n: float(P[n][0])
        self.profil = np.array([
            (self.y_selangkang, self.pinggul * 0.58, 0.42 * d, 0.62 * d, x("pinggul")),
            (self.y_pinggul - 0.015 * H, self.pinggul * 0.98, 0.78 * d, 1.14 * d, x("pinggul")),
            (self.y_pinggul + 0.035 * H, self.pinggul, 0.82 * d, 0.92 * d, x("pinggul")),
            (P["perut"][1], self.pinggang, 0.80 * d, 0.66 * d, x("perut")),
            ((P["perut"][1] + P["dada"][1]) / 2, (self.pinggang + self.dada) / 2, 0.93 * d, 0.80 * d, x("perut")),
            (P["dada"][1] - 0.012 * H, self.dada, 1.06 * d, 0.90 * d, x("dada")),
            (self.y_bahu - 0.03 * H, max(self.dada, self.bahu * 0.93), 0.92 * d, 0.95 * d, x("dada")),
            (self.y_bahu + 0.008 * H, self.bahu * 0.93, 0.70 * d, 0.82 * d, x("dada")),
            ((self.y_bahu + self.y_leher) / 2 + 0.008 * H, self.bahu * 0.58, 0.55 * d, 0.66 * d, x("leher")),
            (self.y_leher + 0.006 * H, self.leher * 1.25, 0.42 * d, 0.48 * d, x("leher")),
        ])

    def badan(self, y, tambah=0.0):
        t = self.profil
        ambil = lambda i: np.interp(y, t[:, 0], t[:, i])
        return ambil(4), ambil(1) + tambah, ambil(2) + tambah, ambil(3) + tambah

    def cincin_badan(self, nu, y, tambah=0.0, riak=None):
        x, w, f, b = self.badan(y, tambah)
        G = _cincin(nu, np.array([x, y, 0.0]), ARAH["x"], ARAH["z"], w, f, b, 2.35)
        if riak is not None:
            G = np.array([x, y, 0.0]) + (G - [x, y, 0.0]) * riak[:, None]
        return G

    def jari2(self, nama, f, dasar, lo=0.8, hi=1.45):
        """Jari-jari anggota badan: anatomi, disesuaikan dengan lebar pada foto."""
        a, b = self.P[nama[0]], self.P[nama[1]]
        p = a + (b - a) * f
        d = _n((b - a)[:2])
        q = np.array([p[0] + self.cx, self.H - p[1]])
        plus, minus = self.foto.lebar_tegak(q, np.array([d[0], -d[1]]), dasar * 2.6)
        ukur = (plus + minus) / 2 if max(plus, minus) < 1.4 * min(plus, minus) + 3 else min(plus, minus)
        return _jepit(ukur, dasar * lo, dasar * hi)


# ---------------------------------------------------------------- kepala
_KEPALA = np.array([     # Y (dagu=0, ubun=1), lebar, depan, belakang (kelipatan setengah lebar)
    (0.00, 0.20, 0.66, 0.04), (0.05, 0.46, 0.90, 0.16), (0.13, 0.68, 0.95, 0.30), (0.24, 0.83, 0.94, 0.52),
    (0.35, 0.93, 0.93, 0.82), (0.48, 0.98, 0.93, 1.00), (0.58, 1.00, 0.98, 1.10), (0.70, 0.99, 0.98, 1.13),
    (0.82, 0.91, 0.89, 1.02), (0.91, 0.74, 0.69, 0.80), (0.97, 0.47, 0.44, 0.52), (1.00, 0.12, 0.11, 0.13)])


def _muka_kepala(t, sudut, Y, wajah=True):
    """Titik permukaan kepala pada sudut keliling dan tinggi Y (array sebentuk)."""
    a = t.a
    w, f, b = (np.interp(Y, _KEPALA[:, 0], _KEPALA[:, i]) * a for i in (1, 2, 3))
    s, c = np.sin(sudut), np.cos(sudut)
    x = np.sign(s) * np.abs(s) ** (2 / 2.2) * w
    z = np.sign(c) * np.abs(c) ** (2 / 2.2) * np.where(c >= 0, f, b)
    if wajah:
        X = x / a
        depan = _tangga(0.15, 0.55, c)
        ex, ey, ny, my = t.ex, t.ey, t.ny, t.my
        mata = _g(X, -ex, 0.21) + _g(X, ex, 0.21)
        d = -0.17 * mata * _g(Y, ey, 0.047)                                    # rongga mata
        d += 0.055 * (_g(X, -ex, 0.27) + _g(X, ex, 0.27)) * _g(Y, ey + 0.078, 0.028)     # alis
        d += 0.035 * mata * (_g(Y, ey + 0.033, 0.012) + 0.6 * _g(Y, ey - 0.035, 0.012))  # kelopak
        batang = np.clip((ey + 0.03 - Y) / max(ey - ny + 0.01, 0.05), 0, 1) ** 1.3 * _tangga(ny - 0.035, ny - 0.005, Y)
        d += 0.24 * batang * _g(X, 0, 0.11)                                     # batang hidung
        d += 0.09 * _g(X, 0, 0.14) * _g(Y, ny + 0.012, 0.03)                   # ujung hidung
        d += 0.085 * (_g(X, -0.16, 0.085) + _g(X, 0.16, 0.085)) * _g(Y, ny, 0.022)       # cuping
        d += 0.075 * _g(X, 0, 0.26) * _g(Y, my + 0.022, 0.017)                 # bibir atas
        d += 0.085 * _g(X, 0, 0.22) * _g(Y, my - 0.03, 0.02)                   # bibir bawah
        d -= 0.075 * _g(X, 0, 0.3) * _g(Y, my - 0.004, 0.008)                  # belahan mulut
        d += 0.07 * _g(X, 0, 0.26) * _g(Y, 0.065, 0.045)                       # dagu
        d += 0.04 * (_g(X, -0.6, 0.22) + _g(X, 0.6, 0.22)) * _g(Y, ey - 0.13, 0.085)     # tulang pipi
        z = z + d * depan * a
    y = t.y_dagu + Y * t.hh
    return np.stack([t.hx + x, y, t.zk + z], -1)


def _sebar(n, titik, rapat):
    """n nilai naik dari titik[0] ke titik[-1], lebih rapat di tempat 'rapat' besar."""
    x = np.linspace(titik[0], titik[-1], 400)
    k = np.cumsum(np.interp(x, titik, rapat))
    k = (k - k[0]) / (k[-1] - k[0])
    return np.interp(np.linspace(0, 1, n), k, x)


def _sudut_wajah(nu):
    s = np.linspace(-1, 1, nu, endpoint=False) + 1 / nu
    return np.pi * np.sign(s) * np.abs(s) ** 1.45


def _bagian_kepala(t, bahan, f):
    a, hh = t.a, t.hh
    nu, nv = _genap(44 * f, 16), _genap(36 * f, 14)
    sudut = np.r_[_sudut_wajah(nu)]
    Y = _sebar(nv, [0.0, 0.1, 0.2, 0.34, 0.6, 0.7, 1.0], [1.4, 2.2, 3.0, 2.6, 2.0, 0.8, 0.7])
    S, YY = np.meshgrid(sudut, Y)
    hasil = [Bagian("kepala", "kepala", _muka_kepala(t, S, YY), bahan["kulit"], prio=5, warna="rata",
                    petak=(768, 768))]
    # bola mata
    r = 0.165 * a
    nb, nr = _genap(14 * f, 8), max(5, int(round(9 * f)))
    for nama, tanda in (("A", -1), ("B", 1)):
        x = t.hx + tanda * t.ex * a
        dasar = _muka_kepala(t, np.array(np.arcsin(tanda * t.ex * 0.96)), np.array(t.ey))
        pusat = np.array([x, t.y_mata, dasar[2] - 0.62 * r])
        G = []
        for q in np.linspace(-0.97, 0.97, nr):
            rr = r * np.sqrt(1 - q * q)
            G.append(_cincin(nb, pusat + [0, q * r * 0.82, 0], ARAH["x"], ARAH["z"], rr * 1.05, rr, rr))
        hasil.append(Bagian("mata" + nama, "mata", G, bahan["mata"], prio=7, warna="rata", petak=(160, 128)))
    # telinga
    y0 = t.y_dagu + (t.ey - 0.06) * hh
    th, lebar, tebal = 0.135 * hh, 0.21 * a, 0.1 * a
    n_u, n_v = _genap(16 * f, 8), max(6, int(round(11 * f)))
    w_mata = np.interp(t.ey - 0.06, _KEPALA[:, 0], _KEPALA[:, 1]) * a
    for nama, tanda in (("A", -1), ("B", 1)):
        G = []
        for q in np.linspace(-0.96, 0.96, n_v):
            rr = np.sqrt(1 - q * q) * (1.0 if q > 0 else 0.86)
            s_ = np.arange(n_u) * 2 * np.pi / n_u
            zz = np.cos(s_) * lebar * rr                     # depan - belakang
            xx = np.sin(s_) * tebal * np.sqrt(1 - q * q)     # keluar - ke dalam
            tepi = np.clip((q ** 2 + np.cos(s_) ** 2 * (1 - q * q)) ** 0.5, 0, 1)
            luar = np.sin(s_) * tanda > 0
            cekung = np.where(luar, -0.075 * a * _g(q, -0.12, 0.45) * _g(np.cos(s_), 0.2, 0.5)
                              + 0.05 * a * _tangga(0.7, 0.97, tepi), 0.0)
            mekar = 0.11 * a * np.clip((lebar * rr - zz) / (2 * lebar), 0, 1)
            x = t.hx + tanda * (w_mata * 0.98 + mekar) + xx + tanda * cekung
            y = np.full(n_u, y0 + q * th)
            z = t.zk - 0.07 * a + zz - 0.18 * q * th
            G.append(np.stack([x, y, z], -1))
        hasil.append(Bagian("telinga" + nama, "telinga", G, bahan["kulit"], prio=6, warna="rata", petak=(128, 160)))
    return hasil


def _garis_rambut(sudut):
    """Tinggi (0..1) batas tumbuh rambut pada tiap sudut keliling kepala."""
    s = np.abs((sudut + np.pi) % (2 * np.pi) - np.pi)
    return np.interp(s, [0, 0.55, 0.9, 1.15, 1.45, 1.75, 2.1, 2.6, np.pi],
                     [0.80, 0.78, 0.66, 0.50, 0.60, 0.50, 0.26, 0.17, 0.16])


def _kulit_kepala(t, sudut, Y, tebal):
    """Titik di atas kulit kepala setinggi 'tebal'."""
    p = _muka_kepala(t, sudut, Y, wajah=False)
    pusat = np.array([t.hx, t.y_dagu + 0.55 * t.hh, t.zk])
    d = p - pusat
    d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)
    return p + d * np.asarray(tebal)[..., None]


def _bagian_rambut(t, k, bahan, f):
    jenis, foto, a, hh = k["rambut"], t.foto, t.a, t.hh
    if jenis == "botak":
        return []
    H = t.H
    y_dahi = t.y_dagu + 0.72 * hh
    kiri, kanan = foto.lari(H - y_dahi, t.hx + t.cx)
    lebih = _jepit((kanan - kiri) / 2 - a, 0.07 * a, 0.3 * a)
    tinggi_lebih = _jepit(t.P["kepala_atas"][1] - (t.y_dagu + hh), 0.05 * a, 0.3 * a)
    hasil = []
    if jenis == "tudung":
        return _bagian_tudung(t, bahan, f)
    nu, nv = _genap(36 * f, 14), max(6, int(round(14 * f)))
    sudut = np.arange(nu) * 2 * np.pi / nu - np.pi + np.pi / nu
    rng = np.random.default_rng(11)
    gerigi = rng.normal(0, 1, nu)
    gerigi = (gerigi + np.roll(gerigi, 1)) / 2
    awal = _garis_rambut(sudut) + 0.014 * gerigi
    if jenis == "topi":
        awal = np.maximum(awal, np.where(np.abs(sudut) < 2.0, 0.7, 0.5))
    V = np.linspace(0, 1, nv)
    Y = awal[None, :] + (0.995 - awal[None, :]) * V[:, None]
    S = np.broadcast_to(sudut, Y.shape)
    jambul = 1 + 0.22 * np.sin(sudut * 9 + 1.7) * 0.6 + 0.12 * gerigi           # gumpalan helai
    tebal = (lebih * (1 - _tangga(0.6, 1.0, Y)) + tinggi_lebih * _tangga(0.6, 1.0, Y))
    tipis = _tangga(0.0, 0.22, V)[:, None]
    tebal = np.maximum(tebal * (0.25 + 0.75 * tipis) * jambul, 0.035 * a)
    bahan_r = bahan["rambut"] if jenis != "topi" else bahan["kain"]
    hasil.append(Bagian("topi" if jenis == "topi" else "rambut", "topi" if jenis == "topi" else "rambut",
                        _kulit_kepala(t, S, Y, tebal), bahan_r, dalam=_kulit_kepala(t, S, Y, -0.03 * a),
                        prio=8, warna="rata", petak=(640, 640)))
    if jenis == "topi":
        n2 = max(8, _genap(14 * f, 8))
        s2 = np.linspace(-1.25, 1.25, n2)
        G = []
        for q in np.linspace(0, 1, 5):
            p = _kulit_kepala(t, s2, np.full(n2, 0.72), np.full(n2, lebih * 0.7))
            maju = 0.62 * a * q * np.cos(s2 * 1.15).clip(0)
            G.append(p + np.stack([np.sin(s2) * maju * 0.3, -0.04 * a * q * np.ones(n2), np.cos(s2) * maju], -1))
        G = np.array(G)
        hasil.append(Bagian("lidah_topi", "topi", G, bahan["kain"], dalam=G - [0, 0.07 * a, 0], lingkar=False,
                            prio=9, warna="rata", petak=(256, 160)))
    if jenis in ("sebahu", "panjang"):
        akhir = t.y_bahu - (0.005 if jenis == "sebahu" else 0.13) * H
        n_u, n_v = _genap(30 * f, 12), max(8, int(round(18 * f)))
        s3 = np.linspace(1.15, 2 * np.pi - 1.15, n_u)
        y_atas = t.y_dagu + 0.72 * hh
        G = []
        for q in np.linspace(0, 1, n_v):
            y = y_atas + (akhir - y_atas) * q
            Yk = np.full(n_u, max((y - t.y_dagu) / hh, 0.5))
            p = _kulit_kepala(t, s3, Yk, np.full(n_u, lebih * 0.9 + 0.04 * a))
            p[:, 1] = y
            lebar = 1 + 0.28 * _tangga(0.35, 1.0, q) + 0.035 * np.sin(s3 * 11 + q * 7)
            p[:, 0] = t.hx + (p[:, 0] - t.hx) * lebar
            mundur = _tangga(0.25, 0.7, q)
            if y < t.y_leher:                                   # tergerai di punggung, bukan menembus badan
                _, _, _, bel = t.badan(y)
                w_bel = _tangga(-0.25, 0.3, -np.cos(s3))        # bagian belakang dan samping belakang
                p[:, 2] = np.where(w_bel > 0, np.minimum(p[:, 2], p[:, 2] * (1 - w_bel) - (bel + 0.018 * H) * w_bel),
                                   p[:, 2])
            p[:, 2] -= 0.1 * a * mundur * np.clip(np.sin(s3) ** 2, 0, 1)
            G.append(p)
        G = np.array(G)
        dalam = G.copy()
        pusat = np.array([t.hx, 0, t.zk])
        d = G - pusat
        d[..., 1] = 0
        d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)
        tebal = np.interp(np.linspace(0, 1, n_v), [0, 0.6, 1], [0.13, 0.11, 0.03])[:, None, None] * a
        dalam = G - d * tebal
        hasil.append(Bagian("rambut_urai", "rambut", G, bahan["rambut"], dalam=dalam, lingkar=False, prio=1,
                            warna="rata", petak=(640, 640)))
    if jenis == "kuncir":
        pangkal = _kulit_kepala(t, np.array(np.pi), np.array(0.56), np.array(lebih * 0.6))
        titik = [pangkal, pangkal + [0, -0.1 * hh, -0.42 * a], pangkal + [0, -0.6 * hh, -0.5 * a],
                 pangkal + [0, -1.2 * hh, -0.3 * a]]
        fk = np.linspace(0, 1, max(7, int(round(14 * f))))
        hasil.append(Bagian("kuncir", "rambut", _pipa(titik, [(0, 0.2 * a), (0.2, 0.34 * a), (0.7, 0.24 * a), (1, 0.04 * a)],
                            fk, _genap(12 * f, 8), 0.75), bahan["rambut"], prio=1, warna="rata", petak=(192, 384)))
    return hasil


def _bagian_tudung(t, bahan, f):
    """Tudung dari puncak siluet sampai bahu, bermulut di depan wajah, punya tebal."""
    a, hh, H, foto = t.a, t.hh, t.H, t.foto
    puncak = float(t.P["kepala_atas"][1])
    bawah = t.y_leher - 0.025 * H
    nu, nv = _genap(36 * f, 14), max(10, int(round(20 * f)))
    luar, dalam = [], []
    for q in np.linspace(0, 1, nv):                     # dari bahu (0) ke puncak (1)
        y = bawah + (puncak - bawah) * q
        kiri, kanan = foto.lari(H - min(y, puncak - 0.012 * H), t.hx + t.cx)
        w = (kanan - kiri) / 2
        Y = (y - t.y_dagu) / hh
        if Y < 0.15:
            w = _jepit(w, 1.25 * a, 1.75 * a)
        else:
            w = _jepit(w, 1.12 * a * np.sqrt(max(1 - max(Y - 0.75, 0) ** 2 * 3, 0.05)), 1.85 * a)
        tutup = _tangga(0.86, 1.0, q)                   # mengerucut di ubun-ubun
        w *= 1 - 0.9 * tutup ** 1.5
        depan = np.interp(Y, [-0.4, 0.0, 0.5, 0.8, 1.0, 1.2], [0.75, 1.0, 1.2, 1.25, 0.8, 0.25]) * a * (1 - 0.7 * tutup)
        blk = np.interp(Y, [-0.4, 0.0, 0.5, 0.8, 1.0, 1.2], [1.25, 1.2, 1.45, 1.5, 1.2, 0.55]) * a * (1 - 0.6 * tutup)
        buka = np.interp(Y, [-0.4, -0.05, 0.3, 0.65, 0.84, 0.95, 1.2], [0.25, 0.8, 1.12, 1.05, 0.55, 0.04, 0.02])
        sudut = np.linspace(buka, 2 * np.pi - buka, nu)
        riak = 1 + 0.03 * np.sin(sudut * 7 + q * 9) * (1 - q)
        pusat = np.array([t.hx, y, t.zk])
        c = _cincin(nu, pusat, ARAH["x"], ARAH["z"], w, depan, blk, 2.15, sudut)
        c = pusat + (c - pusat) * riak[:, None]
        luar.append(c)
        tebal = 0.11 * a
        dalam.append(pusat + (c - pusat) * np.clip(1 - tebal / np.maximum(np.linalg.norm(c - pusat, axis=1), 1), 0.2, 1)[:, None])
    return [Bagian("tudung", "tudung", luar, bahan["kain"], dalam=dalam, lingkar=False, prio=8, petak=(768, 768))]


# ---------------------------------------------------------------- badan dan pakaian
def _bagian_badan(t, k, bahan, f):
    H, P = t.H, t.P
    hasil = []
    mantel = k["luar"] == "mantel"
    tebal_baju = (0.011 if mantel else 0.006) * H
    nu = _genap(36 * f, 12)
    # leher
    atas = np.array([t.hx, t.y_dagu + 0.2 * t.hh, t.zk - 0.3 * t.a])
    bawah = np.array([float(P["leher"][0]), t.y_leher - 0.03 * H, -0.08 * t.a])
    fk = np.linspace(0, 1, max(5, int(round(7 * f))))
    hasil.append(Bagian("leher", "leher", _pipa([bawah, atas], [(0, t.leher * 1.22), (0.3, t.leher), (1, t.leher * 1.02)],
                        fk, _genap(18 * f, 10)), bahan["kulit"], prio=2, warna="rata", petak=(256, 192)))
    # baju (atau badan mantel)
    y0 = t.y_sabuk - 0.012 * H
    ys = np.r_[np.linspace(y0, t.y_bahu - 0.03 * H, max(7, int(round(16 * f)))),
               np.linspace(t.y_bahu - 0.012 * H, t.y_leher + 0.006 * H, max(4, int(round(7 * f))))]
    sudut = np.arange(nu) * 2 * np.pi / nu
    baju = []
    for y in ys:
        kerut = 1 + 0.022 * np.sin(sudut * 5 + y * 0.045) * _g(y, t.y_sabuk + 0.025 * H, 0.025 * H)
        baju.append(t.cincin_badan(nu, y, tebal_baju, kerut))
    hasil.append(Bagian("mantel" if mantel else "baju", "baju", baju, bahan["luar" if mantel else "baju"], prio=3,
                        petak=(768, 768)))
    # kerah: pita bertebal yang sedikit mekar
    nk = _genap(24 * f, 12)
    s2 = np.linspace(0.22, 2 * np.pi - 0.22, nk)
    pusat = np.array([float(P["leher"][0]), 0, -0.05 * t.a])
    luar, dalam = [], []
    for q in np.linspace(0, 1, 4):
        y = t.y_leher - 0.006 * H + 0.026 * H * q
        r = t.leher * (1.42 + 0.2 * q) + tebal_baju * 0.5
        c = _cincin(nk, pusat + [0, y, 0], ARAH["x"], ARAH["z"], r, r * 0.95, r, 2.0, s2)
        c[:, 1] -= 0.012 * H * q * np.clip(np.cos(s2), 0, 1) ** 3
        luar.append(c)
        dalam.append(pusat + [0, y, 0] + (c - pusat - [0, y, 0]) * [1 - 0.14, 1, 1 - 0.14])
    hasil.append(Bagian("kerah", "kerah", luar, bahan["luar" if mantel else "baju"], dalam=dalam, lingkar=False,
                        prio=4, petak=(384, 128)))
    # panggul celana (atau bagian atas rok)
    tebal_celana = 0.003 * H
    ys = np.linspace(t.y_selangkang, t.y_sabuk + 0.008 * H, max(6, int(round(11 * f))))
    hasil.append(Bagian("panggul", "panggul", [t.cincin_badan(nu, y, tebal_celana) for y in ys], bahan["celana"],
                        prio=2, petak=(640, 384)))
    # sabuk
    ys = t.y_sabuk + np.array([-0.014, -0.012, 0.012, 0.014]) * H
    lebih = tebal_baju + np.array([0.002, 0.008, 0.008, 0.002]) * H
    hasil.append(Bagian("sabuk", "sabuk", [t.cincin_badan(nu, y, d) for y, d in zip(ys, lebih)], bahan["sabuk"],
                        prio=6, petak=(768, 96)))
    return hasil


def _bagian_lengan(t, k, bahan, f):
    H, P = t.H, t.P
    mantel = k["luar"] == "mantel"
    hasil = []
    nu = _genap(16 * f, 8)
    for s, tanda in (("A", -1), ("B", 1)):
        bahu, siku, wrist = P["bahu" + s], P["siku" + s], P["tangan" + s]
        pangkal = bahu + _n(np.array([-tanda, -0.15, 0])) * 0.022 * H
        titik = [pangkal, bahu, siku, wrist]
        _, jarak = _jalur(titik, [0])
        fb, fs = jarak[1] / jarak[-1], jarak[2] / jarak[-1]
        r_atas = t.jari2(("bahu" + s, "siku" + s), 0.55, 0.029 * H, 0.82, 1.5)
        r_siku = t.jari2(("bahu" + s, "siku" + s), 0.97, 0.024 * H, 0.82, 1.5)
        r_bawah = t.jari2(("siku" + s, "tangan" + s), 0.3, 0.026 * H, 0.82, 1.5)
        r_wrist = t.jari2(("siku" + s, "tangan" + s), 0.93, 0.0165 * H, 0.85, 1.3)
        jari = [(0, r_atas * 0.9), (fb, r_atas * 1.16), ((fb + fs) / 2, r_atas), (fs, r_siku),
                (fs + (1 - fs) * 0.3, r_bawah), (1, r_wrist)]
        akhir = {"panjang": 0.985, "tanpa": fb + 0.02}.get(k["lengan"], fb + (1 - fb) * k["akhir_lengan"])
        # kulit lengan di bawah ujung lengan baju
        if akhir < 0.97:
            fk = np.linspace(max(akhir - 0.04, 0), 1.0, max(6, int(round(16 * f * (1 - akhir + 0.2)))))
            hasil.append(Bagian("lengan_kulit" + s, "kulit_lengan", _pipa(titik, [(a, r * 0.93) for a, r in jari], fk, nu),
                                bahan["kulit"], prio=9, warna="rata", petak=(192, 384), bobot=("lengan", s)))
        if k["lengan"] == "tanpa":
            continue
        lebih = (0.008 if mantel else 0.0035) * H
        jari_baju = [(a, r + lebih) for a, r in jari]
        fk = np.linspace(0, akhir, max(8, int(round(20 * f * akhir))))
        fk = np.sort(np.r_[fk, akhir - 0.035, akhir - 0.03])        # manset tegas
        manset = lambda x: (1 + 0.13 * _tangga(akhir - 0.033, akhir - 0.031, x)
                            + 0.075 * np.sin((x - fs) * 120) * _g(x, fs, 0.06)
                            + 0.04 * np.sin(x * 70) * _g(x, fb + 0.06, 0.05))
        hasil.append(Bagian("lengan" + s, "lengan_baju", _pipa(titik, jari_baju, fk, nu, gelombang=manset),
                            bahan["luar" if mantel else "baju"], prio=10, petak=(256, 512), bobot=("lengan", s)))
    return hasil


def _arah_tangan(t, s):
    """Sumbu telapak: d (ke ujung jari), j (ke ibu jari), n (normal telapak / arah jari menekuk)."""
    foto, P, H = t.foto, t.P, t.H
    wrist, ujung = P["tangan" + s], P["ujung_tangan" + s]
    d = _n(ujung - wrist)
    L = _jepit(np.linalg.norm(ujung - wrist), 0.09 * H, 0.112 * H)
    samping = np.array([-d[1], d[0], 0.0])
    q = wrist + d * 0.42 * L
    plus, minus = foto.lebar_tegak(np.array([q[0] + t.cx, H - q[1]]), np.array([d[0], -d[1]]), 0.6 * L)
    # lebar_tegak memakai koordinat gambar (y ke bawah): arah "plus" = -samping
    keluar = -1 if s == "A" else 1
    menghadap = (plus + minus) > 0.4 * L
    if menghadap:                                              # telapak menghadap kamera
        ibu = -samping if plus > minus else samping
        j, n = _n(ibu), np.array([0.0, 0.0, 1.0])
    else:                                                      # telapak menghadap badan, ibu jari ke depan
        j = np.array([0.0, 0.0, 1.0])
        n = samping if samping[0] * keluar < 0 else -samping
    j = _n(j - d * (j @ d))
    n = _n(n - d * (n @ d) - j * (n @ j))
    return wrist, d, j, n, L, menghadap


def _bagian_tangan(t, k, bahan, f):
    hasil, info = [], []
    nu_jari = _genap(8 * f, 6)
    for s in "AB":
        wrist, d, j, n, L, menghadap = _arah_tangan(t, s)
        info.append(menghadap)
        # telapak
        G = []
        nt = _genap(14 * f, 8)
        for q, lb, tb in ((-0.06, 0.125, 0.078), (0.06, 0.16, 0.082), (0.2, 0.21, 0.08), (0.36, 0.215, 0.07),
                          (0.48, 0.212, 0.06), (0.53, 0.18, 0.045)):
            G.append(_cincin(nt, wrist + d * q * L, j, n, lb * L, tb * L, tb * L, 2.8))
        hasil.append(Bagian("telapak" + s, "tangan", G, bahan["kulit"], prio=11, warna="rata", petak=(256, 256),
                            bobot=("tetap", "tangan" + s)))

        def jari(nama, pangkal, arah, tekuk_ke, ruas, lentur, r, petak):
            titik, a = [pangkal - arah * 0.035 * L, pangkal], arah
            for panjang, sudut in zip(ruas, lentur):
                sumbu = _n(np.cross(a, tekuk_ke))
                a = Rotation.from_rotvec(sumbu * np.radians(sudut)).apply(a)
                titik.append(titik[-1] + a * panjang * L)
            _, jarak = _jalur(titik, [0])
            sambung = jarak[2:-1] / jarak[-1]
            fk = np.sort(np.r_[np.linspace(0, 1, max(5, int(round(8 * f)))), sambung, 0.955])
            profil = [(0, r * 1.05), (0.5, r * 0.96), (0.93, r * 0.8), (0.985, r * 0.58), (1, r * 0.3)]
            buku = lambda x: 1 + sum(0.1 * _g(x, c, 0.035) for c in sambung)
            g = _pipa(titik, [(a_, b_ * L) for a_, b_ in profil], fk, nu_jari, 0.92, acuan=-tekuk_ke, gelombang=buku)
            b = Bagian(nama + s, "jari", g, bahan["kulit"], prio=12, warna="rata", petak=petak,
                       bobot=("tetap", "tangan" + s))
            b.sambung, b.dorsal = sambung, -tekuk_ke
            hasil.append(b)

        for nama, geser, panjang, sebar, r in (("telunjuk", 0.147, 0.425, 7, 0.05), ("tengah", 0.047, 0.465, 1, 0.052),
                                               ("manis", -0.052, 0.43, -5, 0.049), ("kelingking", -0.147, 0.345, -12, 0.043)):
            pangkal = wrist + d * 0.5 * L + j * geser * L
            arah = _n(d * np.cos(np.radians(sebar)) + j * np.sin(np.radians(sebar)))
            jari(nama, pangkal, arah, n, (panjang * 0.46, panjang * 0.3, panjang * 0.24), (7, 13, 9), r, (96, 256))
        # ibu jari: pangkal lebih rendah, menyerong keluar dan memutar menghadap jari lain
        pangkal = wrist + d * 0.13 * L + j * 0.14 * L + n * 0.02 * L
        arah = _n(d * 0.7 + j * 0.66 + n * 0.27)
        tekuk = _n(n * 0.55 - j * 0.83)
        jari("jempol", pangkal, arah, tekuk, (0.235, 0.165, 0.125), (0, 14, 12), 0.064, (112, 224))
    return hasil, info


def _bagian_tungkai(t, k, bahan, f):
    H, P, foto = t.H, t.P, t.foto
    hasil = []
    nu = _genap(20 * f, 8)
    tertutup = k["luar"] == "mantel" or k["bawah"] == "rok"
    sepatu = k["sepatu"] == "sepatu"
    for s, tanda in (("A", -1), ("B", 1)):
        paha, lutut, kaki = P["paha" + s], P["lutut" + s], P["kaki" + s]
        titik = [paha + [-tanda * 0.004 * H, 0.012 * H, 0], lutut, kaki]
        _, jarak = _jalur(titik, [0])
        fl = jarak[1] / jarak[-1]
        ukur = lambda a, b, x, dasar: dasar if tertutup else t.jari2((a, b), x, dasar, 0.82, 1.35)
        r_paha = ukur("paha" + s, "lutut" + s, 0.45, 0.043 * H)
        r_lutut = ukur("paha" + s, "lutut" + s, 0.96, 0.031 * H)
        r_betis = ukur("lutut" + s, "kaki" + s, 0.3, 0.033 * H)
        r_mata = t.jari2(("lutut" + s, "kaki" + s), 0.93, 0.022 * H, 0.85, 1.25)
        anatomi = [(0, min(r_paha * 1.2, t.pinggul * 0.56)), (fl * 0.45, r_paha), (fl, r_lutut),
                   (fl + (1 - fl) * 0.28, r_betis), (1, r_mata)]
        di_lutut = lambda x: fl + (1 - fl) * x
        akhir_sepatu = di_lutut(k["awal_sepatu"]) if sepatu else 1.0
        if k["bawah"] == "panjang":
            akhir = min(akhir_sepatu + 0.02, 0.975)
            jari = [(0, anatomi[0][1] + 0.005 * H), (fl * 0.45, r_paha + 0.006 * H), (fl, r_lutut + 0.008 * H),
                    (fl + (1 - fl) * 0.45, max(r_betis, r_lutut) + 0.004 * H), (1, max(r_mata * 1.35, r_lutut * 0.86))]
        elif k["bawah"] == "pendek":
            akhir = di_lutut(0.0) - 0.02
            jari = [(a, r + 0.008 * H) for a, r in anatomi]
        else:
            akhir, jari = None, None
        if k["bawah"] != "panjang":
            awal = max((akhir or 0.3) - 0.06, 0.0)
            fk = np.linspace(awal, min(akhir_sepatu + 0.02, 1.0), max(8, int(round(18 * f))))
            hasil.append(Bagian("kaki_kulit" + s, "kulit_kaki", _pipa(titik, anatomi, fk, nu), bahan["kulit"], prio=1,
                                warna="rata", petak=(256, 512), bobot=("tungkai", s)))
        if akhir is not None:
            fk = np.linspace(0, akhir, max(9, int(round(24 * f * akhir))))
            fk = np.sort(np.r_[fk, akhir - 0.02])
            kerut = lambda x: (1 + 0.065 * np.sin((x - fl) * 110) * _g(x, fl, 0.055)
                               + 0.05 * np.sin(x * 150) * _g(x, akhir - 0.07, 0.045)
                               + 0.07 * _tangga(akhir - 0.02, akhir - 0.018, x))
            hasil.append(Bagian("celana" + s, "celana", _pipa(titik, jari, fk, nu, gelombang=kerut), bahan["celana"],
                                prio=3, petak=(384, 640), bobot=("tungkai", s)))
        hasil += _bagian_kaki(t, k, bahan, f, s, tanda, titik, fl, r_mata, r_betis)
    return hasil


def _bagian_kaki(t, k, bahan, f, s, tanda, titik, fl, r_mata, r_betis):
    """Sepatu / bot dengan sol sendiri, atau telapak telanjang dengan lima jari."""
    H, P = t.H, t.P
    kaki = P["kaki" + s]
    dasar = float(P["ujung_kaki" + s][1])
    alas = min(dasar, kaki[1] - 0.03 * H)
    tinggi = kaki[1] - alas
    sepatu = k["sepatu"] == "sepatu"
    FL = 0.15 * H
    hadap = Rotation.from_euler("y", tanda * 9, degrees=True)
    depan, sisi = hadap.apply(ARAH["z"]), hadap.apply(ARAH["x"])
    kiri, kanan = t.foto.lari(H - (alas + 0.022 * H), kaki[0] + t.cx)
    lebar = _jepit((kanan - kiri) / 2, 0.022 * H, 0.036 * H) * (1.0 if sepatu else 0.9)
    pusat = np.array([(P["kaki" + s][0] + P["ujung_kaki" + s][0]) / 2, alas, 0.0])
    nu, hasil = _genap(18 * f, 10), []

    def loft(z, w, atas, bawah, angkat, e, nama, jenis, bh, petak):
        G = []
        for zz, ww, ha, hb, yy in zip(z, w, atas, bawah, angkat):
            G.append(_cincin(nu, pusat + depan * zz * FL + [0, yy, 0], sisi, ARAH["y"], ww * lebar, ha, hb, e))
        return Bagian(nama + s, jenis, G, bh, prio=13, petak=petak, warna="baris" if jenis == "sepatu" else "rata",
                      bobot=("tetap", "kaki" + s))

    z = [-0.30, -0.27, -0.16, 0.02, 0.20, 0.38, 0.55, 0.66, 0.70]
    w = [0.45, 0.78, 0.93, 0.92, 1.0, 1.08, 0.92, 0.62, 0.25]
    pt = np.array([0.45, 0.72, 0.95, 1.02, 0.66, 0.46, 0.36, 0.25, 0.12])
    if sepatu:
        sol = 0.011 * H
        naik = [sol + 0.27 * tinggi] * 7 + [sol + 0.27 * tinggi + 0.002 * H, sol + 0.27 * tinggi + 0.004 * H]
        hasil.append(loft(z, w, pt * tinggi * 0.85, [0.3 * tinggi] * 9, naik, 2.5, "sepatu", "sepatu", bahan["sepatu"],
                          (384, 384)))
        hasil.append(loft(z, np.array(w) * 1.1, [sol * 0.55] * 9, [sol * 0.5] * 9,
                          [sol * 0.5] * 7 + [sol * 0.6, sol * 0.7], 4.0, "sol", "sol", bahan["sol"], (384, 96)))
        # leher sepatu / bot dari pergelangan ke atas
        f0 = fl + (1 - fl) * min(k["awal_sepatu"], 0.93)
        fk = np.sort(np.r_[np.linspace(f0, 1.0, max(5, int(round(11 * f * (1 - k["awal_sepatu"]) + 4)))), f0 + 0.012])
        bot = k["awal_sepatu"] < 0.85
        r_atas = (max(r_betis, r_mata) + (0.012 if bot else 0.006) * H)
        if bot:                                  # lebar mulut bot dibaca dari foto
            x = min(k["awal_sepatu"] + 0.08, 0.9)
            r_atas = max(r_atas, t.jari2(("lutut" + s, "kaki" + s), x, r_atas, 0.95, 1.4))
        jari = [(f0, r_atas * 1.04), (min(f0 + 0.05, 0.99), r_atas * 0.96), (min(f0 + 0.45 * (1 - f0), 0.995),
                max(r_mata + 0.012 * H, r_atas * 0.82)), (1, r_mata + 0.01 * H)]
        if not bot:                              # sepatu pendek: kerah memeluk pergelangan, tidak mengembang
            jari = [(f0, r_mata + 0.006 * H), ((f0 + 1) / 2, r_mata + 0.009 * H), (1, r_mata + 0.012 * H)]
        lipat = lambda x: 1 + 0.04 * np.sin(x * 160) * _g(x, 0.95, 0.03) + (0.06 if bot else 0.0) * (x < f0 + 0.011)
        hasil.append(Bagian("bot" + s, "sepatu", _pipa(titik, jari, fk, nu, gelombang=lipat), bahan["sepatu"], prio=14,
                            petak=(256, 384), bobot=("tungkai", s)))
    else:
        z = [-0.24, -0.21, -0.1, 0.05, 0.22, 0.36, 0.47]
        w = [0.4, 0.7, 0.82, 0.82, 0.95, 1.05, 0.9]
        pt = np.array([0.5, 0.75, 0.98, 1.0, 0.62, 0.4, 0.24])
        hasil.append(loft(z, w, pt * tinggi * 0.75, [0.2 * tinggi] * 7, [0.2 * tinggi] * 4 + [0.19 * tinggi] * 3, 2.6,
                          "telapak_kaki", "kulit_kaki", bahan["kulit"], (384, 384)))
        besar = (0.30, 0.2, 0.19, 0.18, 0.17)
        panjang = (0.15, 0.13, 0.12, 0.105, 0.09)
        x = (-0.56, -0.12, 0.2, 0.48, 0.74)                 # ibu jari di sisi dalam
        for i in range(5):
            r = besar[i] * lebar * 0.85
            a = pusat + sisi * (-tanda) * (-x[i]) * lebar + depan * 0.44 * FL + [0, r, 0]
            fk = np.linspace(0, 1, 5)
            g = _pipa([a, a + depan * panjang[i] * FL], [(0, r), (0.7, r * 0.95), (1, r * 0.45)], fk, _genap(8 * f, 6), 0.85,
                      acuan=ARAH["y"])
            hasil.append(Bagian(f"jari_kaki{i}{s}", "kulit_kaki", g, bahan["kulit"], prio=15, warna="rata",
                                petak=(64, 64), bobot=("tetap", "kaki" + s)))
    return hasil


def _bagian_juntai(t, k, bahan, f):
    """Mantel (terbuka di depan) atau rok: jatuh karena berat, berlipat, punya tebal."""
    mantel, rok = k["luar"] == "mantel", k["bawah"] == "rok"
    if not (mantel or rok):
        return []
    H, P, foto = t.H, t.P, t.foto
    atas = t.y_sabuk + 0.004 * H
    bawah = max(H - k["ujung_luar"], 0.04 * H)
    bawah = min(bawah, atas - 0.1 * H)
    nu, nv = _genap(48 * f, 18), max(8, int(round(20 * f)))
    # setengah lebar tiap ketinggian dari tepi terluar siluet (tangan di atas pinggul diabaikan)
    ys = np.linspace(atas, bawah, nv)
    lengan = np.zeros(foto.mask.shape, np.uint8)
    for s_ in "AB":
        jalur = [_px(t, P[n + s_]) for n in ("bahu", "siku", "tangan", "ujung_tangan")]
        cv2.polylines(lengan, [np.int32(jalur)], False, 1, int(0.085 * H))
    tanpa_lengan = foto.mask & (lengan == 0)
    lebar = []
    for y in ys:
        xs = np.flatnonzero(tanpa_lengan[int(_jepit(H - y, 0, H - 1))]) - t.cx
        xs = xs[np.abs(xs) < 0.24 * H]
        ukur = (xs.max() - xs.min()) / 2 if len(xs) else t.pinggul
        lebar.append(_jepit(ukur, t.pinggul * 1.06, t.pinggul * 2.3))
    lebar = ndimage.gaussian_filter1d(np.maximum.accumulate(np.array(lebar)), 1.0)
    lebar[0] = t.pinggang + 0.012 * H
    lebar = np.maximum(lebar, [t.badan(y)[1] + 0.012 * H for y in ys])
    buka = np.zeros(nv)
    if mantel:
        cx = float(P["pinggul"][0]) + t.cx
        for i, y in enumerate(ys):
            baris = int(_jepit(H - y, 8, H - 9))
            isi = tanpa_lengan[baris]
            tepi = []
            for arah in (-1, 1):
                # dari tepi luar ke dalam selama warnanya masih warna mantel
                luar_x = next((x for x in range(int(0.22 * H), 0, -3)
                               if 0 <= cx + arah * x < foto.W and isi[int(cx + arah * x)]), None)
                if luar_x is None:
                    continue
                acuan = foto.median(cx + arah * (luar_x - 0.016 * H), baris, 6)
                x = luar_x - 0.016 * H
                while x > 0.012 * H:
                    w = foto.median(cx + arah * (x - 4), baris, 3)
                    if w is None or _beda(w, acuan) > 13:
                        break
                    x -= 4
                tepi.append(x)
            buka[i] = min(tepi) if tepi else 0.0
        buka = ndimage.median_filter(buka, 3)
        naik = _tangga(0.0, 0.35, np.linspace(0, 1, nv))
        buka = np.clip(np.maximum(buka, 0.02 * H) / lebar, 0.1, 0.8) * naik + 0.1 * (1 - naik)
    luar, dalam = [], []
    tebal = 0.0055 * H
    for i, y in enumerate(ys):
        q = i / (nv - 1)
        x, w, fr, bl = t.badan(max(y, t.y_pinggul), 0.012 * H)
        fr = max(fr, t.pinggul * 0.6, lebar[i] * 0.48) + 0.008 * H * q
        bl = max(bl, t.pinggul * 0.6, lebar[i] * 0.58) + 0.02 * H * q
        sudut = (np.linspace(np.arcsin(buka[i]), 2 * np.pi - np.arcsin(buka[i]), nu) if mantel
                 else np.arange(nu) * 2 * np.pi / nu)
        lipat = 1 + q ** 0.8 * (0.075 if rok else 0.05) * np.sin(sudut * (12 if rok else 9) + 0.6)
        lipat += 0.02 * q * np.sin(sudut * 17 + 2)
        pusat = np.array([x, y, 0.0])
        c = _cincin(nu, pusat, ARAH["x"], ARAH["z"], lebar[i], fr, bl, 2.0, sudut)
        c = pusat + (c - pusat) * lipat[:, None]
        luar.append(c)
        r = np.linalg.norm(c - pusat, axis=1)
        dalam.append(pusat + (c - pusat) * (1 - tebal / np.maximum(r, 1))[:, None])
    nama = "mantel_bawah" if mantel else "rok"
    return [Bagian(nama, "juntai", luar, bahan["luar" if mantel else "celana"], dalam=dalam, lingkar=not mantel,
                   prio=4 if mantel else 5, petak=(1024, 1024), bobot=("juntai", None))]


def _px(t, p):
    return np.array([p[0] + t.cx, t.H - p[1]])


# ================================================================ bobot sendi
def _bobot(t, bagian, nomor, ujung_kain):
    J = len(nomor)
    semua = []
    H, P = t.H, t.P

    for b in bagian:
        v = b.v
        W = np.zeros((len(v), J))
        jenis = b.bobot_jenis if hasattr(b, "bobot_jenis") else b.fungsi_bobot
        kol = lambda nama: nomor[nama]

        def rantai(titik, nama, lebar):
            """Bobot menurut letak sepanjang garis patah, dibaurkan di tiap sendi."""
            pts = np.array([P[n] if isinstance(n, str) else n for n in titik])
            seg = np.diff(pts, axis=0)
            panjang = np.linalg.norm(seg, axis=1)
            awal = np.r_[0, np.cumsum(panjang)]
            jarak, letak = [], []
            for i, (a, d) in enumerate(zip(pts[:-1], seg)):
                s = np.clip((v - a) @ d / max(float(d @ d), 1e-9), 0, 1)
                jarak.append(np.linalg.norm(v - a - s[:, None] * d, axis=1))
                letak.append(awal[i] + s * panjang[i])
            i = np.argmin(jarak, axis=0)
            s = np.array(letak)[i, np.arange(len(v))]
            sisa = np.ones(len(v))
            for n in range(len(nama) - 1, 0, -1):
                w = _tangga(awal[n] - lebar, awal[n] + lebar, s) * sisa
                W[:, kol(nama[n])] += w
                sisa -= w
            W[:, kol(nama[0])] += sisa

        if b.jenis in ("kepala", "mata", "telinga", "topi"):
            W[:, kol("kepala")] = 1
        elif b.jenis == "leher":
            w = _tangga(t.y_leher - 0.005 * H, t.y_dagu + 0.15 * t.hh, v[:, 1])
            W[:, kol("kepala")] = w * 0.8
            W[:, kol("leher")] = (1 - w) * 0.8 + 0.2 * w
            d = 1 - _tangga(t.y_leher - 0.03 * H, t.y_leher, v[:, 1])
            W *= (1 - d)[:, None]
            W[:, kol("dada")] += d
        elif b.jenis in ("rambut", "tudung"):
            w = _tangga(t.y_dagu - 0.01 * H, t.y_dagu + 0.3 * t.hh, v[:, 1])
            if b.jenis == "tudung":
                W[:, kol("kepala")] = w * 0.85
                W[:, kol("dada")] = 1 - w * 0.85
            else:
                W[:, kol("kepala")] = 0.25 + 0.75 * w
                W[:, kol("dada")] = 0.75 * (1 - w)
        elif b.jenis in ("baju", "kerah", "sabuk", "panggul"):
            y = v[:, 1]
            a = _tangga(P["perut"][1] - 0.06 * H, P["perut"][1] + 0.02 * H, y)     # pinggul -> perut
            c = _tangga(P["dada"][1] - 0.07 * H, P["dada"][1] + 0.01 * H, y)       # perut -> dada
            W[:, kol("pinggul")] = 1 - a
            W[:, kol("perut")] = a * (1 - c)
            W[:, kol("dada")] = a * c
            if b.jenis == "baju":
                for s, tanda in (("A", -1), ("B", 1)):
                    x = (v[:, 0] - P["dada"][0]) * tanda
                    w = 0.5 * _tangga(t.bahu * 0.62, t.bahu * 1.02, x) * _tangga(t.y_bahu - 0.09 * H, t.y_bahu - 0.02 * H, y)
                    W *= (1 - w)[:, None]
                    W[:, kol("bahu" + s)] += w
            if b.jenis == "panggul":
                for s, tanda in (("A", -1), ("B", 1)):
                    x = (v[:, 0] - P["pinggul"][0]) * tanda
                    w = 0.75 * _tangga(t.pinggul * 0.02, t.pinggul * 0.5, x) * (
                        1 - _tangga(t.y_selangkang + 0.02 * H, t.y_pinggul + 0.035 * H, y))
                    W *= (1 - w)[:, None]
                    W[:, kol("paha" + s)] += w
        elif jenis and jenis[0] == "lengan":
            s = jenis[1]
            pangkal = P["bahu" + s] + [(0.03 if s == "A" else -0.03) * H, 0, 0]
            rantai([pangkal, "bahu" + s, "siku" + s, "tangan" + s], ["dada", "bahu" + s, "siku" + s], 0.024 * H)
        elif jenis and jenis[0] == "tungkai":
            s = jenis[1]
            atas = P["paha" + s] + [0, 0.05 * H, 0]
            rantai([atas, "paha" + s, "lutut" + s, "kaki" + s, P["kaki" + s] + [0, -0.03 * H, 0]],
                   ["pinggul", "paha" + s, "lutut" + s, "kaki" + s], 0.026 * H)
        elif jenis and jenis[0] == "tetap":
            W[:, kol(jenis[1])] = 1
        elif jenis and jenis[0] == "juntai":
            y = v[:, 1]
            atas, bawah = v[:, 1].max(), v[:, 1].min()
            turun = _tangga(atas, atas - 0.45 * (atas - bawah), y)
            x = v[:, 0] - P["pinggul"][0]
            sisiB = _tangga(-0.45, 0.45, x / np.maximum(np.abs(x).max(), 1))
            # sisi mantel ikut lembar depan, supaya lutut tidak menembus samping saat duduk / jongkok
            muka = _tangga(-0.55, 0.35, v[:, 2] / np.maximum(np.abs(v[:, 2]).max(), 1))
            W[:, kol("pinggul")] = 1 - turun
            for nama, w in (("ujungDA", muka * (1 - sisiB)), ("ujungDB", muka * sisiB),
                            ("ujungBA", (1 - muka) * (1 - sisiB)), ("ujungBB", (1 - muka) * sisiB)):
                W[:, kol(nama)] = turun * w
        else:
            W[:, kol("dada")] = 1
        W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
        semua.append(W)
    return np.concatenate(semua)


# ---------------------------------------------------------------- gerak kain
def _juntai_bergerak(t, klip, P_kain, pos_sendi):
    """Rotasi tulang ujung kain tiap frame: gravitasi, dorongan kaki, dan ayunan berpegas."""
    nomor = {n: i for i, n in enumerate(rangka.SENDI)}
    P = t.P
    bawah = np.array([0, -1.0, 0])
    for c in klip:
        rot = c["rot"]
        F = len(c["waktu"])
        G = []                                    # rotasi dunia dan posisi sendi tiap frame
        for i in range(F):
            R, pos = {}, {}
            for n, j in enumerate(rangka.SENDI):
                lokal = Rotation.from_quat(rot[i, n]).as_matrix()
                if j in rangka.INDUK:
                    induk = rangka.INDUK[j]
                    R[j] = R[induk] @ lokal
                    pos[j] = pos[induk] + R[induk] @ (P[j] - P[induk])
                else:
                    R[j], pos[j] = lokal, c["akar"][i] / t.ukur + t.geser
            G.append((R, pos))
        tambah = np.zeros((F, len(UJUNG_KAIN), 4))
        tambah[..., 3] = 1
        if F > 2:
            dt = float(c["waktu"][1] - c["waktu"][0])
            for u, nama in enumerate(UJUNG_KAIN):
                muka = 1.0 if nama[5] == "D" else -1.0
                s = nama[6]
                luar = -1.0 if s == "A" else 1.0
                arah = []
                for R, pos in G:
                    Rp = R["pinggul"]
                    ke_muka = Rp @ np.array([0, 0, muka])
                    ke_luar = Rp @ np.array([luar, 0, 0])
                    d = bawah.copy()
                    # tungkai yang maju/mundur/terbuka mendorong kain
                    # paha menopang kain sepenuhnya (mis. duduk); betis hanya mendorong sebagian
                    for dari, ke, ikut in (("paha" + s, "lutut" + s, 1.0), ("paha" + s, "kaki" + s, 0.55)):
                        v = _n(pos[ke] - pos[dari])
                        for sumbu, kuat in ((ke_muka, 0.9 if muka > 0 else 0.75), (ke_luar, 0.55)):
                            arah_kaki = float(v @ sumbu)
                            dorong = (arah_kaki - 0.12) * kuat * ikut + max(arah_kaki - 0.7, 0) * 0.5
                            ada = float(d @ sumbu)
                            if dorong > ada and dorong > 0.02:
                                d = _n(d - sumbu * ada + sumbu * dorong)
                    for sumbu in (ke_muka, ke_luar):           # tidak boleh menembus badan
                        k = float(d @ sumbu)
                        if k < -0.06:
                            d = _n(d - sumbu * (k + 0.06))
                    arah.append(_n(d))
                arah = np.array(arah)
                # pegas teredam: kain tertinggal lalu melambai
                x, vel = arah[0].copy(), np.zeros(3)
                jalan = []
                pinggul = np.array([pos["pinggul"] for _, pos in G]) / t.H
                for putaran in range(3):
                    jalan = []
                    for i in range(F):
                        ac = pinggul[(i + 1) % (F - 1)] - 2 * pinggul[i % (F - 1)] + pinggul[(i - 1) % (F - 1)]
                        target = arah[i] - np.clip(ac / max(dt * dt, 1e-4) * 0.04, -0.18, 0.18)
                        vel += ((_n(target) - x) * 90 - vel * 9) * min(dt, 0.08)
                        x = _n(x + vel * min(dt, 0.08))
                        jalan.append(x.copy())
                for i, (R, _) in enumerate(G):
                    Rp = R["pinggul"]
                    d = _n(0.35 * arah[i] + 0.65 * jalan[i])
                    lokal = pose._busur(bawah, Rp.T @ d)
                    q = Rotation.from_matrix(lokal).as_quat()
                    if i and q @ tambah[i - 1, u] < 0:
                        q = -q
                    tambah[i, u] = q
        c["rot"] = np.concatenate([rot, tambah], axis=1)


# ================================================================ tekstur
def _pemilik(foto, t, bagian):
    """Peta: bagian mana yang tampak di tiap piksel foto (dipakai untuk mengambil warnanya sendiri)."""
    peta = np.full((foto.H, foto.W), -1, np.int16)
    daftar = []
    for n, b in enumerate(bagian):
        s = b.v[b.q]
        nz = np.cross(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])
        hadap = nz[:, 2] > 0
        z = s[..., 2].mean(1)
        # lengan di depan badan pada foto, walaupun sumbunya di tengah
        depan_ = 400 if b.jenis in ("kulit_lengan", "lengan_baju", "tangan", "jari") else b.prio * 1.5
        for i in np.flatnonzero(hadap):
            daftar.append((z[i] + depan_, n, s[i]))
    daftar.sort(key=lambda a: a[0])
    for _, n, s in daftar:
        pts = np.c_[s[:, 0] + t.cx, t.H - s[:, 1]]
        cv2.fillConvexPoly(peta, np.round(pts).astype(np.int32), int(n))
    return peta


def _tanpa_bayangan(rgb, daerah, kuat=0.5):
    """Meratakan bayangan lebar pada wajah (mis. dari tudung) tanpa menghapus mata dan mulut."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    w = daerah.astype(np.float32)
    s = max(4.0, np.sqrt(w.sum()) / 6)
    lokal = cv2.GaussianBlur(lab[..., 0] * w, (0, 0), s) / np.maximum(cv2.GaussianBlur(w, (0, 0), s), 1e-3)
    acuan = np.percentile(lab[..., 0][daerah], 65)
    naik = np.clip(acuan - lokal, 0, 70) * kuat
    lab[..., 0] = np.clip(lab[..., 0] + naik * w, 0, 255)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


class _Sumber:
    """Warna foto milik satu bagian, diratakan ke seluruh bidang."""

    def __init__(self, foto, milik, b, k, dalam_mask):
        m = milik & dalam_mask
        if b.jenis == "juntai" and k["luar"] == "mantel" and k.get("warna_celana") is not None:
            d = foto.lab - k["warna_celana"]
            sisa = m & (np.hypot(0.45 * d[..., 0], np.hypot(d[..., 1], d[..., 2])) > 13)
            m = sisa if sisa.sum() > 200 else m
        if b.jenis in ("celana", "panggul") and k.get("warna_celana") is not None:
            d = foto.lab - k["warna_celana"]
            sisa = m & (np.hypot(d[..., 1], d[..., 2]) < 7) & (np.abs(d[..., 0]) < 75)
            m = sisa if sisa.sum() > 200 else m
        if b.jenis in ("kepala", "leher", "jari", "tangan", "kulit_lengan", "kulit_kaki", "telinga"):
            mirip = m & (np.abs(foto.lab[..., 1] - k["warna_wajah"][1]) < 13) \
                      & (np.abs(foto.lab[..., 2] - k["warna_wajah"][2]) < 16)
            if b.jenis == "kepala":
                self.kulit = mirip
            elif mirip.sum() > 0.25 * max(m.sum(), 1) and mirip.sum() > 25:
                m = mirip
        if b.jenis == "leher" or (b.jenis == "telinga" and m.sum() < 60):
            m = m if m.sum() > 60 else None
        self.ada = m is not None and int(m.sum()) >= 25
        if not self.ada:
            warna = k["warna_wajah"] if b.jenis in ("kepala", "leher", "jari", "tangan", "kulit_lengan", "kulit_kaki",
                                                    "telinga") else None
            if b.jenis in ("rambut", "mata"):
                warna = k["warna_rambut"] if k["warna_rambut"] is not None else np.array([70.0, 135, 140])
            if warna is None:
                warna = np.array([90.0, 135, 140])
            rgb = cv2.cvtColor(np.uint8(np.clip(warna, 0, 255))[None, None], cv2.COLOR_LAB2RGB)[0, 0]
            self.gambar = np.full(foto.rgb.shape, rgb, np.uint8)
            self.rata = rgb.astype(np.float32)
            self.baris = np.tile(self.rata, (foto.H, 1))
            self.serat = None
            return
        _, (iy, ix) = ndimage.distance_transform_edt(~m, return_indices=True)
        dasar = foto.rgb
        if b.jenis == "kepala":
            dasar = _tanpa_bayangan(foto.rgb, m)
        self.gambar = dasar[iy, ix]
        acuan = m
        if b.jenis == "kepala" and self.kulit.sum() > 60:
            acuan = self.kulit
        nilai = dasar[acuan].astype(np.float32)
        terang = nilai.sum(1)
        pilih = nilai[(terang >= np.percentile(terang, 25)) & (terang <= np.percentile(terang, 92))]
        self.rata = np.median(pilih if len(pilih) else nilai, axis=0)
        # warna tiap ketinggian (gradasi ikut ke belakang), tanpa rincian kecil
        ys = np.flatnonzero(acuan.any(1))
        med = np.array([np.median(dasar[y][acuan[y]], axis=0) for y in ys], np.float32)
        baris = np.stack([np.interp(np.arange(foto.H), ys, med[:, c]) for c in range(3)], -1)
        baris = ndimage.median_filter(baris, (25, 1))
        baris = ndimage.gaussian_filter1d(baris, 9, axis=0)
        self.baris = (0.7 * baris + 0.3 * self.rata).astype(np.float32)
        # serat halus dari petak terbesar di dalam bagian ini
        d = cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
        y, x = np.unravel_index(d.argmax(), d.shape)
        r = int(min(d[y, x] / 1.42, 40))
        self.serat = None
        if r >= 8:
            petak = cv2.cvtColor(foto.rgb[y - r:y + r, x - r:x + r], cv2.COLOR_RGB2GRAY).astype(np.float32)
            petak -= cv2.GaussianBlur(petak, (0, 0), 3.0)
            self.serat = np.clip(petak, -13, 13)


def _tiga_arah(gambar, P, N, skala):
    """Ambil corak 2D pada permukaan 3D dari tiga arah, tanpa sambungan UV."""
    b = np.abs(N) ** 4
    b /= np.maximum(b.sum(-1, keepdims=True), 1e-6)
    hasil = 0
    for i, (u, v) in enumerate(((2, 1), (0, 2), (0, 1))):
        ambil = cv2.remap(gambar, (P[..., u] * skala).astype(np.float32), (P[..., v] * skala).astype(np.float32),
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        hasil = hasil + ambil * b[..., i]
    return hasil


def _petak_3d(b, w, h):
    """Posisi dan normal 3D tiap teksel sebuah petak."""
    def satu(G, hh, lingkar):
        G = np.concatenate([G, G[:, :1]], 1) if lingkar else G
        nv, nu = G.shape[:2]
        x = np.linspace(0, nu - 1, w, dtype=np.float32)
        y = np.linspace(0, nv - 1, hh, dtype=np.float32)
        mx, my = np.meshgrid(x, y)
        G32 = G.astype(np.float32)
        P = cv2.remap(G32, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        du = np.gradient(G, axis=1)
        dv = np.gradient(G, axis=0)
        N = np.cross(du, dv)
        N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-9)
        N = cv2.remap(N.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return P, N

    if b.dalam is None:
        P, N = satu(b.grid, h, True)
    else:
        P1, N1 = satu(b.grid, h // 2, b.lingkar)
        P2, N2 = satu(b.dalam, h - h // 2, b.lingkar)
        P, N = np.concatenate([P1, P2]), np.concatenate([N1, -N2])
    # normal harus mengarah keluar
    pusat = b.v.mean(0)
    cek = b.grid.reshape(-1, 3)
    n0 = np.cross(np.gradient(b.grid, axis=1), np.gradient(b.grid, axis=0)).reshape(-1, 3)
    tengah = np.repeat(b.grid.mean(1, keepdims=True), b.grid.shape[1], 1).reshape(-1, 3)
    arah = float(np.einsum("ij,ij->", n0, cek - (tengah if b.lingkar else pusat)))
    if arah < 0:
        N = -N
    return P, N


def _jahitan(b, k, w, h):
    """Garis konstruksi (jahitan, saku, lipatan) dalam koordinat petak. u=0 depan, 0.5 belakang."""
    alur = np.zeros((h, w), np.uint8)
    tusuk = np.zeros((h, w), np.uint8)
    lembar = b.dalam is not None
    tinggi = h // 2 if lembar else h

    def garis(titik, jahit=True, tebal=None):
        pts = np.array([[u * (w - 1), v * (tinggi - 1)] for u, v in titik], np.int32)
        tb = tebal or max(1, w // 300)
        cv2.polylines(alur, [pts], False, 255, tb, cv2.LINE_AA)
        if jahit:
            for geser in (-3 * tb, 3 * tb):
                p = pts + [geser if abs(pts[-1, 0] - pts[0, 0]) < abs(pts[-1, 1] - pts[0, 1]) else 0,
                           geser if abs(pts[-1, 0] - pts[0, 0]) >= abs(pts[-1, 1] - pts[0, 1]) else 0]
                for a, c in zip(p[:-1], p[1:]):
                    n = max(1, int(np.linalg.norm(c - a) // (7 * tb)))
                    for i in range(n):
                        cv2.line(tusuk, tuple(np.int32(a + (c - a) * i / n)), tuple(np.int32(a + (c - a) * (i + 0.55) / n)),
                                 255, tb)

    def pada_sudut(sudut):
        """u pada lembaran terbuka untuk sudut keliling tertentu."""
        return sudut / (2 * np.pi)

    if b.jenis == "baju":
        garis([(0.25, 0.0), (0.25, 0.68)])
        garis([(0.75, 0.0), (0.75, 0.68)])
        garis([(0.0, 0.035), (1.0, 0.035)])
        garis([(0.25, 0.9), (0.38, 0.84), (0.5, 0.83), (0.62, 0.84), (0.75, 0.9)])
        if k["luar"] == "mantel":
            garis([(0.5, 0.02), (0.5, 0.83)])
            garis([(0.36, 0.05), (0.33, 0.45), (0.37, 0.83)])
            garis([(0.64, 0.05), (0.67, 0.45), (0.63, 0.83)])
    elif b.jenis == "panggul":
        garis([(0.5, 0.0), (0.5, 0.82)])
        garis([(0.0, 0.84), (1.0, 0.84)])
        garis([(0.25, 0.0), (0.25, 0.84)])
        garis([(0.75, 0.0), (0.75, 0.84)])
        if k["bawah"] != "rok":
            for c in (0.405, 0.595):                      # saku belakang
                garis([(c - 0.06, 0.66), (c + 0.06, 0.66), (c + 0.058, 0.36), (c, 0.24), (c - 0.058, 0.36),
                       (c - 0.06, 0.66)])
    elif b.jenis == "celana":
        garis([(0.25, 0.0), (0.25, 1.0)])
        garis([(0.75, 0.0), (0.75, 1.0)])
        garis([(0.0, 0.965), (1.0, 0.965)])
    elif b.jenis == "lengan_baju":
        garis([(0.5, 0.0), (0.5, 0.95)])
        garis([(0.0, 0.93), (1.0, 0.93)])
        garis([(0.0, 0.1), (1.0, 0.1)], False)
    elif b.jenis == "juntai":
        garis([(0.0, 0.965), (1.0, 0.965)])
        garis([(0.5, 0.0), (0.5, 0.62)])
        garis([(0.5, 0.62), (0.515, 1.0)], False, max(3, w // 160))       # belahan belakang
        garis([(0.3, 0.02), (0.27, 0.95)])
        garis([(0.7, 0.02), (0.73, 0.95)])
    elif b.jenis == "tudung":
        garis([(0.5, 0.0), (0.5, 1.0)])
        garis([(0.04, 0.0), (0.04, 0.9)])
        garis([(0.96, 0.0), (0.96, 0.9)])
    elif b.jenis == "sepatu":
        garis([(0.5, 0.0), (0.5, 1.0)])
        garis([(0.0, 0.08), (1.0, 0.08)])
    elif b.jenis == "sabuk":
        garis([(0.0, 0.18), (1.0, 0.18)])
        garis([(0.0, 0.82), (1.0, 0.82)])
    return alur.astype(np.float32) / 255, tusuk.astype(np.float32) / 255


def _susun_atlas(ukuran, sisi):
    """Tata petak persegi panjang dalam atlas sisi x sisi (rak). Kembalikan kotak tiap petak."""
    skala = 1.0
    while True:
        kotak = [None] * len(ukuran)
        x = y = rak = 0
        for i in sorted(range(len(ukuran)), key=lambda i: -ukuran[i][1]):
            w, h = (max(16, int(a * skala * sisi / 2048)) for a in ukuran[i])
            if x + w > sisi:
                x, y, rak = 0, y + rak, 0
            if y + h > sisi:
                break
            kotak[i] = (x, y, w, h)
            x, rak = x + w, max(rak, h)
        else:
            return kotak
        skala *= 0.93


def _lukis(foto, t, k, bagian, sisi, belakang=None, lapor=lambda *a: None):
    atlas = np.zeros((sisi, sisi, 3), np.uint8)
    normal = np.zeros((sisi, sisi, 3), np.uint8)
    normal[:] = (128, 128, 255)
    kotak = _susun_atlas([b.petak for b in bagian], sisi)
    peta = _pemilik(foto, t, bagian)
    dalam_mask = cv2.erode(foto.mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    corak = {}
    sumber_rambut = warna_mantel = None
    warna_sepatu = {}
    terfoto = total = 0.0
    for n, b in enumerate(bagian):
        lapor(f"Melukis {b.nama.replace('_', ' ')} dari semua sisi...", 62 + 16 * n // len(bagian))
        x0, y0, w, h = kotak[n]
        P, N = _petak_3d(b, w, h)
        milik = peta == n
        if b.jenis == "panggul":
            kaki = np.isin(peta, [i for i, c in enumerate(bagian) if c.jenis == "celana"])
            tertutup = k["luar"] == "mantel" or k["bawah"] == "rok"
            milik = kaki if tertutup and kaki.sum() > 100 else milik | kaki
        src = _Sumber(foto, milik, b, k, dalam_mask)
        if b.jenis == "rambut" or (b.jenis == "topi"):
            if sumber_rambut is None and src.ada:
                sumber_rambut = src
            src = src if src.ada else (sumber_rambut or src)

        # ---- corak bahan dan serat foto, diambil dari tiga arah
        bh = b.bahan
        if bh["nama"] not in corak:
            corak[bh["nama"]] = perkiraan.corak(bh["pola"], 384, 384, max(4.0, bh["ukuran"] * 384 * 2.4)).astype(np.float32)
        pola = corak[bh["nama"]]
        skala = 1.7 if b.jenis not in ("jari", "tangan", "kepala", "mata", "telinga") else 3.4
        tinggi = _tiga_arah(pola, P, N, skala) * bh["kuat"]
        warna_belakang = np.zeros((h, w, 3), np.float32)
        warna_belakang[:] = src.rata
        if b.warna == "baris" and src.ada:
            baris = np.clip(t.H - P[..., 1], 0, foto.H - 1).astype(np.float32)
            warna_belakang = cv2.remap(src.baris[:, None, :], np.zeros_like(baris), baris, cv2.INTER_LINEAR)
        if b.jenis == "baju" and k["luar"] == "mantel" and src.ada:
            warna_mantel = src.rata
        kerah_sepatu = b.jenis == "sepatu" and b.nama.startswith("bot") and k["awal_sepatu"] >= 0.85
        if b.jenis == "sepatu" and b.nama.startswith("sepatu") and k["awal_sepatu"] >= 0.85 and src.ada:
            warna_belakang[:] = src.rata                           # tumit tidak mengambil warna kulit di atasnya
        if b.jenis == "sepatu" and b.nama.startswith("sepatu"):
            warna_sepatu[b.nama[-1]] = warna_belakang[h // 2:].reshape(-1, 3).mean(0)
        if kerah_sepatu and b.nama[-1] in warna_sepatu:        # kerah sepatu pendek sewarna sepatunya, bukan kulit
            warna_belakang[:] = warna_sepatu[b.nama[-1]]
        if b.jenis == "juntai" and k["luar"] == "mantel" and warna_mantel is not None:
            y01 = np.clip((t.y_sabuk - P[..., 1]) / max(t.y_sabuk, 1), 0, 1)
            warna_belakang = 0.75 * warna_mantel * (1 - 0.18 * y01)[..., None] + 0.25 * warna_belakang
        if b.jenis == "panggul" and k["bawah"] != "rok" and k.get("warna_celana") is not None \
                and (k["luar"] == "mantel"):
            kaki = np.isin(peta, [i for i, c in enumerate(bagian) if c.jenis == "celana"]) & dalam_mask
            if kaki.sum() > 200:
                d_ = foto.lab - k["warna_celana"]
                kaki &= np.hypot(d_[..., 1], d_[..., 2]) < 7
            if kaki.sum() > 200:
                warna_belakang[:] = np.percentile(foto.rgb[kaki].astype(np.float32), 65, axis=0)
        kuat_serat = bh.get("serat", 0.0)
        rinci = (tinggi - tinggi.mean()) * (4 + 14 * kuat_serat)
        if src.serat is not None and b.jenis not in ("kepala", "mata", "rambut", "jari", "tangan", "telinga", "leher"):
            rinci = rinci + 0.7 * _tiga_arah(src.serat, P, N, 1.0)
        warna_belakang = warna_belakang + rinci[..., None]
        if b.jenis == "rambut":
            # helai mengalir dari pusaran di ubun-ubun
            u = np.arctan2(P[..., 0] - t.hx, P[..., 2] - t.zk)
            helai = (np.sin(u * 61 + np.sin(P[..., 1] * 0.09 + u * 5) * 2.2) * 0.55
                     + np.sin(u * 137 + P[..., 1] * 0.05) * 0.45)
            warna_belakang = warna_belakang * (1 + 0.17 * helai)[..., None]
            tinggi = tinggi + 0.8 * helai

        # ---- proyeksi foto untuk permukaan yang menghadap depan
        mx = np.clip(P[..., 0] + t.cx, 0, foto.W - 1).astype(np.float32)
        my = np.clip(t.H - P[..., 1], 0, foto.H - 1).astype(np.float32)
        depan = cv2.remap(src.gambar, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        lo, hi = (0.02, 0.3) if b.jenis in ("kepala", "mata") else (0.08, 0.5)
        wd = _tangga(lo, hi, N[..., 2])
        if not src.ada:
            wd = wd * 0
        if b.jenis in ("sol", "telinga", "mata") or (b.jenis == "panggul" and k["bawah"] == "rok"):
            wd = wd * 0
        if b.jenis == "panggul" and k["luar"] == "mantel" and k["bawah"] != "rok":
            # di bukaan mantel, foto dipakai hanya pada piksel yang memang berwarna celana
            if k.get("warna_celana") is None:
                wd = wd * 0
            else:
                lab = cv2.remap(foto.lab.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                d_ = lab - np.float32(k["warna_celana"])
                cocok = _tangga(11.0, 6.0, np.hypot(d_[..., 1], d_[..., 2])) * (np.abs(d_[..., 0]) < 80)
                asli = cv2.remap(foto.rgb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                depan = asli.astype(np.float32)
                wd = wd * cv2.GaussianBlur(cocok.astype(np.float32), (0, 0), 1.5)
        if kerah_sepatu:
            wd = wd * 0
        if b.jenis in ("kepala",):
            # wajah hanya di depan; pelipis dan belakang kepala berwarna kulit
            wd = wd * _tangga(0.15, 0.6, (P[..., 2] - t.zk) / t.a)
        if b.jenis in ("rambut", "topi"):
            wd = wd * 0.75
            depan = depan * 0.7 + warna_belakang * 0.3
        if b.dalam is not None:
            wd[h // 2:] = 0
            warna_belakang[h // 2:] *= 0.55            # lapisan dalam lebih gelap
        if b.jenis in ("jari", "tangan"):
            wd = wd * 0.8
        warna = depan * wd[..., None] + warna_belakang * (1 - wd[..., None])

        # ---- foto belakang bila ada
        if belakang is not None:
            bx = np.clip(belakang["cx"] - P[..., 0], 0, belakang["rgb"].shape[1] - 1).astype(np.float32)
            gbr = cv2.remap(belakang["rgb"], bx, my, cv2.INTER_LINEAR).astype(np.float32)
            ada = cv2.remap(belakang["mask"], bx, my, cv2.INTER_LINEAR).astype(np.float32) / 255
            wb = _tangga(0.1, 0.5, -N[..., 2]) * (ada > 0.9)
            if b.dalam is not None:
                wb[h // 2:] = 0
            warna = gbr * wb[..., None] + warna * (1 - wb[..., None])
        else:
            wb = np.zeros((h, w), np.float32)

        # ---- jahitan, lipatan, dan bayangan kontak
        alur, tusuk = _jahitan(b, k, w, h)
        belakang_saja = 1 - wd
        if belakang is not None:
            belakang_saja = belakang_saja * (1 - wb)
        warna *= (1 - 0.32 * alur * belakang_saja)[..., None]
        warna += (34 * tusuk * belakang_saja)[..., None]
        tinggi = tinggi - 2.2 * alur * belakang_saja + 0.7 * tusuk * belakang_saja
        ke_tengah = -np.sign(P[..., 0] - P[..., 0].mean()) * N[..., 0]
        if b.jenis in ("lengan_baju", "kulit_lengan", "celana", "kulit_kaki", "jari"):
            warna *= (1 - 0.16 * _tangga(0.35, 1.0, ke_tengah) * (1 - wd * 0.6))[..., None]
        if b.jenis in ("panggul", "celana"):
            tepi = _g(P[..., 1], t.y_sabuk - 0.018 * t.H if b.jenis == "panggul" else t.y_selangkang, 0.012 * t.H)
            warna *= (1 - 0.2 * tepi)[..., None]
        if b.jenis == "leher":
            warna *= (1 - 0.3 * _tangga(t.y_dagu - 0.012 * t.H, t.y_dagu + 0.02 * t.H, P[..., 1]))[..., None]
        if b.jenis == "jari":
            v = np.linspace(0, 1, h)[:, None]
            lipatan = sum(_g(v, c, 0.012) for c in b.sambung)
            dorsal = N @ b.dorsal.astype(np.float32)
            warna *= (1 - 0.18 * lipatan * _tangga(-0.2, 0.5, np.abs(dorsal)))[..., None]
            tinggi = tinggi - 1.5 * lipatan
            kuku = (_tangga(0.74, 0.79, v) * (1 - _tangga(0.955, 0.985, v))) * _tangga(0.62, 0.8, dorsal)
            warna = warna * (1 - 0.75 * kuku[..., None]) + np.clip(src.rata * [1.12, 0.92, 0.95] + 28, 0, 255) * 0.75 * kuku[..., None]
            tinggi = tinggi + 1.2 * kuku
        if b.jenis == "sabuk":
            gesper = (np.abs(P[..., 0] - P[..., 0].mean()) < 0.016 * t.H) & (N[..., 2] > 0.6) & (wd < 0.3)
            warna[gesper] = (172, 164, 148)

        rambut = k["warna_rambut"] if k["warna_rambut"] is not None and k["rambut"] != "tudung" else None
        rambut = (np.array([48, 34, 26], np.float32) if rambut is None else
                  cv2.cvtColor(np.uint8(rambut)[None, None], cv2.COLOR_LAB2RGB)[0, 0].astype(np.float32) * 0.65)
        if b.jenis == "kepala":
            warna = _lukis_wajah(t, P, N, warna, wd, rambut)
        elif b.jenis == "mata":
            tanda = -1 if b.nama.endswith("A") else 1
            iris = foto.median(t.hx + t.cx + tanda * t.ex * t.a, t.H - t.y_mata, 2)
            iris = np.array([70, 45, 30], np.float32) if iris is None else cv2.cvtColor(
                np.uint8([[[np.clip(iris[0], 55, 110), iris[1], iris[2]]]]), cv2.COLOR_LAB2RGB)[0, 0].astype(np.float32)
            terang = _jepit(float(k["warna_wajah"][0]) / 150, 0.55, 1.05)           # ikut terang-gelap wajah
            warna = _lukis_mata(t, P, iris) * terang
        atlas[y0:y0 + h, x0:x0 + w] = np.clip(warna, 0, 255).astype(np.uint8)
        gx, gy = perkiraan.normal_bahan(tinggi.astype(np.float32), min(1.0, bh["kuat"] + 0.15))
        halus = 1 - 0.8 * wd * (1.0 if b.jenis in ("kepala", "mata") else 0.4)
        normal[y0:y0 + h, x0:x0 + w] = perkiraan.gabung_normal(normal[y0:y0 + h, x0:x0 + w], gx * halus, gy * halus)

        b.kotak = kotak[n]
        luas = float(len(b.q))
        terfoto += luas * float(wd.mean() + wb.mean())
        total += luas
    return atlas, normal, 100 * terfoto / max(total, 1)


# ---------------------------------------------------------------- unsur wajah
def _lukis_mata(t, P, iris):
    """Bola mata: putih, selaput pelangi, pupil, kilap, dan bayangan kelopak atas."""
    pusat_x = P[..., 0].mean()
    r = 0.165 * t.a
    dx, dy = (P[..., 0] - pusat_x) / r, (P[..., 1] - t.y_mata) / r
    d = np.hypot(dx, dy * 1.05)
    warna = np.empty((*d.shape, 3), np.float32)
    warna[:] = (214, 205, 198)
    warna *= (1 - 0.22 * _tangga(0.5, 1.0, np.abs(dx)))[..., None]            # sudut mata
    a = _tangga(0.53, 0.46, d)[..., None]
    pelangi = iris * (0.75 + 0.45 * _tangga(0.15, 0.5, d))[..., None]
    pelangi = pelangi * (1 - 0.45 * _g(d, 0.48, 0.05))[..., None]            # cincin tepi iris
    warna = warna * (1 - a) + pelangi * a
    a = _tangga(0.22, 0.17, d)[..., None]
    warna = warna * (1 - a) + np.array([18, 12, 10], np.float32) * a
    kilap = _g(np.hypot(dx + 0.17, dy - 0.17), 0, 0.09)[..., None]
    warna = warna * (1 - kilap) + 255 * kilap
    warna *= (1 - 0.45 * _tangga(0.12, 0.42, dy))[..., None]                  # bayangan kelopak
    return warna


def _lukis_wajah(t, P, N, warna, wd, rambut):
    """Menegaskan alis, garis kelopak, dan warna bibir di atas foto."""
    X, Y = (P[..., 0] - t.hx) / t.a, (P[..., 1] - t.y_dagu) / t.hh
    muka = (_tangga(0.2, 0.5, N[..., 2]) * (P[..., 2] > t.zk))
    ex, ey, my = t.ex, t.ey, t.my

    def cat(topeng, rgb, kuat):
        a = (np.clip(topeng, 0, 1) * muka * kuat)[..., None]
        return warna * (1 - a) + np.asarray(rgb, np.float32) * a

    for tanda in (-1, 1):
        u = (X - tanda * ex) * tanda
        lengkung = ey + 0.085 - 0.012 * (u / 0.2) ** 2
        alis = _g(Y, lengkung, 0.011 + 0.004 * _tangga(0.15, -0.2, u)) * _tangga(0.3, 0.2, np.abs(u - 0.02))
        warna = cat(alis, rambut, 0.7)
        kelopak = ey + 0.033 - 0.022 * (u / 0.19) ** 2
        warna = cat(_g(Y, kelopak, 0.0055) * _tangga(0.23, 0.18, np.abs(u)), rambut * 0.5, 0.75)
        warna = cat(_g(Y, ey - 0.033 + 0.016 * (u / 0.19) ** 2, 0.0045) * _tangga(0.2, 0.15, np.abs(u)), rambut, 0.35)
    kulit = warna[(muka > 0.9) & (np.abs(X) < 0.5) & (np.abs(Y - 0.33) < 0.05)]
    if len(kulit):
        bibir = np.median(kulit, 0) * [0.96, 0.72, 0.74]
        x = np.abs(X) / 0.3
        atas = _tangga(0.0, 0.006, Y - my + 0.002) * _tangga(0.0, 0.008, my + 0.032 - 0.014 * x ** 2 - Y)
        bawah = _tangga(0.0, 0.006, my - 0.004 - Y) * _tangga(0.0, 0.008, Y - (my - 0.047 + 0.022 * x ** 2))
        warna = cat((atas + bawah) * _tangga(1.0, 0.8, x), bibir, 0.5)
        warna = cat(_g(Y, my - 0.003, 0.004) * _tangga(1.05, 0.85, x), bibir * 0.45, 0.8)
        for tanda in (-1, 1):                                   # lubang hidung
            warna = cat(_g(X, tanda * 0.09, 0.028) * _g(Y, t.ny - 0.019, 0.006), bibir * 0.4, 0.5)
    return warna


# ================================================================ alur
def _bahan(p):
    """Bahan tiap lapisan: dari basis pengetahuan, bisa diganti pengguna."""
    daftar = p.get("daftar_bahan") or {}
    def b(kode, pola, kasar=0.8, ukuran=0.012, kuat=0.6, serat=0.3):
        return daftar.get(kode) or dict(nama=kode, pola=pola, kasar=kasar, ukuran=ukuran, kuat=kuat, serat=serat, logam=0)
    pakaian = p.get("bahan_pakaian")
    kain = b(pakaian or "kain", "anyaman")
    if not pakaian and p.get("mantel_kulit"):                     # mantel cokelat: diperkirakan kulit samak
        kain = b("kulit_samak", "pori", 0.55, 0.02, 0.6, 0.4)
    return dict(kulit=b("kulit_manusia", "pori", 0.6, 0.008, 0.45, 0.15), rambut=b("rambut", "rambut", 0.45, 0.01, 0.9, 0.4),
                mata=b("kaca", "halus", 0.15, 0.01, 0.0, 0.0), kain=kain, baju=kain, luar=kain,
                celana=b(pakaian or "denim", "anyaman", 0.85, 0.009, 0.7, 0.45),
                sabuk=b("kulit_samak", "pori", 0.5, 0.02, 0.7, 0.4), sepatu=b("kulit_samak", "pori", 0.5, 0.02, 0.7, 0.4),
                sol=b("karet", "butir", 0.9, 0.012, 0.7, 0.3))


def bangun(tampilan, p, lapor=lambda teks, persen: None):
    lapor("Membaca wajah, pakaian, dan rambut pada foto...", 8)
    foto = _Foto(tampilan["depan"])
    titik = dict(titik_editor(tampilan["depan"], p)["titik"])
    titik.update({k: v for k, v in (p.get("titik") or {}).items() if k in titik})
    s = {k: np.array([u * foto.W, w * foto.H]) for k, (u, w) in titik.items()}
    opsi = p.get("manusia") or {}
    k = _kenali(foto, s, opsi)
    t = _Tubuh(foto, s, k)
    mantel_kulit = False
    if k["luar"] == "mantel" and not p.get("bahan_pakaian"):
        dada = foto.median((s["bahuA"][0] + s["dada"][0]) / 2, s["dada"][1], 14)
        mantel_kulit = dada is not None and 133 <= dada[1] <= 165 and 133 <= dada[2] <= 178 and 35 <= dada[0] <= 165
    bahan = _bahan(dict(p, mantel_kulit=mantel_kulit))

    target = int(np.clip(p["poligon"], 2000, 50000))
    if p["topologi"] == "tri":
        target //= 2

    def rakit(f):
        bagian = _bagian_kepala(t, bahan, f)
        bagian += _bagian_rambut(t, k, bahan, f)
        bagian += _bagian_badan(t, k, bahan, f)
        bagian += _bagian_lengan(t, k, bahan, f)
        tangan, menghadap = _bagian_tangan(t, k, bahan, f)
        bagian += tangan
        bagian += _bagian_tungkai(t, k, bahan, f)
        bagian += _bagian_juntai(t, k, bahan, f)
        return bagian, menghadap

    lapor("Membentuk kepala, wajah, telinga, dan rambut...", 20)
    bagian, menghadap = rakit(1.0)
    jumlah = sum(len(b.q) for b in bagian)
    f = float(np.sqrt(target / jumlah))
    lapor("Membentuk badan, lima jari, dan lapisan pakaian...", 40)
    for _ in range(3):                                    # dekati jumlah polygon yang diminta
        bagian, menghadap = rakit(f)
        jumlah = sum(len(b.q) for b in bagian)
        if abs(jumlah - target) < 0.12 * target:
            break
        f *= float((target / jumlah) ** 0.6)

    # ---------------- rangka
    ujung_kain = any(b.jenis == "juntai" for b in bagian)
    nama = list(rangka.SENDI) + (UJUNG_KAIN if ujung_kain else [])
    nomor = {n: i for i, n in enumerate(nama)}

    lapor("Melukis tekstur dari semua sisi...", 62)
    belakang = None
    if "belakang" in tampilan:
        fb = _Foto(tampilan["belakang"])
        xs = np.nonzero(fb.mask[int(fb.H * 0.45):int(fb.H * 0.6)])[1]
        belakang = dict(rgb=mesher.rembes(np.dstack([fb.rgb, fb.mask.astype(np.uint8) * 255])),
                        mask=fb.mask.astype(np.uint8) * 255, cx=float(xs.mean()) if len(xs) else fb.W / 2)
    sisi = int(np.clip(2 * int(p.get("tekstur", 1024)), 1024, 2048))
    atlas, normal, terfoto = _lukis(foto, t, k, bagian, sisi, belakang, lapor)

    v = np.concatenate([b.v for b in bagian])
    q, uv, geser = [], [], 0
    for b in bagian:
        x0, y0, w, h = b.kotak
        q.append(b.q + geser)
        uv.append((np.array([x0 + 0.5, y0 + 0.5]) + b.uv * [w - 1, h - 1]) / sisi)
        geser += len(b.v)
    q, uv = np.concatenate(q), np.concatenate(uv)

    lapor("Memasang rangka dan bobot...", 79)
    W = _bobot(t, bagian, nomor, ujung_kain)
    idx, bobot = rangka.rapikan_bobot(W)

    # ---------------- satuan akhir: meter, alas di y = 0
    asal = np.array([(v[:, 0].max() + v[:, 0].min()) / 2, v[:, 1].min(), 0.0])
    ukur = float(p["tinggi_cm"]) / 100 / np.ptp(v[:, 1])
    v = (v - asal) * ukur
    t.ukur, t.geser = ukur, asal

    tri = mesher.segitigakan(v, q)
    if p["topologi"] == "tri":
        induk = np.repeat(np.arange(len(q)), 2)
        muka = tri
        cocok = q[induk][:, None, :] == tri[:, :, None]
        uv_muka = uv[induk[:, None], cocok.argmax(axis=2)]
    else:
        muka, uv_muka = q, uv
    nv = mesher.normal_verteks(v, tri)

    rig = None
    if p.get("gerak", True):
        lapor("Membuat gerakan, kain mengikuti sendi dan gravitasi...", 82)
        P = {j: (t.P[j] - asal) * ukur for j in rangka.TITIK}
        untuk_pose = np.where(idx >= len(rangka.SENDI), 0, idx).astype(np.uint8)
        r = pose.Rangka(P, v, untuk_pose, bobot)
        klip, benda = pose.buat_klip(r, p.get("gerakan"))
        pos = np.array([P[j] for j in rangka.SENDI])
        induk = [rangka.SENDI.index(rangka.INDUK[j]) if j in rangka.INDUK else -1 for j in rangka.SENDI]
        if ujung_kain:
            y = (t.y_sabuk - asal[1]) * ukur
            r_ = t.pinggul * ukur
            px = P["pinggul"][0]
            for n in UJUNG_KAIN:
                pos = np.vstack([pos, [px + (-0.6 if n[6] == "A" else 0.6) * r_, y, (0.6 if n[5] == "D" else -0.6) * r_]])
                induk.append(0)
            _juntai_bergerak(t, klip, UJUNG_KAIN, pos)
        lokal = pos - np.array([pos[i] if i >= 0 else 0 * pos[0] for i in induk])
        for c in klip:
            g = np.tile(lokal, (len(c["waktu"]), 1, 1))
            g[:, 0] = c.pop("akar")
            c.update(geser=g, skala=None)
        rig = dict(nama=nama, induk=induk, pos=pos, idx=idx, bobot=bobot, klip=klip, properti=benda)

    sisi_tepi = np.sort(np.stack([muka, np.roll(muka, -1, axis=1)], -1).reshape(-1, 2), axis=1)
    tepi, pakai = np.unique(sisi_tepi, axis=0, return_counts=True)
    lapisan = [b.nama for b in bagian]
    kenali = {n: k[n] for n in PILIHAN}
    return dict(
        v=v, muka=muka, uv=uv_muka, sisi=np.zeros(len(muka), int), normal=nv, atlas=atlas, peta_normal=normal,
        tepi=tepi, param=dict(p, kasar=p.get("kasar", 0.7)), rig=rig,
        statistik=dict(
            polygon=len(muka), jenis="triangle" if p["topologi"] == "tri" else "quad",
            verteks=len(v), segitiga_glb=len(muka) if p["topologi"] == "tri" else 2 * len(muka),
            tertutup_rapat=bool((pakai == 2).all()),
            ukuran_cm=[round(float(a) * 100, 1) for a in np.ptp(v, axis=0)],
            tampilan=[n for n in ("depan", "belakang") if n in tampilan], bagian=len(bagian),
            tulang=0 if rig is None else len(rig["nama"]),
            gerakan=0 if rig is None else len(rig["klip"]) - 1, siluet=None, miring=[],
            cetakan=dict(jenis="manusia", terfoto=round(terfoto), kenali=kenali, lapisan=lapisan,
                         telapak_depan=bool(all(menghadap)))))
