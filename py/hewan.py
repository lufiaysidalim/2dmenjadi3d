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


def titik_editor(rgba, p):
    mask = rgba[..., 3] > 127
    H, W = mask.shape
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


class _Tubuh:
    def __init__(self, ruas, lunak):
        self.ruas, self.lunak = ruas, lunak         # ruas: (a, b, ra, rb, pipih)

    def medan(self, res):
        ujung = [(q - max(ra, rb), q + max(ra, rb)) for a, b, ra, rb, _ in self.ruas for q in (a, b)]
        lo, hi = np.min([u[0] for u in ujung], 0), np.max([u[1] for u in ujung], 0)

        def F(x, y, z, s):
            hasil = np.full(x.shape, -1e4, np.float32)
            for a, b, ra, rb, pipih in self.ruas:
                r = max(ra, rb) / min(pipih, 1.0) + self.lunak + 2 * s
                kotak = tuple(
                    slice(*np.searchsorted(sumbu, [min(a[i], b[i]) - r, max(a[i], b[i]) + r]))
                    for i, sumbu in enumerate((x[:, 0, 0], y[0, :, 0], z[0, 0, :])))
                d = _kapsul(x[kotak], y[kotak], z[kotak], a, b, ra, rb, pipih)
                hasil[kotak] = _gabung(hasil[kotak], d, self.lunak)
            return hasil

        return _volume(lo, hi, res, F)


class _Kepala:
    """Kepala dari siluet foto yang dipompa. x ke kanan gambar, y ke atas, z ke wajah."""

    def __init__(self, mask, cx, y_leher, y0, z0):
        self.cx, self.yl, self.y0, self.z0 = cx, y_leher, y0, z0
        H, W = mask.shape
        m = np.pad(mask, 4)
        tebal = pindai.pompa(m, None, 0.0) * 0.95
        # kepala hewan hampir sedalam lebarnya; kubah dibuat lebih penuh agar tidak seperti cakram
        puncak = max(float(tebal.max()), 1e-6)
        tebal = 0.45 * W * (np.clip(tebal / puncak, 0, 1) ** 0.75)
        self.tebal = cv2.GaussianBlur(tebal.astype(np.float32), (0, 0), 1.5)
        self.sdf = mesher.jarak_bertanda(m).astype(np.float32)
        ys, xs = np.nonzero(mask)
        self.kotak = (xs.min(), ys.min(), xs.max(), ys.max())

    def medan(self, res):
        x0, y0, x1, y1 = self.kotak
        T = float(self.tebal.max()) + 2
        lo = np.array([x0 - self.cx, self.y0 + self.yl - y1, self.z0 - T])
        hi = np.array([x1 - self.cx, self.y0 + self.yl - y0, self.z0 + T])

        def F(x, y, z, s):
            kol = (x[:, :, 0] + self.cx + 4).astype(np.float32)
            bar = (self.yl - (y[:, :, 0] - self.y0) + 4).astype(np.float32)
            ambil = lambda peta: cv2.remap(peta, kol, bar, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                           borderValue=0.0 if peta is self.tebal else -10.0)
            t, sdf = ambil(self.tebal), ambil(self.sdf)
            t = np.maximum(t, 0.8 * s)
            return np.minimum(t[:, :, None] - np.abs(z - self.z0), sdf[:, :, None])

        return _volume(lo, hi, res, F)


def _rangka(d, U, tinggi_kepala, z_kepala):
    """Posisi sendi (meter belum diskalakan) dan ruas-ruas badan."""
    L, rx, ry, kaki = (d[k] * U for k in ("panjang", "lebar", "tinggi", "kaki"))
    r0, r1, rt, re = (d[k] * U for k in ("r0", "r1", "telapak", "ekor"))
    yt = kaki + 0.65 * ry
    V = lambda x, y, z: np.array([x, y, z], float)
    dagu = yt + 0.25 * ry
    kepala = V(0, dagu + 0.45 * tinggi_kepala, z_kepala)

    sendi, ujung, ruas, tulang = {}, {}, [], []

    def bentuk(a, b, ra, rb, pipih=1.0, milik=None):
        ruas.append((a, b, ra, rb, pipih))
        if milik:
            tulang.append((milik, a, b, ra, rb))

    def rantai(nama, titik, jari):
        for i in range(len(titik) - 1):
            sendi[f"{nama}{i}"], ujung[f"{nama}{i}"] = titik[i], titik[i + 1]
            bentuk(titik[i], titik[i + 1], jari[i], jari[i + 1], 1.0, f"{nama}{i}")

    # badan: penampang lonjong (sedikit lebih lebar daripada tinggi)
    pipih = ry / rx
    z = lambda f: f * L
    for milik, za, zb, ra, rb in (("akar", -0.5 + ry / L, -0.1, ry * 1.02, ry * 0.93),
                                  ("punggung0", -0.1, 0.12, ry * 0.93, ry * 0.95),
                                  ("punggung1", 0.12, 0.5 - ry / L, ry * 0.95, ry * 1.03)):
        bentuk(V(0, yt, z(za)), V(0, yt, z(zb)), ra, rb, pipih, milik)
    sendi["akar"], ujung["akar"] = V(0, yt, z(-0.2)), V(0, yt, z(-0.1))
    sendi["punggung0"], ujung["punggung0"] = V(0, yt, z(-0.1)), V(0, yt, z(0.15))
    sendi["punggung1"], ujung["punggung1"] = V(0, yt, z(0.15)), V(0, yt, z(0.34))

    leher = [V(0, yt + 0.15 * ry, z(0.5) - 0.9 * ry), V(0, dagu + 0.06 * U, (z(0.5) - 0.5 * ry + z_kepala) / 2),
             kepala]
    rantai("leher", leher, [0.85 * ry, 0.7 * ry, 0.55 * ry])

    for nama, zk, geser in (("depan", z(0.5) - 0.8 * ry, (0.0, 0.0)), ("blk", z(-0.5) + 0.8 * ry, (0.11 * U, -0.07 * U))):
        for ak, sisi in (("A", 1), ("B", -1)):
            x = sisi * rx * 0.64
            titik = [V(x * 0.9, yt - 0.15 * ry, zk), V(x, kaki * 0.62, zk + geser[0]),
                     V(x, kaki * 0.24, zk + geser[1]), V(x, rt * 0.8, zk + 0.35 * rt)]
            rantai(f"kaki_{nama}{ak}", titik, [r0 if nama == "depan" else r0 * 1.35, (r0 + r1) / 2, r1, r1])
            bentuk(V(x, rt * 0.82, zk + 0.2 * rt), V(x, rt * 0.82, zk + 1.0 * rt), rt * 0.82, rt * 0.82, 0.85,
                   f"kaki_{nama}{ak}2")

    zb = z(-0.5)
    jalur = {"naik": [(0.1, 0.22), (0.2, -0.28), (0.52, -0.46), (0.9, -0.34)],
             "turun": [(0.1, 0.2), (-0.12, -0.18), (-0.42, -0.28), (-0.68, -0.34)],
             "tegak": [(0.05, 0.22), (0.35, -0.3), (0.8, -0.3), (1.15, -0.02)]}[d["bentuk_ekor"]]
    titik = [V(0, max(yt + h * U, 1.3 * re), zb + w * U) for h, w in jalur]
    rantai("ekor", titik, [re, re * 1.05, re, re * 0.75])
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
    serat = cv2.GaussianBlur(rng.standard_normal((T, T)).astype(np.float32), (0, 0), 0.7, sigmaY=2.6)
    lembar += (serat / max(float(serat.std()), 1e-6) * 2.5)[..., None]
    return np.clip(lembar, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- alur
def bangun(tampilan, p, lapor=lambda teks, persen: None):
    import alur                                        # penyusun rantai sendi yang sama

    rgba = mesher.rapatkan(tampilan["depan"])[0]
    mask = rgba[..., 3] > 127
    H, W = mask.shape
    titik = p.get("titik") or titik_editor(rgba, p)["titik"]
    leher = int(np.clip(np.mean([titik["leher_kiri"][1], titik["leher_kanan"][1]]) * H, 0.2 * H, 0.85 * H))
    lapor("Mengenali kepala...", 10)
    kepala, (kx0, ky0, kx1, ky1) = _potong_kepala(rgba, leher)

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
    warna_badan = 0.6 * _warna(rgb, inti if inti.sum() > 50 else mask) + 0.4 * warna_kepala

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

    # ---------------- satuan akhir: meter, alas di y = 0
    skala = float(p["tinggi_cm"]) / 100 / np.ptp(v[:, 1])
    geser = (v.max(0) + v.min(0)) / 2
    geser[1] = v[:, 1].min()
    v, pos, ujung3 = ((x - geser) * skala for x in (v, pos, ujung3))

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
    bahan = (p.get("kira") or {}).get("bahan") or dict(pola="bulu", ukuran=0.012, kuat=0.8)
    normal_datar = np.zeros((T, 2 * T, 3), np.uint8)
    normal_datar[:] = (128, 128, 255)
    dx, dy = perkiraan.normal_bahan(perkiraan.corak(bahan["pola"], T, T, bahan["ukuran"] * T), bahan["kuat"])
    normal_datar[:, T:] = perkiraan.gabung_normal(normal_datar[:, T:], dx, dy)
    return dict(
        v=v, muka=muka, uv=uv_muka, sisi=sisi_muka, normal=mesher.normal_verteks(v, tri), atlas=atlas,
        peta_normal=normal_datar, tepi=tepi, param=p, rig=rig,
        statistik=dict(
            polygon=len(muka), jenis="triangle" if p["topologi"] == "tri" else "quad",
            verteks=len(v), segitiga_glb=len(muka) if p["topologi"] == "tri" else 2 * len(muka),
            tertutup_rapat=bool((pakai == 2).all()),
            ukuran_cm=[round(float(a) * 100, 1) for a in np.ptp(v, axis=0)],
            tampilan=["depan"], bagian=2, tulang=0 if rig is None else len(rig["nama"]),
            gerakan=0 if rig is None else len(rig["klip"]) - 1, siluet=None, miring=[],
            cetakan=dict(jenis="hewan", terfoto=round(100 * float(wajah.mean())))))
