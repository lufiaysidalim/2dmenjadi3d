"""Astra Minimalist untuk hewan: bentuk dasar bersendi, susunannya berbeda per kelompok.

Satuan bentuk: tinggi foto samping = 1. x = kiri-kanan, y = ke atas, z = ke arah kepala.
Ukuran dibaca dari foto samping (tinggi, panjang), depan (lebar, telinga), dan atas (lebar badan,
denah sayap dan kaki). Tiap bagian hanya ikut satu tulang; rangka dan gerakannya sama dengan mesin hewan."""
import cv2
import numpy as np

import astra
import satwa

S = 300                                  # piksel per satuan tinggi untuk pengukuran
PUTIH, HITAM = (232, 228, 222), (34, 28, 28)
RANGKA = {"kaki4": "kaki4", "burung": "burung", "burung_darat": "burung_darat", "ikan": "ikan", "paus": "paus",
          "pari": "pari", "belut": "belut", "kadal": "kadal", "kura": "kura", "katak": "katak", "laba": "laba"}


# ---------------------------------------------------------------- bentuk dasar
def _hadapkan(v, q):
    """Pastikan muka menghadap keluar (volume bertanda positif)."""
    p = v[q] - v.mean(0)
    isi = (np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2]))
           + np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 2], p[:, 3]))).sum()
    return q[:, ::-1] if isi < 0 else q


def batang(pusat, rx, ry=None, n=12):
    """Batang lonjong melalui titik-titik pusat, arah bebas. rx: jari-jari menyamping."""
    pusat = np.asarray(pusat, float)
    m = len(pusat)
    rx = np.broadcast_to(np.asarray(rx, float), (m,))
    ry = rx if ry is None else np.broadcast_to(np.asarray(ry, float), (m,))
    a = 2 * np.pi * (np.arange(n) + 0.5) / n
    total = pusat[-1] - pusat[0]
    acuan = np.array([0, 1.0, 0]) if abs(total[1]) < 0.75 * np.linalg.norm(total) else np.array([0, 0, 1.0])
    v = []
    for i in range(m):
        d = pusat[min(i + 1, m - 1)] - pusat[max(i - 1, 0)]
        d = d / max(np.linalg.norm(d), 1e-9)
        u = np.cross(acuan, d)
        u /= max(np.linalg.norm(u), 1e-9)
        w = np.cross(d, u)
        v.append(pusat[i] + np.outer(np.cos(a) * rx[i], u) + np.outer(np.sin(a) * ry[i], w))
    v = np.vstack(v)
    q = [[i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k]
         for i in range(m - 1) for k in range(n)]
    q += astra._tutup(0, n, True) + astra._tutup((m - 1) * n, n, False)
    q = np.array(q)
    return v, _hadapkan(v, q)


def ruas(a, b, ra, rb, gembung=1.0, n=10):
    """Satu ruas anggota dari a ke b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.array([0.0, 0.1, 0.4, 0.75, 0.93, 1.0])
    r = np.array([0.72 * ra, ra, gembung * (ra + rb) / 2, (ra + 3 * rb) / 4, rb, 0.72 * rb])
    return batang(a + np.outer(t, b - a), r, n=n)


def bola(c, rx, ry=None, rz=None, n=12, lapis=7):
    ry, rz = rx if ry is None else ry, rx if rz is None else rz
    t = np.linspace(-1.35, 1.35, lapis)
    pusat = np.c_[np.full(lapis, c[0]), c[1] + ry * np.sin(t), np.full(lapis, c[2])]
    return batang(pusat, rx * np.cos(t), rz * np.cos(t), n=n)


class _Kisi:
    """Wadah ukuran untuk astra.lempeng."""

    def __init__(self, cx, y1, tinggi):
        self.cx, self.y1, self.H = cx, y1, tinggi


def lempeng(mask, bidang, asal, tebal):
    """Lempeng tipis dari mask.

    bidang "xy": mask[baris = y, kolom = x], baris 0 = bawah, tebal sepanjang z = asal
    bidang "xz": mask[baris = z, kolom = x], tebal sepanjang y = asal
    bidang "zy": mask[baris = y, kolom = z], tebal sepanjang x = asal"""
    if mask.sum() < 30:
        return None
    hasil = astra.lempeng(mask, _Kisi(0, 0, S), 0.0, tebal * S / 2)
    if hasil is None:
        return None
    v, q = hasil
    kolom, baris, t = v[:, 0] / S, -v[:, 1] / S, v[:, 2] / S
    if bidang == "xy":
        v = np.c_[kolom, baris, t + asal]
    elif bidang == "xz":
        v = np.c_[kolom, t + asal, baris]
    else:
        v = np.c_[t + asal, baris, kolom]
    return v, _hadapkan(v, q)


# ---------------------------------------------------------------- rangka
class Model:
    def __init__(self, nama_rangka):
        self.nama, self.induk, self.rantai = satwa._susun(nama_rangka)
        self.J = len(self.nama)
        self.pos, self.ujung = np.zeros((self.J, 3)), np.zeros((self.J, 3))
        self.v, self.q, self.kunci, self.w, self.n = [], [], [], [], 0

    def r(self, nama):
        return next(x for x in self.rantai if x["nama"] == nama)

    def jalur(self, nama, titik):
        sendi = self.r(nama)["sendi"]
        t = satwa._jalur(titik, len(sendi))
        for i, j in enumerate(sendi):
            self.pos[j], self.ujung[j] = t[i], t[i + 1]

    def sendi(self, nama, i=0):
        s = self.r(nama)["sendi"]
        return s[min(i, len(s) - 1)]

    def tambah(self, vq, kunci, tulang):
        """tulang: nomor sendi, atau bobot (n_verteks, J)."""
        if vq is None:
            return
        v, q = vq
        if np.isscalar(tulang):
            w = np.zeros((len(v), self.J))
            w[:, int(tulang)] = 1
        else:
            w = tulang
        self.v.append(v)
        self.w.append(w)
        self.q.append(q + self.n)
        self.kunci += [kunci] * len(q)
        self.n += len(v)

    def bobot_sepanjang(self, koordinat, simpul):
        """Bobot halus menurut satu koordinat: simpul = [(nilai, nomor sendi), ...] urut naik."""
        nilai = np.array([s[0] for s in simpul], float)
        w = np.zeros((len(koordinat), self.J))
        for k, (_, j) in enumerate(simpul):
            satu = np.zeros(len(simpul))
            satu[k] = 1
            w[:, j] += np.interp(koordinat, nilai, satu)
        return w

    def hasil(self):
        v, q, w = np.vstack(self.v), np.vstack(self.q), np.vstack(self.w)
        urut = np.argsort(-w, axis=1)[:, :4]
        nilai = np.take_along_axis(w, urut, 1)
        nilai /= nilai.sum(1, keepdims=True)
        return v, q, self.kunci, urut, nilai


# ---------------------------------------------------------------- pengukuran
class Ukur:
    def __init__(self, tampilan, D):
        foto, samping, lebar, panjang = satwa._siapkan(tampilan, D)
        self.foto, self.foto_samping = foto, samping
        self.lebar, self.panjang = float(lebar), float(panjang)
        self.W, self.L = max(20, int(round(S * lebar))), max(20, int(round(S * panjang)))
        ubah = lambda a, w, h: cv2.resize((a[..., 3] > 127).astype(np.uint8) * 255, (w, h),
                                          interpolation=cv2.INTER_AREA) > 110
        self.sisi = ubah(samping, self.L, S)[::-1]                      # [y, z]
        self.sisi = satwa._tanpa_lantai(self.sisi[::-1])[::-1]
        self.muka = ubah(foto["depan"], self.W, S)[::-1]                # [y, x]
        self.atas = None if foto.get("atas") is None else ubah(foto["atas"], self.W, self.L)   # [z, x]

    # piksel -> satuan
    def z(self, kolom):
        return (np.asarray(kolom, float) + 0.5) / S - self.panjang / 2

    def y(self, baris):
        return (np.asarray(baris, float) + 0.5) / S

    def x(self, kolom):
        return (np.asarray(kolom, float) + 0.5) / S - self.lebar / 2

    def iz(self, z):
        return int(np.clip((z + self.panjang / 2) * S, 0, self.L - 1))

    def iy(self, y):
        return int(np.clip(y * S, 0, S - 1))


def _bulat_terbesar(mask):
    """Pusat (kolom, baris) dan jari-jari lingkaran terbesar di dalam mask."""
    if not mask.any():
        return None
    d = cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(d)), d.shape)
    return float(x), float(y), float(d[y, x])


def _buang_tipis(mask, r):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(r) | 1, int(r) | 1))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k) > 0


def _lebar_atas(u, z, cadangan):
    """Setengah lebar badan pada posisi z menurut foto atas (potongan yang memuat sumbu)."""
    if u.atas is None:
        return cadangan
    baris = u.atas[u.iz(z)]
    for a, b in astra._rentang(baris):
        if a - 2 <= u.W / 2 < b + 2:
            return (b - a) / 2 / S
    return cadangan


def _setengah_badan(u, y, tinggi):
    """Setengah lebar badan: dari foto atas bila masuk akal, kalau tidak dari foto depan."""
    nilai = []
    baris = u.muka[u.iy(y)]
    for a, b in astra._rentang(baris):
        if a - 2 <= u.W / 2 < b + 2:
            nilai.append((b - a) / 2 / S)
    w = nilai[0] if nilai else 0.6 * tinggi
    return float(np.clip(w, 0.45 * tinggi, 1.1 * tinggi))


def _mata(m, c, rx, ry, rz, ukuran, j, naik=0.2):
    """Sepasang mata manik gelap berkilau di depan kepala (gaya acuan Astra: tanpa putih mata)."""
    for t in (-1, 1):
        arah = np.array([t * 0.56, naik, 0.8])
        arah /= np.linalg.norm(arah)
        p = c + arah * [rx, ry, rz]
        m.tambah(bola(p, 0.68 * ukuran, 0.74 * ukuran, 0.6 * ukuran, n=10, lapis=5), "mata", j)
        kilau = p + arah * 0.6 * ukuran + [-t * 0.14 * ukuran, 0.2 * ukuran, 0]
        m.tambah(bola(kilau, 0.13 * ukuran, 0.15 * ukuran, 0.08 * ukuran, n=6, lapis=4), "putih", j)


def _telinga(m, c, rx, ry, panjang, j, lebar):
    for t in (-1, 1):
        dasar = c + [t * 0.55 * rx, 0.7 * ry, -0.1 * ry]
        ujung = dasar + np.array([t * 0.35, 0.93, -0.1]) * panjang
        pusat = np.array([dasar, dasar * 0.6 + ujung * 0.4, dasar * 0.25 + ujung * 0.75, ujung])
        m.tambah(batang(pusat, np.array([0.8, 1.0, 0.65, 0.12]) * lebar, np.array([0.45, 0.4, 0.3, 0.1]) * lebar,
                        n=8), "telinga", j)


def _kaki(m, nama, titik, jari, bagian="kaki", telapak=True):
    """Rantai kaki: titik = pangkal, lutut(, pergelangan), ujung. Sendi berupa bola."""
    m.jalur(nama, titik)
    titik = [np.asarray(t, float) for t in titik]
    for i in range(len(titik) - 1):
        j = m.sendi(nama, i)
        ra, rb = jari[i], jari[i + 1]
        m.tambah(ruas(titik[i], titik[i + 1], ra * 0.95, rb * 0.82, 1.06), bagian, j)
        if i:
            m.tambah(bola(titik[i], ra * 1.12, n=10, lapis=6), "sendi_" + bagian, j)
    if telapak:
        t = titik[-1]
        r = jari[-1]
        tinggi = max(t[1], 0.55 * r)
        m.tambah(batang([t + [0, -t[1] + 0.55 * r, -0.7 * r], t + [0, -t[1] + tinggi * 0.7, 0.2 * r],
                         t + [0, -t[1] + 0.5 * r, 1.7 * r]], np.array([0.9, 1.25, 0.75]) * r,
                        np.array([0.55, 0.7, 0.42]) * r, n=10), "telapak", m.sendi(nama, len(titik) - 2))


# ---------------------------------------------------------------- kaki empat
def susun_kaki4(u, m, kera=False):
    sm = u.sisi
    Ht, L = sm.shape
    # kaki: potongan di bagian bawah foto samping, dikelompokkan depan dan belakang
    letak, tebal = {0: [], 1: []}, []
    isi_z = np.flatnonzero(sm[: int(0.35 * Ht)].any(0))
    tengah = np.median(np.flatnonzero(sm.any(0)))
    for f in (0.06, 0.1, 0.15, 0.2):
        ada = len(letak[1])
        for a, b in astra._rentang(sm[int(f * Ht)]):
            c = (a + b) // 2
            if 0.02 * Ht < b - a < 0.3 * Ht and sm[int(f * Ht): int(0.34 * Ht), c].all():
                letak[0 if (a + b) / 2 > tengah else 1].append((a + b) / 2)
                tebal.append(b - a)
        if len(letak[1]) > ada:             # kaki belakang = potongan belakang yang paling depan (bukan ekor)
            letak[1][ada:] = [max(letak[1][ada:])]
    cadangan = np.percentile(isi_z, [85, 20]) if len(isi_z) else (0.7 * L, 0.3 * L)
    zf = u.z(np.median(letak[0]) if letak[0] else cadangan[0])
    zb = u.z(np.median(letak[1]) if letak[1] else cadangan[1])
    if zf - zb < 0.3:
        zf, zb = u.z(tengah) + 0.3, u.z(tengah) - 0.3
    r_kaki = float(np.clip(np.median(tebal) / 2 / S if tebal else 0.045, 0.028, 0.085))
    # perut dan punggung: kolom-kolom di antara kedua pasang kaki
    bawah, atas = [], []
    for c in range(u.iz(zb + 0.25 * (zf - zb)), u.iz(zf - 0.25 * (zf - zb)) + 1):
        potong = astra._rentang(sm[:, c])
        if potong:                          # potongan terpanjang = badan (bukan bayangan lantai)
            a_, b_ = max(potong, key=lambda t: t[1] - t[0])
            bawah.append(a_)
            atas.append(b_ - 1)
    perut = float(np.clip(u.y(np.median(bawah)) if bawah else 0.3, 0.1, 0.6))
    punggung = float(np.clip(u.y(np.median(atas)) if atas else 0.7, perut + 0.2, 0.95))
    ry = (punggung - perut) / 2
    yc = perut + ry
    rx = _setengah_badan(u, yc, ry)
    # hewan kaki empat lebih tinggi daripada lebarnya; lebar foto sering memuat kaki atau bulu
    rx = float(np.clip(_lebar_atas(u, (zf + zb) / 2, rx), 0.55 * ry, 0.8 * ry))
    pantat, dada = zb - 0.45 * ry, zf + 0.45 * ry
    for c in range(u.iz(zb + 0.35 * (zf - zb)), -1, -1):            # ekor besar (trenggiling) bukan badan
        b = np.flatnonzero(sm[:, c])
        if not len(b) or u.y(b[-1]) < yc + 0.35 * ry:
            pantat = float(max(pantat, u.z(c) - 0.1 * ry))
            break
    pantat = float(min(pantat, zb - 0.3 * ry))                      # badan harus menutupi pangkal kaki belakang
    r_kaki = float(np.clip(max(r_kaki, 0.17 * ry), 0.028, 0.09))
    lebar_depan = lambda f: max([0] + [b - a for a, b in astra._rentang(u.muka[u.iy(f)])]) / S
    gajah = lebar_depan(0.8) > 1.6 * lebar_depan(0.45) > 0          # daun telinga jauh lebih lebar dari badan

    # kepala: lingkaran terbesar di depan kaki depan, di atas perut
    daerah = sm.copy()
    daerah[:, : u.iz(zf + 0.3 * ry)] = False
    daerah[: u.iy(perut + 0.25 * ry)] = False
    utuh = _buang_tipis(daerah, 0.07 * S)
    jenjang = False
    if utuh.any():
        puncak_kepala = float(u.y(np.flatnonzero(utuh.any(1))[-1]))
        if puncak_kepala > punggung + 0.16 and puncak_kepala - yc > 2.0 * ry:    # leher panjang (kuda, rusa)
            jenjang = True
            daerah = utuh.copy()
            daerah[: u.iy(puncak_kepala - 0.22)] = False
    bulat = _bulat_terbesar(daerah)
    if bulat is None:
        kz, ky, rk = dada + 0.6 * ry, punggung, 0.6 * ry
    else:
        kz, ky, rk = u.z(bulat[0]), u.y(bulat[1]), bulat[2] / S
    rk = float(np.clip(rk, (0.45 if jenjang else 0.68) * ry, (0.7 if jenjang else 1.1) * ry))
    if kera:                                                        # kepala di atas bahu, muka datar
        rk = float(np.clip(rk, 0.6 * ry, 0.85 * ry))
        ky = float(max(ky, yc + 0.7 * ry + 0.5 * rk))
    kz = float(max(kz, zf + 0.5 * ry))
    ky = float(np.clip(ky, yc, 1.0 - 0.6 * rk))
    kepala = np.array([0.0, ky, kz])
    moncong = 0.0
    baris = slice(u.iy(ky - 0.7 * rk), u.iy(ky + 0.2 * rk) + 1)
    depan = np.flatnonzero(sm[baris].any(0))
    if len(depan) and not kera:
        moncong = float(np.clip(u.z(depan[-1]) - (kz + 0.7 * rk), 0.0, 1.3 * rk))

    pangkal_leher = np.array([0.0, yc + 0.35 * ry, zf + 0.15 * ry])
    ujung_hidung = kepala + [0, -0.25 * rk, rk + moncong]
    if jenjang:
        daerah_k = utuh.copy()
        daerah_k[: u.iy(ky - 2.6 * rk)] = False
        bb, kk = np.nonzero(daerah_k)
        nilai = u.z(kk) - 0.45 * u.y(bb)
        pilih = nilai >= np.percentile(nilai, 97)
        ujung_hidung = np.array([0.0, float(u.y(bb[pilih]).mean()), float(u.z(kk[pilih]).mean()) - 0.12 * rk])
        ujung_hidung = kepala + (ujung_hidung - kepala) * min(1.0, 2.6 * rk / max(np.linalg.norm(ujung_hidung - kepala), 1e-6))
    # rangka
    m.pos[0], m.ujung[0] = (0, yc, (zf + zb) / 2), (0, yc + 0.02, (zf + zb) / 2)
    pj = dada - pantat
    m.jalur("punggung", [(0, yc, pantat + 0.45 * pj), (0, yc, pantat + 0.68 * pj), (0, yc + 0.1 * ry, pantat + 0.9 * pj)])
    m.jalur("leher", [pangkal_leher, kepala + [0, -0.3 * rk, -0.5 * rk], ujung_hidung])

    # badan: dada dalam, pinggang ramping dengan perut terangkat, pinggul membulat
    t = np.array([0.0, 0.08, 0.24, 0.46, 0.68, 0.85, 0.95, 1.0])
    zs = pantat + t * pj
    sx = np.array([0.42, 0.78, 0.96, 0.8, 0.96, 1.0, 0.78, 0.46])
    sy = np.array([0.42, 0.78, 0.94, 0.8, 0.98, 1.04, 0.86, 0.52])
    garis = []                                      # tinggi punggung tiap potongan menurut foto samping
    for z in zs:
        kolom = np.flatnonzero(sm[:, u.iz(np.clip(z, zb, zf))])
        garis.append(u.y(kolom[-1]) if len(kolom) else punggung)
    garis = np.clip(np.array(garis), punggung - 0.4 * ry, punggung + 0.45 * ry)
    garis = np.convolve(np.r_[garis[0], garis, garis[-1]], [0.25, 0.5, 0.25], "valid")
    naik = (garis - punggung) / 2                   # separuh menggeser pusat, separuh menambah tebal
    pusat = np.c_[np.zeros(8), yc + naik + ry * np.array([0.12, 0.1, 0.06, 0.13, 0.03, -0.01, 0.06, 0.12]), zs]
    if kera:                                    # dada dan bahu jauh lebih besar daripada pinggul
        miring = np.array([-0.3, -0.26, -0.18, -0.08, 0.04, 0.14, 0.18, 0.16])
        sx = sx * np.array([0.8, 0.82, 0.86, 0.95, 1.1, 1.2, 1.15, 1.0])
        sy = sy * np.array([0.82, 0.84, 0.88, 0.96, 1.08, 1.16, 1.12, 1.0])
        pusat[:, 1] += ry * miring
    v, q = batang(pusat, rx * sx, ry * sy + naik * sy, n=10)
    w = m.bobot_sepanjang(v[:, 2], [(pantat + 0.4 * pj, 0), (pantat + 0.56 * pj, m.sendi("punggung", 0)),
                                    (pantat + 0.8 * pj, m.sendi("punggung", 1))])
    m.tambah((v, q), "badan", w)

    leher = m.sendi("leher", 0)
    kj = m.sendi("leher", 1)
    m.tambah(ruas(pangkal_leher - [0, 0, 0.2 * ry], kepala + [0, -0.2 * rk, -0.25 * rk],
                  min(0.72 * ry, 0.95 * rk), 0.62 * rk, 1.0, n=10), "leher", leher)
    m.tambah(bola(kepala, 0.92 * rk, 0.9 * rk, rk, n=14, lapis=9), "kepala", kj)
    if jenjang:
        a = kepala + 0.25 * (ujung_hidung - kepala)
        m.tambah(batang([a, (a + ujung_hidung) / 2, ujung_hidung], np.array([0.78, 0.58, 0.46]) * rk,
                        np.array([0.72, 0.52, 0.42]) * rk, n=10), "moncong", kj)
        hidung = ujung_hidung + (ujung_hidung - kepala) * 0.05
        hidung = hidung + [0, 0.08 * rk, 0]
        for t in np.linspace(0, 1, 7):                             # surai
            p = kepala * (1 - t) + (pangkal_leher + [0, 0.55 * ry, 0]) * t + [0, 0.55 * rk * (1 - t), -0.55 * rk]
            m.tambah(bola(p, 0.13 * rk, 0.42 * rk, 0.34 * rk, n=8, lapis=5), "surai", leher if t > 0.3 else kj)
    elif moncong > 0.15 * rk:
        a = kepala + [0, -0.22 * rk, 0.55 * rk]
        b = ujung_hidung + [0, 0, -0.12 * rk]
        m.tambah(batang([a, (a + b) / 2, b], np.array([0.6, 0.45, 0.3]) * rk,
                        np.array([0.48, 0.38, 0.26]) * rk, n=10), "moncong", kj)
        hidung = b + [0, 0.1 * rk, 0.06 * rk]
    else:
        m.tambah(bola(kepala + [0, -0.3 * rk, 0.78 * rk], 0.46 * rk, 0.3 * rk, 0.3 * rk), "moncong", kj)
        hidung = kepala + [0, -0.18 * rk, 1.06 * rk]
    if jenjang:
        for t in (-1, 1):
            m.tambah(bola(hidung + [t * 0.26 * rk, 0, -0.06 * rk], 0.09 * rk, n=8, lapis=5), "hidung", kj)
    else:
        m.tambah(bola(hidung, 0.15 * rk, 0.11 * rk, 0.1 * rk, n=8, lapis=5), "hidung", kj)
    if kera:
        m.tambah(bola(kepala + [0, -0.1 * rk, 0.66 * rk], 0.66 * rk, 0.72 * rk, 0.46 * rk, n=12), "muka", kj)
        m.tambah(bola(kepala + [0, -0.42 * rk, 0.95 * rk], 0.44 * rk, 0.27 * rk, 0.34 * rk), "muka", kj)
        _mata(m, kepala + [0, 0, 0.17 * rk], 0.9 * rk, 0.9 * rk, 1.03 * rk, 0.14 * rk, kj, 0.12)
        for t in (-1, 1):
            m.tambah(bola(kepala + [t * 0.98 * rk, 0, 0], 0.16 * rk, 0.3 * rk, 0.26 * rk, n=10, lapis=5),
                     "muka", kj)
    else:
        _mata(m, kepala, 0.92 * rk, 0.9 * rk, rk, 0.17 * rk, kj)

    # telinga: tinggi siluet di atas ubun-ubun
    di_atas = sm[:, u.iz(kz - rk): u.iz(kz + rk) + 1]
    puncak = np.flatnonzero(di_atas.any(1))
    tinggi_telinga = u.y(puncak[-1]) - (ky + 0.85 * rk) if len(puncak) else 0.0
    puncak_depan = lambda pilih: max([0] + [np.flatnonzero(u.muka[:, c])[-1] for c in np.flatnonzero(pilih)
                                            if u.muka[:, c].any()]) / S
    kol_ = np.abs(np.arange(u.W) - u.W / 2) / S
    tinggi_telinga = max(tinggi_telinga, puncak_depan(kol_ < 1.6 * rk) - puncak_depan(kol_ < 0.15 * rk))
    telinga = float(np.clip(tinggi_telinga, 0.25 * rk, 1.8 * rk))
    if kera:
        pass
    elif jenjang:
        _telinga(m, kepala, 0.92 * rk, 0.9 * rk, 0.8 * rk, kj, 0.27 * rk)
    elif not gajah:
        if tinggi_telinga < 0.45 * rk:                                # telinga bulat (beruang, tikus)
            for t in (-1, 1):
                p = kepala + [t * 0.6 * rk, 0.74 * rk, -0.05 * rk]
                m.tambah(bola(p, 0.32 * rk, 0.32 * rk, 0.16 * rk, n=10, lapis=5), "telinga", kj)
        else:
            _telinga(m, kepala, 0.92 * rk, 0.9 * rk, telinga + 0.1 * rk, kj,
                     min(0.34 * rk, 0.2 * rk + 0.12 * telinga))
    if gajah:
        # daun telinga dari foto depan, belalai, dan gading
        fm = u.muka.copy()
        fm[: u.iy(0.45)] = False
        kolom = np.abs(np.arange(u.W) - u.W / 2) / S
        hasil = lempeng(fm & (kolom > 0.7 * rk)[None, :], "xy", kz - 0.3 * rk, 0.035)
        if hasil is not None:
            hasil[0][:, 0] -= u.W / 2 / S
            m.tambah(hasil, "telinga", kj)
        daerah = sm.copy()
        daerah[:, : u.iz(zf + 2.0 * r_kaki + 0.3 * rk)] = False
        daerah[u.iy(ky - 0.6 * rk):] = False
        z_ujung, y_ujung = ujung_hidung[2] + 0.1 * rk, 0.12
        if daerah.sum() > 0.1 * (rk * S) ** 2:
            bb, kk = np.nonzero(daerah)
            y_ujung = float(u.y(bb.min()))
            z_ujung = float(max(u.z(np.median(kk[bb <= bb.min() + 6])), kz + 0.9 * rk))
        jalur = [kepala + [0, -0.15 * rk, 0.75 * rk], (0, (ky + y_ujung) / 2, z_ujung + 0.05 * rk),
                 (0, y_ujung + 0.06, z_ujung), (0, y_ujung, z_ujung + 0.08)]
        m.tambah(batang(jalur, np.array([0.36, 0.23, 0.15, 0.11]) * rk, n=10), "moncong", kj)
        for t in (-1, 1):
            a_ = kepala + [t * 0.32 * rk, -0.45 * rk, 0.75 * rk]
            m.tambah(batang([a_, a_ + [t * 0.08 * rk, -0.35 * rk, 0.35 * rk], a_ + [t * 0.1 * rk, -0.4 * rk, 0.8 * rk]],
                            np.array([0.11, 0.09, 0.03]) * rk, n=6), "taring", kj)
    else:
        # sayap terbuka di foto depan (kuda bersayap, griffin)
        fm = u.muka.copy()
        fm[: u.iy(perut)] = False
        kolom = np.abs(np.arange(u.W) - u.W / 2) / S
        luar = fm & (kolom > 0.7 * rx)[None, :]
        n_, label, st, _ = cv2.connectedComponentsWithStats(luar.astype(np.uint8))
        luar = np.isin(label, [i for i in range(1, n_) if st[i, cv2.CC_STAT_AREA] > 0.15 * (ry * S) ** 2])
        jauh_ = fm & (kolom > 1.9 * rx)[None, :]
        kiri_, kanan_ = jauh_[:, : u.W // 2].sum(), jauh_[:, u.W // 2:].sum()
        if min(kiri_, kanan_) > 0.25 * (ry * S) ** 2:
            hasil = lempeng(luar, "xy", zf - 0.1, 0.025)
            if hasil is not None:
                v, q = hasil
                v[:, 0] -= u.W / 2 / S
                v[:, 2] -= 0.3 * np.maximum(np.abs(v[:, 0]) - rx, 0)
                m.tambah((v, q), "sayap", m.sendi("punggung", 1))

    # duri: tepi atas yang bergerigi pada foto samping (landak)
    halus = _buang_tipis(sm, 0.045 * S)
    gerigi = sm & ~halus
    gerigi[: u.iy(yc)] = False
    if gerigi.sum() > 0.006 * sm.sum():
        acak = np.random.RandomState(3)
        nomor = 0
        for z in np.linspace(pantat + 0.04 * pj, pantat + 0.8 * pj, 10):
            f = (z - pantat) / pj
            for sudut in np.linspace(-1.3, 1.3, 9):
                nomor += 1
                arah = np.array([np.sin(sudut), np.cos(sudut), -1.1 + acak.uniform(-0.25, 0.25)])
                arah /= np.linalg.norm(arah)
                a_ = np.array([rx * np.sin(sudut) * 0.82, yc + ry * np.cos(sudut) * 0.82, z])
                panjang = (0.42 + 0.3 * (1 - f) + acak.uniform(-0.08, 0.08)) * ry
                m.tambah(batang([a_, a_ + arah * panjang], np.array([0.065, 0.008]) * ry, n=6),
                         "duri" if nomor % 3 == 0 else "duri_gelap", 0 if f < 0.55 else m.sendi("punggung", 0))

    # ekor: titik siluet terjauh di belakang pantat
    daerah = sm.copy()
    daerah[:, u.iz(pantat + 0.15 * ry):] = False
    daerah[: u.iy(perut), u.iz(zb - 2.5 * r_kaki): u.iz(zb + 2.5 * r_kaki)] = False
    bb, kk = np.nonzero(daerah)
    akar_ekor = np.array([0.0, yc + 0.45 * ry, pantat + 0.2 * ry])
    ujung_ekor = akar_ekor + [0, -0.1, -0.12]
    tengah_ekor = (akar_ekor + ujung_ekor) / 2
    r_ekor = 0.35 * r_kaki + 0.012
    berekor = False
    if len(bb) > 40:
        z_, y_ = u.z(kk), u.y(bb)
        jauh = np.hypot(z_ - akar_ekor[2], y_ - akar_ekor[1])
        pilih = jauh >= np.percentile(jauh, 96)
        # ekor hanya bila benar-benar menjulur ke belakang pantat; selebihnya buntut pendek
        if not kera and jauh.max() > 0.12 and akar_ekor[2] - z_[pilih].mean() > 0.55 * ry:
            berekor = True
            ujung_ekor = np.array([0.0, float(y_[pilih].mean()), float(z_[pilih].mean())])
            tengah_ekor = np.array([0.0, float(np.mean(y_)), float(np.mean(z_))])
            r_ekor = float(np.clip(len(bb) / S ** 2 / max(jauh.max(), 0.1) / 2, max(0.025, 0.6 * r_kaki), 0.13))
    if jenjang:                                            # ekor kuda jatuh di belakang pantat
        akar_ekor = np.array([0.0, yc + 0.6 * ry, pantat + 0.1 * ry])
        ujung_ekor = np.array([0.0, max(0.12, yc - 2.0 * ry), pantat - 0.55 * ry])
        tengah_ekor = np.array([0.0, yc, pantat - 0.6 * ry])
        r_ekor = 0.3 * ry
    if kera:
        # monyet berekor panjang: dari depan, di bawah badan hanya tampak satu juntaian tipis di tengah
        for f_ in (0.03, 0.06, 0.09):
            potong = astra._rentang(u.muka[u.iy(f_)])
            if len(potong) == 1:
                a_, b_ = potong[0]
                if b_ - a_ < 0.12 * S and abs((a_ + b_) / 2 - u.W / 2) < 0.12 * S:
                    berekor = True
        if berekor:
            ujung_ekor = np.array([0.0, 0.12, pantat - 1.1 * ry])
            tengah_ekor = np.array([0.0, 0.62 * yc, pantat - 0.7 * ry])
            r_ekor = 0.6 * r_kaki
    if gajah:                                              # ekor gajah kurus, menggantung
        ujung_ekor = np.array([0.0, max(0.15, yc - 1.2 * ry), pantat - 0.2 * ry])
        tengah_ekor = np.array([0.0, yc, pantat - 0.18 * ry])
        r_ekor = 0.55 * r_kaki
    titik = [akar_ekor, tengah_ekor, ujung_ekor]
    m.jalur("ekor", titik)
    jalur = satwa._jalur(titik, 3)
    for i in range(3 if berekor or not kera else 0):                  # kera besar tidak berekor
        ra, rb = r_ekor * (1.15 - 0.22 * i), r_ekor * (0.93 - 0.22 * i)
        m.tambah(ruas(jalur[i], jalur[i + 1], ra, rb, 1.1, n=8), "ekor", m.sendi("ekor", i))
        m.tambah(bola(jalur[i], ra * 1.05, n=8, lapis=5), "ekor", m.sendi("ekor", i))

    # empat kaki
    lebar_kaki = float(np.clip(0.72 * rx, 1.3 * r_kaki, 1.0 * rx))
    for nama, z0, depan_ in (("depan", zf, True), ("blk", zb, False)):
        for huruf in "AB":
            r = m.r(f"kaki_{nama}{huruf}")
            x = r["sisi"] * lebar_kaki
            pangkal = np.array([x, max(yc - 0.25 * ry, perut + 0.05), z0])
            tinggi = pangkal[1]
            lipat = 1.0 if depan_ else -1.0
            lutut = np.array([x, 0.55 * tinggi, z0 + (0.02 if depan_ else 0.07)])
            pergelangan = np.array([x, 0.2 * tinggi, z0 - (0.0 if depan_ else 0.05)])
            ujung = np.array([x, 0.55 * r_kaki, z0 + 0.012 * lipat])
            besar = 1.25 if depan_ else 1.55
            if kera:                                             # lengan panjang dan besar
                besar = 1.8 if depan_ else 1.4
                pangkal = np.array([x * 1.15, yc + (0.45 * ry if depan_ else -0.3 * ry), z0])
                lutut = np.array([x * 1.35, 0.52 * pangkal[1], z0 + (-0.02 if depan_ else 0.1)])
                pergelangan = np.array([x * 1.3, 0.16 * pangkal[1], z0 + (0.03 if depan_ else -0.02)])
                ujung = np.array([x * 1.3, 0.55 * r_kaki, z0 + 0.04])
            _kaki(m, r["nama"], [pangkal, lutut, pergelangan, ujung],
                  [besar * r_kaki, 1.05 * r_kaki, 0.8 * r_kaki, 0.8 * r_kaki])
            m.tambah(bola(pangkal, besar * 1.15 * r_kaki, n=12, lapis=7), "sendi_kaki", m.sendi(r["nama"], 0))


# ---------------------------------------------------------------- burung berdiri
def susun_burung_darat(u, m):
    sm = u.sisi
    inti = _buang_tipis(sm, 0.09 * S)
    if not inti.any():
        inti = sm
    bulat = _bulat_terbesar(inti)
    bz, by, br = u.z(bulat[0]), u.y(bulat[1]), bulat[2] / S
    br = float(np.clip(br, 0.12, 0.34))
    by = float(np.clip(by, 0.3, 0.65))
    # kepala: lingkaran terbesar di bagian paling atas
    bb = np.flatnonzero(sm.any(1))
    atas = bb[-1]
    daerah = inti.copy()
    daerah[: int(atas - 0.3 * S)] = False
    k = _bulat_terbesar(daerah)
    if k is None:
        kz, ky, rk = bz + br, by + 1.6 * br, 0.55 * br
    else:
        kz, ky, rk = u.z(k[0]), u.y(k[1]), k[2] / S
    rk = float(np.clip(rk, 0.07, 0.75 * br))
    ky = float(max(ky, by + 0.9 * br))
    kepala = np.array([0.0, ky, kz])
    depan = np.flatnonzero(sm[u.iy(ky - 0.6 * rk): u.iy(ky + 0.4 * rk) + 1].any(0))
    paruh = float(np.clip(u.z(depan[-1]) - (kz + 0.8 * rk) if len(depan) else 0.6 * rk, 0.5 * rk, 1.8 * rk))
    rx = float(np.clip(_setengah_badan(u, by, br), 0.75 * br, 1.05 * br))

    belakang = np.array([0.0, by - 0.25 * br, bz - 1.25 * br])
    dada = np.array([0.0, by + 0.35 * br, bz + 0.75 * br])
    m.pos[0], m.ujung[0] = (0, by, bz), (0, by + 0.02, bz)
    m.jalur("punggung", [(0, by, bz), dada])
    m.jalur("leher", [dada, (dada + kepala) / 2, kepala - [0, 0.3 * rk, 0], kepala + [0, -0.1 * rk, rk + paruh]])
    poros = [belakang, (belakang + [0, by, bz]) / 2, np.array([0, by, bz]), (dada + [0, by, bz]) / 2, dada]
    badan = batang(poros, rx * np.array([0.4, 0.86, 1.0, 0.92, 0.55]), br * np.array([0.4, 0.86, 1.02, 0.95, 0.55]), n=12)
    w = m.bobot_sepanjang(badan[0][:, 2], [(bz - 0.2 * br, 0), (bz + 0.6 * br, m.sendi("punggung", 0))])
    m.tambah(badan, "badan", w)
    m.tambah(ruas(dada - [0, 0.2 * br, 0.3 * br], kepala - [0, 0.2 * rk, 0.1 * rk], 0.62 * br, 0.62 * rk), "leher",
             m.sendi("leher", 0))
    kj = m.sendi("leher", 2)
    m.tambah(bola(kepala, 0.95 * rk, rk, rk, n=14, lapis=9), "kepala", kj)
    m.tambah(batang([kepala + [0, -0.1 * rk, 0.75 * rk], kepala + [0, -0.22 * rk, rk + 0.55 * paruh],
                     kepala + [0, -0.42 * rk, rk + paruh]], np.array([0.42, 0.24, 0.04]) * rk,
                    np.array([0.34, 0.19, 0.04]) * rk, n=6), "paruh", kj)
    _mata(m, kepala, 0.95 * rk, rk, rk, 0.2 * rk, kj, 0.18)

    # sayap terlipat dan ekor
    for t in (-1, 1):
        pusat = [dada + [t * 0.82 * rx, -0.2 * br, -0.25 * br], np.array([t * 1.02 * rx, by, bz - 0.1 * br]),
                 np.array([t * 0.86 * rx, by - 0.1 * br, bz - 0.75 * br]), belakang + [t * 0.3 * rx, 0.05 * br, -0.25 * br]]
        j = m.sendi("sayap", 0) if t > 0 else m.sendi("punggung", 0)
        m.tambah(batang(pusat, np.array([0.1, 0.17, 0.13, 0.03]) * br, np.array([0.35, 0.68, 0.5, 0.06]) * br, n=10),
                 "sayap", j)
    m.jalur("sayap", [dada + [rx, 0, 0], (rx, by, bz), belakang + [0.3 * rx, 0, 0]])
    ekor_px = np.argwhere(sm[:, : u.iz(bz - br)])
    ujung_ekor = belakang + [0, -0.4 * br, -0.9 * br]
    if len(ekor_px) > 40:
        z_, y_ = u.z(ekor_px[:, 1]), u.y(ekor_px[:, 0])
        jauh = np.hypot(z_ - belakang[2], y_ - belakang[1])
        pilih = jauh >= np.percentile(jauh, 93)
        ujung_ekor = np.array([0.0, max(float(y_[pilih].mean()), 0.04), float(z_[pilih].mean())])
    m.jalur("ekor", [belakang, (belakang + ujung_ekor) / 2, ujung_ekor])
    j0, j1 = satwa._jalur([belakang, ujung_ekor], 2)[1], ujung_ekor
    m.tambah(batang([belakang + [0, 0, 0.2 * br], j0], np.array([0.4, 0.55]) * rx, np.array([0.22, 0.14]) * br, n=8),
             "ekor", m.sendi("ekor", 0))
    m.tambah(batang([j0, j1], np.array([0.55, 0.62]) * rx, np.array([0.14, 0.04]) * br, n=8), "ekor", m.sendi("ekor", 1))

    r = 0.16 * br
    for nama in ("kakiA", "kakiB"):
        t = m.r(nama)["sisi"]
        pangkal = np.array([t * 0.45 * rx, by - 0.65 * br, bz])
        lutut = np.array([t * 0.45 * rx, 0.55 * pangkal[1], bz + 0.04])
        ujung = np.array([t * 0.48 * rx, 0.02, bz + 0.02])
        _kaki(m, nama, [pangkal, lutut, ujung], [1.7 * r, 0.75 * r, 0.6 * r], telapak=False)
        j = m.sendi(nama, 1)
        for dx, dz in ((-0.05, 0.09), (0.0, 0.11), (0.05, 0.09), (0.0, -0.07)):
            m.tambah(ruas(ujung, ujung + [dx, -0.008, dz], 0.55 * r, 0.22 * r, n=6), "telapak", j)


# ---------------------------------------------------------------- burung terbang / kelelawar
def susun_burung(u, m):
    sm = u.sisi
    Ht = sm.shape[0]
    tm = u.atas
    inti = _buang_tipis(sm, 0.1 * S)
    bulat = _bulat_terbesar(inti if inti.any() else sm)
    by = float(np.clip(u.y(bulat[1]), 0.3, 0.7))
    lebar = u.lebar
    br = float(np.clip(bulat[2] / S, 0.07 * lebar / 2, 0.22 * lebar / 2 + 0.05))
    br = 0.82 * float(np.clip(br, 0.1, 0.3))
    # panjang badan dari foto atas (kolom tengah)
    tengah = tm[:, int(u.W / 2 - 0.3 * br * S): int(u.W / 2 + 0.3 * br * S) + 1].any(1)
    zz = np.flatnonzero(tengah)
    z0, z1 = (u.z(zz[0]), u.z(zz[-1])) if len(zz) else (-3 * br, 3 * br)
    rk = 0.68 * br
    hidung = z1
    kz = hidung - 1.35 * rk
    badan_depan = kz - 0.4 * rk
    badan_blk = float(max(z0 + 0.28 * (z1 - z0), badan_depan - 4.2 * br))
    pj = badan_depan - badan_blk
    kepala = np.array([0.0, by + 0.45 * br, kz])

    m.pos[0], m.ujung[0] = (0, by, badan_blk + 0.5 * pj), (0, by + 0.02, badan_blk + 0.5 * pj)
    m.jalur("leher", [(0, by + 0.1 * br, badan_depan - 0.15 * pj), kepala - [0, 0.2 * rk, 0.6 * rk],
                      kepala + [0, 0, 1.3 * rk]])
    m.jalur("ekor", [(0, by, badan_blk + 0.1 * pj), (0, by, (badan_blk + z0) / 2), (0, by, z0)])
    pusat = [(0, by, badan_blk), (0, by, badan_blk + 0.25 * pj), (0, by, badan_blk + 0.6 * pj),
             (0, by + 0.08 * br, badan_blk + 0.85 * pj), (0, by + 0.2 * br, badan_depan)]
    m.tambah(batang(pusat, br * np.array([0.35, 0.78, 1.0, 0.9, 0.55]), br * np.array([0.35, 0.8, 1.02, 0.92, 0.58]),
                    n=12), "badan", 0)
    kj = m.sendi("leher", 1)
    m.tambah(ruas((0, by, badan_depan - 0.2 * pj), kepala - [0, 0.2 * rk, 0.2 * rk], 0.66 * br, 0.62 * rk), "leher",
             m.sendi("leher", 0))
    m.tambah(bola(kepala, 0.95 * rk, 0.92 * rk, rk, n=14, lapis=9), "kepala", kj)
    # kelelawar bertelinga; burung berparuh
    bb = np.flatnonzero(u.muka.any(1))
    kol = np.abs(np.arange(u.W) - u.W / 2) / S
    atas_muka = u.muka[int(bb[-1] - 0.12 * Ht):] & ((kol < 2.2 * br) & (kol > 0.35 * br))[None, :]
    sumbu = u.muka[:, (kol < 0.15 * br)].any(1)
    bertelinga = atas_muka.any() and np.flatnonzero(atas_muka.any(1))[-1] + int(bb[-1] - 0.12 * Ht) \
        > np.flatnonzero(sumbu)[-1] + 0.05 * Ht
    if bertelinga:
        _telinga(m, kepala, 0.95 * rk, 0.92 * rk, 1.3 * rk, kj, 0.42 * rk)
        m.tambah(bola(kepala + [0, -0.28 * rk, 0.82 * rk], 0.45 * rk, 0.3 * rk, 0.36 * rk), "moncong", kj)
        m.tambah(bola(kepala + [0, -0.12 * rk, 1.14 * rk], 0.16 * rk, 0.11 * rk, 0.09 * rk, n=8, lapis=5), "hidung", kj)
    else:
        m.tambah(batang([kepala + [0, -0.05 * rk, 0.75 * rk], kepala + [0, -0.18 * rk, 1.2 * rk],
                         kepala + [0, -0.42 * rk, 1.5 * rk]], np.array([0.42, 0.24, 0.04]) * rk,
                        np.array([0.34, 0.2, 0.04]) * rk, n=6), "paruh", kj)
    _mata(m, kepala, 0.95 * rk, 0.92 * rk, rk, 0.2 * rk, kj)

    # sayap dan ekor dari denah foto atas
    kol = np.abs(np.arange(u.W) - u.W / 2) / S
    sayap = tm & (kol > 0.75 * br)[None, :]
    for nama in ("sayapA", "sayapB"):
        t = m.r(nama)["sisi"]
        sisi = sayap & (((np.arange(u.W) - u.W / 2) * t > 0)[None, :])
        sisi = _buang_tipis(sisi, 3)
        rr, cc = np.nonzero(sisi)
        if len(rr) < 50:
            continue
        ujung_x = float(np.percentile(np.abs(u.x(cc)), 99.5))
        rentang = ujung_x - 0.75 * br

        def z_di(a, c=cc, r=rr, awal=ujung_x):
            pilih = np.abs(np.abs(u.x(c)) - a) < 0.05 * awal
            return float(u.z(np.percentile(r[pilih], 80))) if pilih.any() else float(u.z(np.median(r)))

        xs = [0.6 * br, 0.75 * br + 0.35 * rentang, 0.75 * br + 0.68 * rentang, ujung_x]
        titik = [np.array([t * a, by + 0.2 * br + 0.12 * max(a - br, 0), z_di(a)]) for a in xs]
        titik[0][2] = float(np.clip(titik[0][2], badan_blk + 0.3 * pj, badan_depan))
        m.jalur(nama, titik)
        hasil = lempeng(sisi, "xz", by + 0.2 * br, 0.018)
        if hasil is None:
            continue
        v, q = hasil
        v[:, 0] -= u.W / 2 / S
        v[:, 2] -= u.panjang / 2
        a = np.abs(v[:, 0])
        v[:, 1] += 0.12 * np.maximum(a - br, 0)
        s = [m.sendi(nama, i) for i in range(3)]
        w = m.bobot_sepanjang(a, [(0.6 * br, 0), (br + 0.05 * rentang, s[0]), (xs[1] - 0.06 * rentang, s[0]),
                                  (xs[1] + 0.06 * rentang, s[1]), (xs[2] - 0.06 * rentang, s[1]),
                                  (xs[2] + 0.06 * rentang, s[2])])
        m.tambah((v, q), "sayap", w)
        # tulang tepi depan sayap
        for i in range(3):
            m.tambah(ruas(titik[i] + [0, 0.006, 0], titik[i + 1] + [0, 0.006, 0], 0.13 * br * (1 - 0.25 * i),
                          0.1 * br * (1 - 0.25 * i), n=8), "tulang", s[i])
            m.tambah(bola(titik[i + 1] + [0, 0.006, 0], 0.11 * br * (1 - 0.22 * i), n=8, lapis=5), "tulang", s[i])
    ekor = tm & (kol <= 0.75 * br * 2.2)[None, :]
    ekor[u.iz(badan_blk + 0.15 * pj):] = False
    hasil = lempeng(ekor, "xz", by, 0.018)
    if hasil is not None:
        v, q = hasil
        v[:, 0] -= u.W / 2 / S
        v[:, 2] -= u.panjang / 2
        m.tambah((v, q), "ekor", m.sendi("ekor", 1))
    for nama in ("kakiA", "kakiB"):
        t = m.r(nama)["sisi"]
        pangkal = np.array([t * 0.5 * br, by - 0.7 * br, badan_blk + 0.3 * pj])
        lutut = pangkal + [0, -0.45 * br, -0.1 * br]
        ujung = lutut + [0, -0.45 * br, 0.3 * br]
        _kaki(m, nama, [pangkal, lutut, ujung], [0.22 * br, 0.14 * br, 0.1 * br], telapak=False)


# ---------------------------------------------------------------- ikan, paus
def susun_ikan(u, m, paus=False):
    sm = u.sisi
    inti = _buang_tipis(sm, (0.16 if paus else 0.2) * S)
    if inti.sum() < 0.3 * sm.sum():
        inti = _buang_tipis(sm, 0.08 * S)
    kolom = np.flatnonzero(inti.any(0))
    zz = np.linspace(u.z(kolom[0]), u.z(kolom[-1]), 11)
    atas, bawah = [], []
    for z in zz:
        b = np.flatnonzero(inti[:, u.iz(z)])
        if not len(b):
            b = np.flatnonzero(sm[:, u.iz(z)])
        atas.append(u.y(b[-1]) if len(b) else 0.55)
        bawah.append(u.y(b[0]) if len(b) else 0.45)
    halus = lambda a: np.convolve(np.r_[a[0], a, a[-1]], [0.25, 0.5, 0.25], "valid")
    atas, bawah = halus(np.array(atas)), halus(np.array(bawah))
    pusat_y, ry = (atas + bawah) / 2, np.maximum((atas - bawah) / 2, 0.025)
    cadangan = _setengah_badan(u, float(np.median(pusat_y)), float(ry.max())) if u.atas is None else 0.55 * ry.max()
    rx = np.array([min(max(_lebar_atas(u, z, cadangan), 0.3 * r), 1.0 * r) for z, r in zip(zz, ry)])
    rx = halus(rx)
    ry[[0, -1]] *= 0.7
    rx[[0, -1]] *= 0.6
    pj = zz[-1] - zz[0]
    tengah = float(np.interp(zz[0] + 0.55 * pj, zz, pusat_y))
    m.pos[0], m.ujung[0] = (0, tengah, zz[0] + 0.55 * pj), (0, tengah + 0.02, zz[0] + 0.55 * pj)
    di = lambda t: np.array([0.0, float(np.interp(zz[0] + t * pj, zz, pusat_y)), zz[0] + t * pj])
    m.jalur("kepala", [di(0.55), di(0.78), di(1.0)])
    z_ekor = float(u.z(np.flatnonzero(sm.any(0))[0]))
    m.jalur("badan", [di(0.52), di(0.36), di(0.2), di(0.05), np.array([0, di(0)[1], z_ekor])])
    badan = batang(np.c_[np.zeros(len(zz)), pusat_y, zz], rx, ry, n=12)
    s = [m.sendi("badan", i) for i in range(4)]
    w = m.bobot_sepanjang(badan[0][:, 2], [(di(0.05)[2], s[3]), (di(0.2)[2], s[2]), (di(0.36)[2], s[1]),
                                          (di(0.5)[2], s[0]), (di(0.62)[2], 0), (di(0.8)[2], m.sendi("kepala", 0))])
    m.tambah(badan, "badan", w)
    # sirip: sisa siluet samping di luar badan yang benar-benar dibentuk, supaya pangkalnya menempel
    kolom_z = u.z(np.arange(sm.shape[1]))
    y_baris = u.y(np.arange(sm.shape[0]))[:, None]
    tepi_atas = np.interp(kolom_z, zz, pusat_y + 0.8 * ry, left=-9, right=-9)
    tepi_bawah = np.interp(kolom_z, zz, pusat_y - 0.8 * ry, left=9, right=9)
    sisa = sm & ~((y_baris >= tepi_bawah[None, :]) & (y_baris <= tepi_atas[None, :]))
    sisa = _buang_tipis(sisa, 0.025 * S)
    n, label, st, pus = cv2.connectedComponentsWithStats(sisa.astype(np.uint8))
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 0.004 * S * S:
            continue
        cz, cy = u.z(pus[i][0]), u.y(pus[i][1])
        if cz > di(0.84)[2]:                  # moncong dan mulut bukan sirip
            continue
        hasil = lempeng(label == i, "zy", 0.0, 0.022)
        if hasil is None:
            continue
        v, q = hasil
        v[:, 2] -= u.panjang / 2
        if cz < di(0.12)[2]:
            kunci, j = "sirip_ekor", s[3]
            if paus and u.atas is not None:                       # ekor paus mendatar
                ekor = u.atas.copy()
                ekor[u.iz(di(0.1)[2]):] = False
                datar = lempeng(ekor, "xz", float(di(0)[1]), 0.03)
                if datar is not None:
                    datar[0][:, 0] -= u.W / 2 / S
                    datar[0][:, 2] -= u.panjang / 2
                    m.tambah(datar, kunci, j)
                    continue
        elif cy > float(np.interp(cz, zz, pusat_y)):
            kunci, j = "sirip", (m.sendi("sirip_atas") if not paus else m.sendi("sirip"))
        else:
            kunci, j = "sirip", (m.sendi("sirip_bawah") if not paus else s[1])
        m.tambah((v, q), kunci, j)
    for nama, tanda in (("sirip_atas", 1), ("sirip_bawah", -1), ("sirip", 1)):
        if any(r["nama"] == nama for r in m.rantai):
            p = di(0.55)
            m.jalur(nama, [p + [0, tanda * float(ry.max()) * 0.7, 0], p + [0, tanda * float(ry.max()) * 1.5, -0.1]])
    # sirip dada, mata, mulut
    kj = m.sendi("kepala", 1)
    rmax = float(ry.max())
    for t in (-1, 1):
        a = di(0.66) + [t * float(np.interp(zz[0] + 0.66 * pj, zz, rx)) * 0.9, -0.35 * rmax, 0]
        pusat = [a, a + [t * 0.28 * rmax, -0.18 * rmax, -0.2 * rmax], a + [t * 0.55 * rmax, -0.45 * rmax, -0.55 * rmax]]
        m.tambah(batang(pusat, np.array([0.22, 0.3, 0.05]) * rmax, np.array([0.06, 0.05, 0.02]) * rmax, n=8),
                 "sirip", 0)
        z = zz[0] + 0.86 * pj
        p = np.array([t * float(np.interp(z, zz, rx)) * 0.92, float(np.interp(z, zz, pusat_y))
                      + 0.2 * float(np.interp(z, zz, ry)), z])
        r = 0.14 * rmax
        m.tambah(bola(p, 0.6 * r, r, r, n=10, lapis=5), "putih", kj)
        m.tambah(bola(p + [t * 0.45 * r, 0, 0.1 * r], 0.3 * r, 0.56 * r, 0.56 * r, n=8, lapis=5), "mata", kj)
    z = zz[0] + 0.93 * pj
    yy = float(np.interp(z, zz, pusat_y)) - 0.35 * float(np.interp(z, zz, ry))
    lx = float(np.interp(z, zz, rx))
    m.tambah(batang([(-0.85 * lx, yy, z), (0, yy, zz[-1] - 0.01), (0.85 * lx, yy, z)], 0.02 * rmax / 0.2, n=6), "mulut", kj)


# ---------------------------------------------------------------- belut / ular
def susun_belut(u, m):
    sm = u.sisi
    d = cv2.distanceTransform(np.pad(sm, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    r = float(np.clip(np.percentile(d[sm], 92) / S, 0.05, 0.16))
    pj = max(u.panjang, 3.0)
    zz = np.linspace(-pj / 2, pj / 2, 13)
    t = np.linspace(0, 1, 13)
    jari = r * np.interp(t, [0, 0.3, 0.7, 0.9, 1], [0.15, 0.85, 1.0, 0.8, 0.85])
    poros = np.c_[r * 1.6 * np.sin(2.2 * np.pi * t) * np.interp(t, [0, 0.8, 1], [1, 0.6, 0]), jari, zz]
    m.pos[0], m.ujung[0] = poros[6], poros[6] + [0, 0.02, 0]
    m.jalur("depan", list(poros[6:]))
    m.jalur("belakang", list(poros[:7][::-1]))
    urut = [m.sendi("belakang", i) for i in (5, 4, 3, 2, 1, 0)] + [m.sendi("depan", i) for i in range(6)]
    for i in range(12):
        v, q = ruas(poros[i], poros[i + 1], float(jari[i]), float(jari[i + 1]), 1.04, n=12)
        m.tambah((v, q), "badan", urut[i])
        m.tambah(bola(poros[i + 1], float(jari[i + 1]) * 0.96, n=10, lapis=5), "sendi_badan", urut[i])
    k = poros[-1] + [0, 0.15 * r, 0.6 * r]
    kj = urut[-1]
    m.tambah(bola(k, 1.15 * r, 0.85 * r, 1.45 * r, n=14, lapis=9), "kepala", kj)
    _mata(m, k, 1.15 * r, 0.85 * r, 1.45 * r, 0.26 * r, kj, 0.45)
    m.tambah(batang([k + [0, -0.1 * r, 1.35 * r], k + [0, -0.25 * r, 2.1 * r]], 0.07 * r, n=6), "lidah", kj)


# ---------------------------------------------------------------- pari
def susun_pari(u, m):
    tm = u.atas if u.atas is not None else u.muka
    kol = np.abs(np.arange(tm.shape[1]) - tm.shape[1] / 2) / S
    cakram = _buang_tipis(tm, 0.1 * S)
    rr, cc = np.nonzero(cakram)
    z0, z1 = u.z(np.percentile(rr, 1)), u.z(np.percentile(rr, 99))
    lx = float(np.percentile(kol[cc], 99))
    y = 0.16
    pj = z1 - z0
    m.pos[0], m.ujung[0] = (0, y, z0 + 0.5 * pj), (0, y + 0.02, z0 + 0.5 * pj)
    m.jalur("kepala", [(0, y, z0 + 0.65 * pj), (0, y, z1)])
    ekor_z = float(u.z(np.flatnonzero(tm.any(1))[0]))
    ekor_z = min(ekor_z, z0 - 0.4 * pj)
    m.jalur("ekor", [(0, y, z0 + 0.1 * pj), (0, y, (z0 + ekor_z) / 2), (0, y, ekor_z)])
    for nama in ("sayapA", "sayapB"):
        t = m.r(nama)["sisi"]
        titik = [(t * 0.2 * lx, y, z0 + 0.55 * pj), (t * 0.6 * lx, y, z0 + 0.52 * pj), (t * lx, y, z0 + 0.5 * pj)]
        m.jalur(nama, titik)
        sisi = cakram & (((np.arange(tm.shape[1]) - tm.shape[1] / 2) * t > -0.02 * S)[None, :])
        hasil = lempeng(sisi, "xz", y, 0.05)
        if hasil is None:
            continue
        v, q = hasil
        v[:, 0] -= tm.shape[1] / 2 / S
        v[:, 2] -= u.panjang / 2
        w = m.bobot_sepanjang(np.abs(v[:, 0]), [(0.18 * lx, 0), (0.32 * lx, m.sendi(nama, 0)),
                                               (0.56 * lx, m.sendi(nama, 0)), (0.66 * lx, m.sendi(nama, 1))])
        m.tambah((v, q), "sayap", w)
    m.tambah(batang([(0, y, z0 - 0.02), (0, y + 0.02, z0 + 0.35 * pj), (0, y + 0.03, z0 + 0.65 * pj), (0, y, z1 - 0.03)],
                    np.array([0.07, 0.2, 0.22, 0.1]) * lx, np.array([0.04, 0.1, 0.11, 0.05]) * lx, n=12), "badan", 0)
    jalur = satwa._jalur([(0, y, z0 + 0.05 * pj), (0, y, ekor_z)], 3)
    for i in range(3):
        m.tambah(ruas(jalur[i], jalur[i + 1], 0.045 * lx * (1 - 0.28 * i), 0.045 * lx * (1 - 0.28 * (i + 1)), n=8),
                 "ekor", m.sendi("ekor", i))
    _mata(m, np.array([0.0, y + 0.04, z0 + 0.72 * pj]), 0.17 * lx, 0.1 * lx, 0.1 * pj, 0.045 * lx,
          m.sendi("kepala"), 0.9)


# ---------------------------------------------------------------- melata berkaki, katak, kura
def _ujung_kaki(u, sumbu_z, badan_x, z_depan, z_blk):
    """Ujung empat kaki dari denah: titik terjauh dari sumbu di tiap kuadran."""
    hasil = {}
    rr, cc = np.nonzero(u.atas)
    x, z = u.x(cc), u.z(rr)
    for urut, lo, hi in ((0, sumbu_z, z_depan + 0.25), (1, z_blk - 0.25, sumbu_z)):
        for t in (-1, 1):
            pilih = (x * t > badan_x * 1.15) & (z >= lo) & (z <= hi)
            if pilih.sum() > 30:
                batas = np.percentile(x[pilih] * t, 93)
                jauh = pilih & (x * t >= batas)
                hasil[t, urut] = (float(np.abs(x[jauh]).mean()), float(z[jauh].mean()))
    for urut, z_ in ((0, z_depan), (1, z_blk)):               # kiri dan kanan disamakan
        ada = [hasil[t, urut] for t in (-1, 1) if (t, urut) in hasil]
        rata = tuple(np.mean(ada, axis=0)) if ada else (2.2 * badan_x, z_)
        for t in (-1, 1):
            hasil[t, urut] = (float(rata[0]), float(rata[1]))
    return hasil


def susun_melata(u, m, jenis):
    sm, tm = u.sisi, u.atas
    bb = np.flatnonzero(tm.any(1))
    z0, z1 = float(u.z(bb[0])), float(u.z(bb[-1]))
    pj = z1 - z0
    tebal = _buang_tipis(tm, 0.08 * S)
    bulat = _bulat_terbesar(tebal if tebal.any() else tm)
    bz, rx = float(u.z(bulat[1])), float(bulat[2] / S)
    rx = float(np.clip(rx, 0.08 * min(u.lebar, pj), 0.42 * u.lebar))
    ry = {"katak": 0.28, "kura": 0.3, "kadal": 0.2}[jenis]
    ry = float(min(ry, rx * (0.9 if jenis != "kadal" else 1.0)))
    yc = ry + (0.1 if jenis != "katak" else 0.16)
    ekor = jenis == "kadal"
    if ekor:
        bz = float(np.clip(bz, z0 + 0.45 * pj, z0 + 0.65 * pj))
        setengah = 0.19 * pj
    else:
        bz = float(z0 + 0.46 * pj)
        setengah = 0.33 * pj
        rx = float(max(rx, 0.55 * setengah))
    blk, dpn = bz - setengah, bz + setengah
    rk = float(min(0.75 * rx, 0.55 * (z1 - dpn) + 0.06))
    rk = float(np.clip(rk, 0.08, 0.3))
    kepala = np.array([0.0, yc + (0.45 * ry if jenis == "katak" else 0.15 * ry), max(z1 - 1.1 * rk, dpn + 0.3 * rk)])
    m.pos[0], m.ujung[0] = (0, yc, bz), (0, yc + 0.02, bz)
    nama_rantai = [r["nama"] for r in m.rantai]
    if "punggung" in nama_rantai:
        m.jalur("punggung", [(0, yc, bz), (0, yc, dpn)])
    m.jalur("leher", [(0, yc, dpn - 0.1 * setengah), kepala - [0, 0, 0.6 * rk], kepala + [0, 0, 1.2 * rk]])
    poros = [(0, yc - 0.15 * ry, blk), (0, yc, blk + 0.35 * setengah), (0, yc + 0.05 * ry, bz),
             (0, yc + 0.1 * ry, dpn - 0.35 * setengah), (0, yc + 0.05 * ry, dpn)]
    sx, sy = np.array([0.45, 0.88, 1.0, 0.9, 0.62]), np.array([0.45, 0.85, 1.0, 0.92, 0.65])
    if jenis == "kura":
        m.tambah(batang(poros, rx * sx * 0.8, ry * sy * 0.5, n=12), "badan", 0)
        t = np.linspace(0.02, 1.45, 6)
        kubah = np.c_[np.zeros(6), yc + 1.15 * ry * np.sin(t), np.full(6, bz)]
        m.tambah(batang(kubah, rx * 1.12 * np.cos(t), setengah * 1.08 * np.cos(t), n=14), "tempurung", 0)
        m.tambah(batang([(0, yc - 0.05 * ry, bz), (0, yc + 0.16 * ry, bz)], rx * 1.2, setengah * 1.16, n=14), "tepi", 0)
    else:
        v, q = batang(poros, rx * sx, ry * sy, n=12)
        w = m.bobot_sepanjang(v[:, 2], [(bz, 0), (dpn, m.sendi("punggung" if "punggung" in nama_rantai else "leher", 0))])
        m.tambah((v, q), "badan", w)
    kj = m.sendi("leher", 1)
    m.tambah(ruas((0, yc, dpn - 0.25 * setengah), kepala - [0, 0.1 * rk, 0.3 * rk], 0.75 * rk, 0.68 * rk), "leher",
             m.sendi("leher", 0))
    if jenis == "katak":
        m.tambah(bola(kepala, 1.25 * rk, 0.72 * rk, rk, n=16, lapis=9), "kepala", kj)
        for t in (-1, 1):
            p = kepala + [t * 0.68 * rk, 0.6 * rk, 0.1 * rk]
            m.tambah(bola(p, 0.42 * rk, n=12, lapis=7), "kepala", kj)
            m.tambah(bola(p + [t * 0.12 * rk, 0.06 * rk, 0.3 * rk], 0.22 * rk, 0.24 * rk, 0.16 * rk, n=10, lapis=5),
                     "putih", kj)
            m.tambah(bola(p + [t * 0.16 * rk, 0.07 * rk, 0.43 * rk], 0.12 * rk, 0.14 * rk, 0.07 * rk, n=8, lapis=5),
                     "mata", kj)
        m.tambah(batang([kepala + [-0.95 * rk, -0.2 * rk, 0.6 * rk], kepala + [0, -0.24 * rk, 1.0 * rk],
                         kepala + [0.95 * rk, -0.2 * rk, 0.6 * rk]], 0.05 * rk, n=6), "mulut", kj)
    else:
        m.tambah(bola(kepala, 0.95 * rk, 0.7 * rk, 1.15 * rk, n=14, lapis=9), "kepala", kj)
        a = kepala + [0, -0.12 * rk, 0.8 * rk]
        m.tambah(batang([a, a + [0, -0.03 * rk, 0.45 * rk], a + [0, -0.08 * rk, 0.75 * rk]],
                        np.array([0.66, 0.45, 0.22]) * rk, np.array([0.38, 0.28, 0.16]) * rk, n=10), "moncong", kj)
        _mata(m, kepala, 0.95 * rk, 0.7 * rk, 1.1 * rk, 0.2 * rk, kj, 0.5)

    if "ekor" in nama_rantai:
        akar = np.array([0.0, yc - 0.1 * ry, blk + 0.15 * setengah])
        panjang = max(blk - z0, 0.16 if jenis == "kura" else 0.3)
        ujung = np.array([0.0, max(0.03, 0.25 * yc), blk - panjang if ekor else blk - 0.18 * setengah - 0.08])
        titik = [akar, (akar + ujung) / 2 + [0, -0.05, 0], ujung]
        m.jalur("ekor", titik)
        n = len(m.r("ekor")["sendi"])
        jalur = satwa._jalur(titik, n)
        r0 = 0.55 * ry if ekor else 0.22 * ry
        for i in range(n):
            m.tambah(ruas(jalur[i], jalur[i + 1], r0 * (1 - i / (n + 0.4)), r0 * (1 - (i + 1) / (n + 0.4)), n=10),
                     "ekor", m.sendi("ekor", i))
            if i:
                m.tambah(bola(jalur[i], r0 * (1 - i / (n + 0.4)) * 0.98, n=8, lapis=5), "ekor", m.sendi("ekor", i))

    ujung = _ujung_kaki(u, bz, rx, dpn, blk)
    r = float(np.clip(0.3 * ry, 0.03, 0.09))
    for rantai_ in [x for x in m.rantai if x["peran"] == "kaki"]:
        t, urut = rantai_["sisi"], rantai_["urut"]
        x_kaki, z_kaki = ujung[t, urut]
        x_kaki = float(np.clip(x_kaki, rx + 2.2 * r, rx + 0.6 * pj))
        pangkal = np.array([t * 0.72 * rx, yc - 0.25 * ry, dpn - 0.3 * setengah if urut == 0 else blk + 0.3 * setengah])
        tapak = np.array([t * x_kaki, 0.6 * r, z_kaki])
        n = len(rantai_["sendi"])
        if jenis == "katak" and urut == 1:                     # kaki belakang katak terlipat
            lutut = np.array([t * (rx + 0.75 * (x_kaki - rx)), yc + 0.05, blk + 0.75 * setengah])
            tumit = np.array([t * (rx + 0.35 * (x_kaki - rx)), 0.12, blk - 0.05])
            titik, jari = [pangkal, lutut, tumit, tapak], [2.2 * r, 1.25 * r, 0.8 * r, 0.6 * r]
        else:
            lutut = np.array([t * (rx + 0.62 * (x_kaki - rx)), yc + (0.02 if jenis == "katak" else 0.06),
                              (pangkal[2] + z_kaki) / 2])
            titik, jari = [pangkal, lutut, tapak], [1.35 * r, 1.0 * r, 0.7 * r]
        _kaki(m, rantai_["nama"], titik, jari, telapak=False)
        j = m.sendi(rantai_["nama"], n - 1)
        for a in (-0.6, 0.0, 0.6):
            arah = np.array([t * np.sin(0.6 + a) * 0.9, 0, np.cos(0.6 + a) * (1 if urut == 0 else 0.8)])
            m.tambah(ruas(tapak, tapak + arah * 2.3 * r + [0, -0.35 * r, 0], 0.55 * r, 0.3 * r, n=8), "telapak", j)
            m.tambah(bola(tapak + arah * 2.3 * r + [0, -0.35 * r, 0], 0.34 * r, n=8, lapis=5), "telapak", j)


# ---------------------------------------------------------------- laba-laba
def susun_laba(u, m):
    tm = u.atas
    bb, cc = np.nonzero(tm)
    jari_max = float(np.percentile(np.hypot(u.x(cc), u.z(bb) - np.median(u.z(bb))), 98.5))
    zc = float(np.median(u.z(bb)))
    tebal = _bulat_terbesar(tm)
    rb = float(np.clip(tebal[2] / S, 0.12 * jari_max, 0.3 * jari_max))
    yc = float(max(0.55 * rb + 0.12, 0.3))
    m.pos[0], m.ujung[0] = (0, yc, zc), (0, yc + 0.02, zc)
    m.tambah(bola(np.array([0, yc, zc + 0.35 * rb]), 0.72 * rb, 0.55 * rb, 0.85 * rb, n=14, lapis=9), "badan", 0)
    m.jalur("perut", [(0, yc, zc - 0.2 * rb), (0, yc + 0.15 * rb, zc - 1.2 * rb), (0, yc + 0.15 * rb, zc - 2.3 * rb)])
    m.tambah(bola(np.array([0, yc + 0.2 * rb, zc - 1.35 * rb]), rb, 0.85 * rb, 1.25 * rb, n=16, lapis=9), "perut",
             m.sendi("perut", 1))
    for t in (-1, 1):
        for dx, dy, r in ((0.2, 0.26, 0.11), (0.45, 0.2, 0.07), (0.14, 0.48, 0.06)):
            m.tambah(bola(np.array([t * dx * rb, yc + dy * rb, zc + 1.1 * rb - 0.3 * dx * rb - 0.25 * dy * rb]), r * rb,
                          n=8, lapis=5), "mata", 0)
        m.tambah(ruas((t * 0.2 * rb, yc - 0.1 * rb, zc + 1.05 * rb), (t * 0.16 * rb, yc - 0.6 * rb, zc + 1.3 * rb),
                      0.14 * rb, 0.04 * rb, n=8), "taring", 0)
    r = 0.14 * rb
    for rantai_ in [x for x in m.rantai if x["peran"] == "kaki"]:
        t, urut = rantai_["sisi"], rantai_["urut"]
        sudut = np.radians((38, 72, 108, 145)[urut])
        arah = np.array([t * np.sin(sudut), 0, np.cos(sudut)])
        pusat = np.array([0, yc, zc + 0.3 * rb])
        pangkal = pusat + arah * 0.6 * rb
        lutut = pusat + arah * (0.55 * jari_max) + [0, 0.55 * rb + 0.08, 0]
        lutut2 = pusat + arah * (0.82 * jari_max) + [0, -0.35 * yc, 0]
        tapak = pusat + arah * jari_max
        tapak[1] = 0.6 * r
        _kaki(m, rantai_["nama"], [pangkal, lutut, lutut2, tapak], [1.35 * r, 1.05 * r, 0.8 * r, 0.45 * r],
              telapak=False)


# ---------------------------------------------------------------- warna
def warnai(u, v, q, kunci):
    """Warna rata per bagian dan zona, dicuplik dari foto yang menghadap muka itu."""
    foto = dict(u.foto, _samping=u.foto_samping)
    pusat = v[q].mean(axis=1)
    normal = np.cross(v[q[:, 2]] - v[q[:, 0]], v[q[:, 3]] - v[q[:, 1]])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    lo, hi = v.min(0), v.max(0)
    inti = {n: cv2.erode((a[..., 3] > 127).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0 for n, a in foto.items()}

    def cuplik(i):
        x, y, z = pusat[i]
        nx, ny, nz = normal[i]
        tx = np.clip(x / u.lebar + 0.5, 0, 1)
        tz = np.clip(z / u.panjang + 0.5, 0, 1)
        ty = np.clip(1 - y, 0, 1)
        if abs(nx) >= max(abs(ny), abs(nz)):
            urutan = [("_samping", tz, ty)]
        elif abs(ny) >= abs(nz):
            urutan = [("atas" if ny > 0 else "bawah", tx, tz if ny > 0 else 1 - tz), ("_samping", tz, ty)]
        else:
            urutan = [("depan", tx, ty) if nz > 0 else ("belakang", 1 - tx, ty), ("_samping", tz, ty)]
        for nama, a, b in urutan:
            if nama not in foto:
                continue
            img = foto[nama]
            h, w = img.shape[:2]
            r = max(2, int(0.012 * h))
            cx, cy = int(a * (w - 1)), int(b * (h - 1))
            sl = (slice(max(cy - r, 0), cy + r + 1), slice(max(cx - r, 0), cx + r + 1))
            px = img[sl][..., :3][inti[nama][sl]]
            if len(px) > 3:
                return px
        return np.zeros((0, 3), np.uint8)

    kelompok = {}
    for i, kn in enumerate(kunci):
        zona = 0
        if kn in ("badan", "tempurung", "sayap", "kepala", "ekor", "leher", "perut"):
            arah = 1 if normal[i, 1] > 0.55 else 2 if normal[i, 1] < -0.45 else 0
            bagian = int((pusat[i, 2] - lo[2]) / max(hi[2] - lo[2], 1e-9) * 3.999) if kn in ("badan", "tempurung") else 0
            if kn == "sayap":
                arah = 0 if normal[i, 1] >= 0 else 2
                bagian = int(abs(pusat[i, 0]) / max(hi[0], 1e-9) * 2.999)
            zona = (arah, bagian)
        kelompok.setdefault((kn, zona), []).append(i)

    def median(ix):
        px = [cuplik(i) for i in ix]
        px = [a for a in px if len(a)]
        return None if not px else np.median(np.vstack(px), axis=0)

    kulit = None
    if "muka" in kunci:                                            # wajah kera: cuplik bagian tengah kepala
        d = u.foto["depan"]
        hd, wd = d.shape[:2]
        pilih = np.asarray(kunci) == "muka"
        cy = int(np.clip(1 - pusat[pilih, 1].mean(), 0.02, 0.95) * (hd - 1))
        kotak = d[max(cy - hd // 14, 0):cy + hd // 14, int(0.43 * wd):int(0.57 * wd)]
        px = kotak[..., :3][kotak[..., 3] > 127]
        if len(px) > 9:
            kulit = np.median(px, axis=0)
    samping = foto["_samping"]
    semua = samping[..., :3][samping[..., 3] > 127]
    umum = np.median(semua, axis=0)
    warna = np.tile(umum, (len(q), 1))
    kera = "muka" in kunci
    badan = median([i for i, kn in enumerate(kunci) if kn == "badan"]) if kera else None
    for (kn, _), ix in kelompok.items():
        c = median(ix)
        if c is None:
            c = umum
        if kn == "muka" and kulit is not None:
            c = kulit
        if kera and kn == "kepala":                                # ubun-ubun kera sewarna badannya
            c = badan
        if kn == "surai":
            c = c * 0.82
        if kn.startswith("sendi_"):
            c = c * 0.86
        warna[ix] = c
    tetap = {"putih": PUTIH, "mata": HITAM, "hidung": umum * 0.3, "mulut": umum * 0.38,
             "paruh": np.array([196.0, 150, 70]), "taring": PUTIH, "lidah": np.array([170.0, 50, 60]),
             "duri": np.array([204.0, 196, 182]), "duri_gelap": umum * 0.55}
    # paruh dan hidung: ambil dari ujung depan foto samping
    bb = np.argwhere(samping[..., 3] > 127)
    ujung = bb[bb[:, 1] >= np.percentile(bb[:, 1], 99.2)]
    if len(ujung) > 8:
        tetap["paruh"] = np.median(samping[ujung[:, 0], ujung[:, 1], :3], axis=0)

    lab = cv2.cvtColor(np.clip(warna, 0, 255).astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB)
    lab = lab.reshape(-1, 3).astype(np.float32) * np.array([0.6, 1.3, 1.3], np.float32)
    K = int(min(10, len(np.unique(lab, axis=0))))
    cv2.setRNGSeed(0)
    _, label, _ = cv2.kmeans(lab, K, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.2),
                             4, cv2.KMEANS_PP_CENTERS)
    label = label.ravel()
    palet = np.array([np.median(warna[label == i], axis=0) if (label == i).any() else umum for i in range(K)])
    palet = 255 * (np.clip(palet, 0, 255) / 255) ** 0.9
    abu = palet.mean(axis=1, keepdims=True)
    palet = abu + 1.15 * (palet - abu)
    for i, kn in enumerate(kunci):
        if kn in tetap:
            label[i] = K + list(tetap).index(kn)
    palet = np.vstack([palet] + [np.asarray(c, float) for c in tetap.values()])
    return np.clip(palet, 0, 255), label


# ---------------------------------------------------------------- model lengkap
def bentuk(tampilan, D, keluarga):
    """Mesh Astra hewan: v, q, palet, label, dan bahan rangka."""
    D = dict(D)
    nama = D.get("rangka") or RANGKA.get(keluarga, "kaki4")
    if D.get("cara") in ("terbang", "sayap_tegak"):
        d = satwa._rapat(tampilan["depan"])
        if D.get("cara") == "sayap_tegak" or d.shape[1] < 1.6 * d.shape[0]:    # sayap terlipat: burung berdiri
            D.update(cara="rangka", rangka="burung_darat")
            nama = "burung_darat"
    perlu_atas = nama in ("burung", "kadal", "kura", "katak", "laba", "pari")
    if perlu_atas and "atas" not in tampilan:
        raise ValueError("Model Astra untuk hewan jenis ini memerlukan foto tampak atas.")
    u = Ukur(tampilan, D)
    m = Model(nama)
    if nama == "burung":
        susun_burung(u, m)
    elif nama == "burung_darat":
        susun_burung_darat(u, m)
    elif nama in ("ikan", "paus"):
        susun_ikan(u, m, nama == "paus")
    elif nama == "belut":
        susun_belut(u, m)
    elif nama == "pari":
        susun_pari(u, m)
    elif nama in ("kadal", "kura", "katak"):
        susun_melata(u, m, nama)
    elif nama == "laba":
        susun_laba(u, m)
    else:
        susun_kaki4(u, m, keluarga == "primata")
    v, q, kunci, idx, bobot = m.hasil()
    geser = np.array([0.0, -v[:, 1].min(), 0.0])
    v, m.pos, m.ujung = v + geser, m.pos + geser, m.ujung + geser
    palet, label = warnai(u, v - geser, q, kunci)
    return dict(v=v, q=q, palet=palet, label=label, idx=idx, bobot=bobot, nama=m.nama, induk=m.induk,
                pos=m.pos, ujung=m.ujung, rantai=m.rantai, rangka=nama, kunci=kunci,
                tampilan=[s for s in ("depan", "belakang", "kiri", "kanan", "atas", "bawah") if s in u.foto])
