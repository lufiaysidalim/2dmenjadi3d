"""Figur Astra hewan: dibentuk langsung mengikuti gambar acuan tiap karakter.

Berbeda dengan astra_hewan.py (diukur dari foto), di sini rangka, sendi, badan, kaki,
wajah, telinga, ekor, panjang-lebar, dan pose diam ditulis per karakter.
Sumbu: x ke samping, y ke atas, z ke depan; lantai di y = 0.

Berkas ini berisi alat pembentuknya; bentuk tiap karakter ada di figur_kaki4.py
dan figur_lain.py.
"""
import numpy as np

import astra
from astra_hewan import _hadapkan

X, Y, Z = np.eye(3)


def rgb(c):
    if isinstance(c, str):
        return np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float)
    return np.asarray(c, float)


def nada(c, f):
    """Warna yang sama, lebih gelap (f < 1) atau lebih terang (f > 1)."""
    return np.clip(rgb(c) * f, 0, 255)


def satuan(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-9)


# ---------------------------------------------------------------- bentuk dasar
def _tabung(cincin):
    """Selubung tertutup dari deretan cincin (m, n, 3)."""
    if cincin.shape[1] % 2:         # penutup quad perlu sisi genap: sisipkan titik di tengah sisi terakhir
        cincin = np.concatenate([cincin, (cincin[:, -1:] + cincin[:, :1]) / 2], 1)
    m, n = cincin.shape[:2]
    v = cincin.reshape(-1, 3)
    q = [[i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k]
         for i in range(m - 1) for k in range(n)]
    q += astra._tutup(0, n, True) + astra._tutup((m - 1) * n, n, False)
    q = np.array(q)
    return v, _hadapkan(v, q)


def _arah(p, i):
    return satuan(p[min(i + 1, len(p) - 1)] - p[max(i - 1, 0)])


def halus(baris, k):
    """Sisipkan cincin di antara cincin (bentuk tidak berubah), agar corak bisa halus."""
    a = np.asarray(baris, float)
    t = np.linspace(0, len(a) - 1, (len(a) - 1) * k + 1)
    return np.stack([np.interp(t, np.arange(len(a)), a[:, j]) for j in range(a.shape[1])], 1)


def loft(seksi, n=12, kotak=0.86):
    """seksi: (x, y, z, rx, atas, bawah). rx setengah lebar; atas/bawah setengah tinggi."""
    s = np.asarray(seksi, float)
    p = s[:, :3]
    total = p[-1] - p[0]
    acuan = Y if abs(total[1]) < 0.75 * np.linalg.norm(total) else Z
    a = 2 * np.pi * (np.arange(n) + 0.5) / n
    co = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** kotak
    si = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** kotak
    cincin = []
    for i in range(len(s)):
        d = _arah(p, i)
        u = satuan(np.cross(acuan, d))
        w = np.cross(d, u)
        cincin.append(p[i] + np.outer(co * s[i, 3], u) + np.outer(si * np.where(si > 0, s[i, 4], s[i, 5]), w))
    return _tabung(np.array(cincin))


def badan(baris, n=14, k=1, kotak=0.84, x=0.0):
    """Badan sepanjang sumbu z. baris: (z, y, rx, atas, bawah)."""
    a = halus(baris, k)
    return loft(np.c_[np.full(len(a), x), a[:, 1], a[:, 0], a[:, 2:]], n, kotak)


def pipih(titik, lebar, tebal, hadap, n=8):
    """Keping bertebal mengikuti garis (telinga, sirip, bulu, sisik)."""
    p = np.asarray(titik, float)
    lebar = np.broadcast_to(np.asarray(lebar, float), (len(p),))
    tebal = np.broadcast_to(np.asarray(tebal, float), (len(p),))
    a = 2 * np.pi * (np.arange(n) + 0.5) / n
    cincin = []
    for i in range(len(p)):
        d = _arah(p, i)
        u = satuan(np.cross(d, hadap))
        w = satuan(np.cross(u, d))
        cincin.append(p[i] + np.outer(np.cos(a) * lebar[i], u) + np.outer(np.sin(a) * tebal[i], w))
    return _tabung(np.array(cincin))


def lembar(atas, bawah, tebal, hadap):
    """Selaput tipis di antara dua garis (sayap membran, sirip, jari berselaput)."""
    a, b = np.asarray(atas, float), np.asarray(bawah, float)
    t = satuan(hadap) * tebal / 2
    return _tabung(np.stack([a + t, b + t, b - t, a - t], 1))


def bola(c, rx, ry=None, rz=None, n=10, lapis=6):
    ry, rz = rx if ry is None else ry, rx if rz is None else rz
    t = np.linspace(-1.32, 1.32, lapis)
    c = np.asarray(c, float)
    seksi = [(c[0], c[1] + ry * np.sin(a), c[2], rx * np.cos(a), rz * np.cos(a), rz * np.cos(a)) for a in t]
    return loft(seksi, n, 1.0)


def batang(titik, jari, n=8, k=1):
    """Batang bulat melalui titik-titik; jari: satu angka atau satu per titik."""
    p = np.asarray(titik, float)
    r = np.broadcast_to(np.asarray(jari, float), (len(p),))
    a = halus(np.c_[p, r], k)
    return loft(np.c_[a, a[:, 3], a[:, 3]], n, 1.0)


def kerucut(a, b, r, n=5):
    return batang([a, b], [r, 0.12 * r], n)


def bagi_muka(v, q, k):
    """Bagi tiap quad menjadi k x k; verteks di tepi dipakai bersama sehingga tetap rapat."""
    if k <= 1:
        return v, q
    titik = list(v)
    tepi = {}

    def sisi(a, b):
        kunci = (a, b) if a < b else (b, a)
        if kunci not in tepi:
            x, y = kunci
            tepi[kunci] = [len(titik) + i for i in range(k - 1)]
            titik.extend(v[x] + (v[y] - v[x]) * (i / k) for i in range(1, k))
        hasil = tepi[kunci]
        return [a] + (hasil if a < b else hasil[::-1]) + [b]

    muka = []
    for a, b, c, d in q.tolist():
        bawah, atas = sisi(a, b), sisi(d, c)
        kiri, kanan = sisi(a, d), sisi(b, c)
        kisi = [bawah]
        for j in range(1, k):
            t = j / k
            baris = [kiri[j]]
            for i in range(1, k):
                baris.append(len(titik))
                titik.append(titik[kiri[j]] + (titik[kanan[j]] - titik[kiri[j]]) * (i / k))
            baris.append(kanan[j])
            kisi.append(baris)
        kisi.append(atas)
        for j in range(k):
            for i in range(k):
                muka.append([kisi[j][i], kisi[j][i + 1], kisi[j + 1][i + 1], kisi[j + 1][i]])
    return np.array(titik), np.array(muka)


def rapatkan(v, q, garis, tetap):
    """Geser verteks sisipan ke batas corak (garis(P) = 0), sehingga tepi corak lurus, bukan bergerigi.

    Verteks asli (nomor < tetap) tidak digeser, jadi bentuk bagian tidak berubah."""
    v = v.copy()
    g = np.asarray(garis(v), float)
    e = np.unique(np.sort(np.stack([q, np.roll(q, -1, axis=1)], -1).reshape(-1, 2), axis=1), axis=0)
    beda = (g[e[:, 0]] < 0) != (g[e[:, 1]] < 0)
    sudah = np.zeros(len(v), bool)
    sudah[:tetap] = True
    asal = v.copy()
    t = np.abs(g[e[:, 0]]) / np.maximum(np.abs(g[e[:, 0]] - g[e[:, 1]]), 1e-12)
    for i in np.flatnonzero(beda)[np.argsort(np.minimum(t[beda], 1 - t[beda]))]:
        a, b = e[i]
        k = a if t[i] < .5 else b
        if not sudah[k]:
            v[k] = asal[a] + (asal[b] - asal[a]) * t[i]
            sudah[k] = True
    return v


def corak(dasar, gelap, garis, lalu=None):
    """Warna corak: gelap di tempat garis(P) < 0. lalu(c, P, N) untuk warna tambahan (perut, dll.)."""
    def f(P, N):
        c = np.tile(rgb(dasar), (len(P), 1))
        c[np.asarray(garis(P)) < 0] = rgb(gelap)
        if lalu is not None:
            lalu(c, P, N)
        return c
    return f


def jalur_loreng(fase, lebar):
    """Medan loreng: negatif di dalam pita selebar lebar (bagian dari satu periode)."""
    return np.abs(np.mod(fase - lebar / 2 + .5, 1.0) - .5) - np.maximum(lebar, 0) / 2 + (np.asarray(lebar) <= 0) * .5


# ---------------------------------------------------------------- corak
def acak(n, biji=7):
    return np.random.default_rng(biji).random(n)


def sepanjang(P, titik):
    """Panjang lintasan titik terdekat pada garis patah, untuk tiap titik P."""
    t = np.asarray(titik, float)
    ruas = np.linalg.norm(np.diff(t, axis=0), axis=1)
    awal = np.r_[0, np.cumsum(ruas)]
    jarak, letak = np.full(len(P), np.inf), np.zeros(len(P))
    for i in range(len(ruas)):
        d = t[i + 1] - t[i]
        a = np.clip((P - t[i]) @ d / max(d @ d, 1e-12), 0, 1)
        r = np.linalg.norm(P - t[i] - np.outer(a, d), axis=1)
        dekat = r < jarak
        jarak[dekat], letak[dekat] = r[dekat], awal[i] + a[dekat] * ruas[i]
    return letak


def campur(dasar, warna, pilih):
    """dasar: fungsi atau warna; muka yang terpilih diberi warna lain."""
    def f(P, N):
        c = dasar(P, N) if callable(dasar) else np.tile(rgb(dasar), (len(P), 1))
        c = np.array(c, float)
        c[pilih(P, N)] = rgb(warna)
        return c
    return f


# ---------------------------------------------------------------- wadah model
class Figur:
    def __init__(self, tengah=(0, 0.6, 0)):
        self.atlas = None                       # gambar tekstur (RGB), bila figur memakai tekstur, bukan palet
        self.nama, self.induk = ["akar"], [-1]
        self.pos = [np.array(tengah, float)]
        self.ujung = [np.array(tengah, float) + [0, 0.1, 0]]
        self.rantai, self._sendi, self._titik = [], {}, {}
        self.v, self.q, self.w, self.warna, self.n = [], [], [], [], 0

    def tulang(self, nama, peran, titik, induk="akar", sisi=0, urut=0, lutut=1):
        """Rantai sendi. titik: posisi tiap sendi lalu ujungnya. induk: "akar" atau "rantai:nomor"."""
        titik = np.asarray(titik, float)
        sendi = []
        for i in range(len(titik) - 1):
            sendi.append(len(self.nama))
            self.nama.append(f"{nama}{i}")
            self.induk.append(sendi[i - 1] if i else self.sendi(induk))
            self.pos.append(titik[i])
            self.ujung.append(titik[i + 1])
        self._sendi[nama], self._titik[nama] = sendi, titik
        self.rantai.append(dict(nama=nama, peran=peran, sisi=sisi, urut=urut, lutut=lutut, sendi=sendi))

    def sendi(self, sebut):
        if sebut == "akar":
            return 0
        nama, _, i = sebut.partition(":")
        s = self._sendi[nama]
        return s[min(int(i or 0), len(s) - 1)]

    def tambah(self, vq, warna, sendi="akar", bagi=1, garis=None):
        """warna: "#rrggbb", (r, g, b), atau fungsi(pusat, normal) -> warna tiap muka.
        sendi: "rantai:nomor" (kaku), ("halus", "rantai"), atau ("z", [(z, sendi), ...]) untuk kulit lentur.
        bagi: tiap muka dibagi bagi x bagi (bentuk dan bidangnya tetap) agar corak bisa dilukis."""
        v, q = bagi_muka(*vq, bagi)
        if garis is not None and bagi > 1:
            v = rapatkan(v, q, garis, len(vq[0]))
        P = v[q].mean(axis=1)
        N = np.cross(v[q[:, 2]] - v[q[:, 0]], v[q[:, 3]] - v[q[:, 1]])
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        if callable(warna):
            c = np.array(warna(P, N), float)
        else:
            c = np.tile(rgb(warna), (len(q), 1))
        w = {}
        if isinstance(sendi, tuple) and sendi[0] == "z":
            letak = [a for a, _ in sendi[1]]
            w = {}
            for i, (_, nama) in enumerate(sendi[1]):
                satu = np.zeros(len(letak))
                satu[i] = 1
                j = self.sendi(nama)
                w[j] = w.get(j, 0) + np.interp(v[:, 2], letak, satu)
        elif isinstance(sendi, tuple):
            w = self._bobot_rantai(v, sendi[1])
        else:
            w = {self.sendi(sendi): np.ones(len(v))}
        self.v.append(v)
        self.q.append(q + self.n)
        self.w.append(w)
        self.warna.append(c)
        self.n += len(v)

    def _bobot_rantai(self, v, nama):
        """Bobot halus menurut letak verteks di sepanjang rantai."""
        t = self._titik[nama]
        ruas = np.linalg.norm(np.diff(t, axis=0), axis=1)
        awal = np.r_[0, np.cumsum(ruas)]
        jarak, letak = np.full(len(v), np.inf), np.zeros(len(v))
        for i in range(len(ruas)):
            d = t[i + 1] - t[i]
            a = (v - t[i]) @ d / max(d @ d, 1e-12)
            lo = -10 if i == 0 else 0
            hi = 10 if i == len(ruas) - 1 else 1
            a = np.clip(a, lo, hi)
            r = np.linalg.norm(v - t[i] - np.outer(a, d), axis=1)
            dekat = r < jarak
            jarak[dekat], letak[dekat] = r[dekat], awal[i] + a[dekat] * ruas[i]
        tengah = (awal[:-1] + awal[1:]) / 2
        hasil = {}
        for i, j in enumerate(self._sendi[nama]):
            satu = np.zeros(len(tengah))
            satu[i] = 1
            hasil[j] = np.interp(letak, tengah, satu)
        return hasil

    def tembus(self, asal, arah, mulai=0):
        """Titik permukaan terjauh dari asal ke suatu arah (untuk menempel mata, corak, dll.)."""
        o, d = np.asarray(asal, float), satuan(arah)
        jauh = 0.0
        for v, q in zip(self.v[mulai:], self.q[mulai:]):
            lokal = q - (q.min() if len(q) else 0)
            for tri in (lokal[:, [0, 1, 2]], lokal[:, [0, 2, 3]]):
                a, b, c = v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]]
                e1, e2 = b - a, c - a
                h = np.cross(d, e2)
                det = np.einsum("ij,ij->i", e1, h)
                ok = np.abs(det) > 1e-10
                inv = np.divide(1.0, det, out=np.zeros_like(det), where=ok)
                s = o - a
                u = np.einsum("ij,ij->i", s, h) * inv
                r = np.cross(s, e1)
                w = r @ d * inv
                t = np.einsum("ij,ij->i", e2, r) * inv
                kena = ok & (u >= -1e-6) & (w >= -1e-6) & (u + w <= 1 + 1e-6) & (t > 0)
                if kena.any():
                    jauh = max(jauh, float(t[kena].max()))
        return o + d * jauh

    def mata(self, asal, arah, r, sendi, warna="#141110", kilau="#f2eee6", mulai=0):
        """Sepasang mata manik yang menempel di permukaan kepala."""
        for s in (-1, 1):
            d = np.array([s * arah[0], arah[1], arah[2]], float)
            p = self.tembus(asal, d, mulai) - satuan(d) * r * 0.35
            self.tambah(bola(p, r, r * 1.04, r, n=10, lapis=7), warna, sendi)
            if kilau:
                k = p + satuan(d + np.array([-s * 0.15, 0.45, 0.35])) * r * 0.92
                self.tambah(bola(k, r * 0.2, n=6, lapis=4), kilau, sendi)

    def hasil(self):
        v, q, warna = np.vstack(self.v), np.vstack(self.q), np.vstack(self.warna)
        J = len(self.nama)
        w = np.zeros((len(v), J))
        awal = 0
        for bagian, satu in zip(self.w, self.v):
            for j, b in bagian.items():
                w[awal: awal + len(satu), j] = b
            awal += len(satu)
        k = min(4, J)
        idx = np.argsort(-w, axis=1)[:, :k]
        bobot = np.take_along_axis(w, idx, 1)
        bobot /= bobot.sum(1, keepdims=True)
        idx = np.pad(idx, ((0, 0), (0, 4 - k)))
        bobot = np.pad(bobot, ((0, 0), (0, 4 - k)))
        geser = np.array([0.0, -v[:, 1].min(), 0.0])
        for langkah in (3, 6, 10, 16, 24, 40):                     # palet paling banyak 64 warna
            bulat = np.clip(np.round(warna / langkah) * langkah, 0, 255)
            palet, label = np.unique(bulat, axis=0, return_inverse=True)
            if len(palet) <= 64:
                break
        return dict(v=v + geser, q=q, palet=palet, label=np.ravel(label), idx=idx, bobot=bobot,
                    nama=self.nama, induk=self.induk, pos=np.array(self.pos) + geser,
                    ujung=np.array(self.ujung) + geser, rantai=self.rantai)


def uv_petak(n, T):
    """Tekstur satu petak per bidang: uv keempat sudut bidang ke-i (petak disusun baris demi baris)."""
    kisi = int(np.ceil(np.sqrt(n)))
    s = T // kisi
    i = np.arange(n)
    pojok = np.array([[1.0, 1.0], [s - 1.0, 1.0], [s - 1.0, s - 1.0], [1.0, s - 1.0]])
    awal = np.stack([i % kisi, i // kisi], 1) * s
    return (awal[:, None, :] + pojok[None]) / T


# ---------------------------------------------------------------- daftar
def _pembentuk():
    import figur_kaki4
    import figur_lain
    import figur_orang
    return {**figur_kaki4.BENTUK, **figur_lain.BENTUK, **figur_orang.BENTUK}


def ada(kode):
    return kode in _pembentuk()


def _ke_rangka_orang(b):
    """Sendi figur (akar + rangka.SENDI berurutan) -> rangka humanoid dan titik P untuk pose.py."""
    import rangka
    pos, ujung = b["pos"][1:], b["ujung"][1:]
    assert len(pos) == len(rangka.SENDI)
    P = {n: pos[i] for i, n in enumerate(rangka.SENDI)}
    for n in rangka.TITIK[len(rangka.SENDI):]:
        induk = next(j for j, u in rangka.UJUNG.items() if u == n)
        P[n] = ujung[rangka.SENDI.index(induk)]
    b["idx"] = np.where(b["bobot"] > 0, b["idx"] - 1, 0).astype(np.uint8)
    b["P"] = P


def bentuk(acuan):
    """Model lengkap satu karakter dari database: mesh, warna, rangka, dan daftar gerakan."""
    f, keluarga, gerakan = _pembentuk()[acuan["kode"]](acuan["warna"])
    b = f.hasil()
    if f.atlas is not None:
        b.update(atlas=f.atlas, uv=uv_petak(len(b["q"]), f.atlas.shape[0]))
    if keluarga == "humanoid":
        _ke_rangka_orang(b)
    b.update(keluarga=keluarga, gerakan=list(gerakan), rangka=keluarga, tampilan=[])
    return b
