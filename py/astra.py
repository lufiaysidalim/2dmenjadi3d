"""Astra Minimalist: tokoh polos bersendi bola, simetris, warna rata.

Tubuh tidak ditiup dari siluet, tetapi disusun dari bentuk dasar (batang lonjong, bola sendi, telapak)
yang ukurannya diukur pada foto depan dan samping. Sisa siluet di luar tubuh (sayap, telinga, pedang,
perisai, jubah) menjadi lempeng tipis tersendiri. Tiap bagian hanya ikut satu tulang, jadi gerakan
tidak pernah menarik bagian lain."""
import functools

import cv2
import numpy as np

import lengan
import mesher
import rangka

N = 14                        # jumlah sisi tiap cincin


class Kumpul:
    """Penampung quad. Tiap muka membawa bagian warna, tiap verteks membawa bobot tulang."""

    def __init__(self):
        self.v, self.q, self.kunci, self.w = [], [], [], []
        self.n = 0

    def tambah(self, v, q, kunci, tulang):
        """tulang: nama sendi, atau larik bobot (n_verteks, jumlah_sendi)."""
        v = np.asarray(v, float)
        if isinstance(tulang, str):
            w = np.zeros((len(v), len(rangka.SENDI)))
            w[:, rangka.SENDI.index(tulang)] = 1
        else:
            w = tulang
        self.v.append(v)
        self.w.append(w)
        self.q.append(np.asarray(q, int) + self.n)
        self.kunci += list(kunci) if isinstance(kunci, list) else [kunci] * len(q)
        self.n += len(v)

    def hasil(self):
        return np.vstack(self.v), np.vstack(self.q), self.kunci, np.vstack(self.w)


def _tutup(awal, n, balik):
    """Penutup cincin bersisi genap dengan quad."""
    q = [[awal, awal + 2 * k + 1, awal + 2 * k + 2, awal + 2 * k + 3] for k in range((n - 2) // 2)]
    return [a[::-1] for a in q] if balik else q


def tabung(pusat, jari_x, jari_z, sumbu=None, n=N):
    """Batang dari cincin lonjong. pusat: (m, 3). Hasil: v, quad, nomor cincin tiap quad."""
    pusat = np.asarray(pusat, float)
    m = len(pusat)
    a = 2 * np.pi * (np.arange(n) + 0.5) / n
    v, sumbu = [], None if sumbu is None else np.asarray(sumbu, float)
    for i in range(m):
        d = sumbu if sumbu is not None else pusat[min(i + 1, m - 1)] - pusat[max(i - 1, 0)]
        d = d / max(np.linalg.norm(d), 1e-9)
        if d[1] < 0:
            d = -d
        u = np.cross(d, [0, 0, 1.0])
        u /= max(np.linalg.norm(u), 1e-9)                      # ke arah +x
        w = np.cross(u, d)                                     # ke arah +z
        v.append(pusat[i] + np.outer(np.cos(a) * jari_x[i], u) + np.outer(np.sin(a) * jari_z[i], w))
    v = np.vstack(v)
    q, cincin = [], []
    naik = pusat[-1][1] >= pusat[0][1]
    for i in range(m - 1):
        for k in range(n):
            muka = [i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k]
            q.append(muka)
            cincin.append(i)
    bawah, atas = _tutup(0, n, True), _tutup((m - 1) * n, n, False)
    q += bawah + atas
    cincin += [0] * len(bawah) + [m - 2] * len(atas)
    q = np.array(q)
    # arah muka harus keluar (volume bertanda positif)
    p = v[q]
    isi = np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])) + \
        np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 2], p[:, 3]))
    if isi.sum() < 0:
        q = q[:, ::-1]
    return v, q, cincin


def bola(c, rx, ry=None, rz=None, n=N, lapis=7):
    ry, rz = rx if ry is None else ry, rx if rz is None else rz
    t = np.linspace(-1.35, 1.35, lapis)
    pusat = np.c_[np.full(lapis, c[0]), c[1] + ry * np.sin(t), np.full(lapis, c[2])]
    return tabung(pusat, rx * np.cos(t), rz * np.cos(t), sumbu=(0, 1, 0), n=n)


def anggota(a, b, ra, rm, rb, n=N):
    """Lengan atas, betis, dan sejenisnya: batang meruncing dengan sedikit gembung otot."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.array([0.0, 0.08, 0.34, 0.66, 0.92, 1.0])
    r = np.array([0.7 * ra, ra, rm, (rm + rb) / 2, rb, 0.7 * rb])
    return tabung(a + np.outer(t, b - a), r, r, sumbu=b - a, n=n)


# ---------------------------------------------------------------- pengukuran
def _rentang(baris):
    tepi = np.flatnonzero(np.diff(np.r_[0, baris.astype(np.int8), 0]))
    return tepi.reshape(-1, 2).tolist()


class Ukur:
    def __init__(self, rapi, titik):
        foto = rapi["depan"]
        m = foto[..., 3] > 127
        ys, xs = np.nonzero(m)
        self.foto, self.m = foto, m
        self.y0, self.y1 = int(ys.min()), int(ys.max())
        self.H = H = self.y1 - self.y0 + 1
        pita = (ys > self.y0 + 0.05 * H) & (ys < self.y0 + 0.3 * H)
        self.cx = float(np.median(xs[pita]))
        self.samping = None
        for nama in ("kiri", "kanan"):
            if nama in rapi:
                s = rapi[nama][..., 3] > 127
                b = np.flatnonzero(s.any(1))
                if len(b):
                    s = s[b[0]:b[-1] + 1]
                    skala = H / s.shape[0]
                    s = cv2.resize(s.astype(np.uint8), (max(1, round(s.shape[1] * skala)), H),
                                   interpolation=cv2.INTER_NEAREST) > 0
                    self.samping, self.arah_samping = s, 1 if nama == "kanan" else -1
                    break
        self.pisah = lengan.pisahkan(foto, titik)
        if not isinstance(self.pisah, tuple):
            self.pisah = None
        self.badan = self.m if self.pisah is None else self.pisah[0]

    def baris(self, f):
        """Nomor baris pada ketinggian f (0 = ubun-ubun, 1 = telapak)."""
        return int(np.clip(self.y0 + f * self.H, 0, self.m.shape[0] - 1))

    def tengah(self, f, m=None):
        """Lebar potongan yang memuat sumbu tubuh."""
        r = [(a, b) for a, b in _rentang((self.badan if m is None else m)[self.baris(f)])
             if a - 2 <= self.cx < b + 2]
        return None if not r else r[0][1] - r[0][0]

    def lebar_samping(self, f, lo, hi):
        if self.samping is None:
            return (lo + hi) / 2 * self.H
        i = int(np.clip(f * self.H, 0, self.H - 1))
        r = _rentang(self.samping[i])
        w = max((b - a for a, b in r), default=0)
        return float(np.clip(w, lo * self.H, hi * self.H))


def ukur_tubuh(u):
    """Ukuran utama dalam piksel; y diukur ke atas dari telapak."""
    H, m = u.H, u.m
    # leher: baris tersempit antara kepala dan bahu
    calon = [(u.tengah(f, m) or 1e9, f) for f in np.linspace(0.11, 0.27, 33)]
    f_leher = min(calon)[1]
    # selangkangan: baris pertama di bawah perut tempat sumbu tubuh menjadi latar
    f_kaki = 0.53
    for f in np.linspace(0.42, 0.76, 120):
        r = _rentang(m[u.baris(f)])
        if not any(a <= u.cx < b for a, b in r) and r:
            f_kaki = f
            break
    f_kaki = float(np.clip(f_kaki - 0.035, 0.46, 0.62))     # pangkal paha sedikit di atas celah
    lebar_kepala = np.percentile([u.tengah(f, m) or 0 for f in np.linspace(0.35 * f_leher, 0.8 * f_leher, 9)], 50)
    rk = float(np.clip(lebar_kepala / 2, 0.055 * H, 0.45 * f_leher * H))
    f_bahu = f_leher + 0.045
    poros = slice(max(int(u.cx - 0.3 * rk), 0), int(u.cx + 0.3 * rk) + 1)
    isi = np.flatnonzero(m[u.y0:, poros].any(1))
    f_ubun = float(np.clip(isi[0] / H if len(isi) else 0.0, 0.0, 0.45 * f_leher))

    def batas(f, lo, hi):
        w = u.tengah(f)
        return (lo + hi) / 2 * H if not w else float(np.clip(w / 2, lo * H, hi * H))

    dada = batas(f_bahu + 0.07, 0.085, 0.135)
    pinggang = float(np.clip(batas(f_bahu + 0.2, 0.055, 0.12), 0.7 * dada, 1.0 * dada))
    pinggul = float(np.clip(batas(f_kaki - 0.04, 0.07, 0.13), 0.85 * dada, 1.12 * dada))
    bahu = float(np.clip(batas(f_bahu + 0.025, 0.09, 0.15), 1.02 * dada, 1.12 * dada))
    leher = float(np.clip((u.tengah(f_leher, m) or rk) / 2, 0.36 * rk, 0.62 * rk))
    tebal = lambda f, lo, hi: u.lebar_samping(f, 2 * lo, 2 * hi) / 2
    return dict(H=H, f_ubun=f_ubun, f_leher=f_leher, f_bahu=f_bahu, f_kaki=f_kaki, rk=rk, leher=leher,
                bahu=bahu, dada=dada, pinggang=pinggang, pinggul=pinggul,
                t_dada=min(tebal(f_bahu + 0.09, 0.055, 0.095), 0.8 * dada),
                t_pinggang=min(tebal(f_bahu + 0.21, 0.045, 0.085), 0.8 * pinggang),
                t_pinggul=min(tebal(f_kaki - 0.04, 0.052, 0.092), 0.8 * pinggul),
                t_kepala=float(np.clip(u.lebar_samping(f_ubun + 0.5 * (f_leher - f_ubun), 0.09, 0.2) / 2, 0.85 * rk, 1.2 * rk)))


def ukur_lengan(u, d):
    """Sendi lengan sisi +x (dicerminkan untuk -x) dan jari-jarinya, dalam (dx dari sumbu, y)."""
    H = d["H"]
    y = lambda f: (1 - f) * H
    x_bahu = d["bahu"] + 0.012 * H
    ya = y(d["f_bahu"] + 0.02)
    sendi = [(x_bahu, ya), (x_bahu + 0.045 * H, ya - 0.165 * H), (x_bahu + 0.08 * H, ya - 0.31 * H),
             (x_bahu + 0.095 * H, ya - 0.4 * H)]
    r = [0.03 * H, 0.023 * H, 0.018 * H]
    if u.pisah is not None:
        _, daerah, s = u.pisah
        h_, w_ = u.m.shape
        ukur = []
        for nama in ("bahu", "siku", "tangan", "ujung_tangan"):
            dx, yy = [], []
            for huruf, tanda in (("A", -1), ("B", 1)):
                px, py = s[nama + huruf]
                dx.append(tanda * (px * w_ - u.cx))
                yy.append(u.y1 - py * h_)
            ukur.append((float(np.mean(dx)), float(np.mean(yy))))
        if ukur[2][0] > d["pinggang"] and ukur[3][1] < ukur[0][1] - 0.2 * H:
            ukur[0] = (x_bahu, min(ukur[0][1], y(d["f_bahu"])))
            sendi = ukur
            lebar = []
            for nama, f in (("siku", -0.5), ("siku", 0.45)):
                nilai = []
                for huruf, a in zip("AB", daerah):
                    px, py = s[nama + huruf]
                    qx, qy = s[("bahu" if f < 0 else "tangan") + huruf]
                    baris = int(np.clip((py + abs(f) * (qy - py)) * h_, 0, h_ - 1))
                    r_ = _rentang(a[baris])
                    if r_:
                        nilai.append(max(b - c for c, b in r_) / 2)
                lebar.append(np.mean(nilai) if nilai else 0.025 * H)
            r = [float(np.clip(lebar[0], 0.022 * H, 0.048 * H)), float(np.clip(lebar[1], 0.017 * H, 0.038 * H))]
            r.append(0.8 * r[1])
    return sendi, r


def ukur_kaki(u, d):
    H = d["H"]
    y = lambda f: (1 - f) * H
    f_lutut = d["f_kaki"] + 0.5 * (0.945 - d["f_kaki"])

    def di(f, cadangan_x, cadangan_r):
        dx, lebar = [], []
        r = _rentang(u.badan[u.baris(f)])
        for tanda in (-1, 1):
            sisi = [(a, b) for a, b in r if ((a + b) / 2 - u.cx) * tanda > 0.01 * H and b - a < 0.16 * H
                    and abs((a + b) / 2 - u.cx) < 0.2 * H]
            if sisi:
                a, b = min(sisi, key=lambda s: abs((s[0] + s[1]) / 2 - u.cx))
                dx.append(tanda * ((a + b) / 2 - u.cx))
                lebar.append(b - a)
        return (float(np.mean(dx)) if dx else cadangan_x,
                float(np.mean(lebar)) / 2 if lebar else cadangan_r)

    x_paha = 0.52 * d["pinggul"]
    x_lutut, r_lutut = di(f_lutut, x_paha * 1.1, 0.03 * H)
    x_kaki, r_kaki = di(0.9, x_lutut * 1.08, 0.023 * H)
    _, r_paha = di(d["f_kaki"] + 0.09, x_paha, 0.048 * H)
    r_paha = float(np.clip(r_paha, 0.035 * H, 0.95 * x_paha))
    r_lutut = float(np.clip(r_lutut, 0.022 * H, 0.75 * r_paha))
    r_kaki = float(np.clip(r_kaki, 0.016 * H, 0.85 * r_lutut))
    x_lutut = float(np.clip(x_lutut, 0.8 * x_paha, 0.17 * H))
    x_kaki = float(np.clip(x_kaki, 0.9 * x_lutut - 0.01 * H, x_lutut + 0.07 * H))
    lebar_tapak = di(0.975, x_kaki, 1.3 * r_kaki)[1]
    return dict(paha=(x_paha, y(d["f_kaki"])), lutut=(x_lutut, y(f_lutut)), kaki=(x_kaki, 0.065 * H),
                r_paha=r_paha, r_lutut=r_lutut, r_kaki=r_kaki,
                tapak=float(np.clip(lebar_tapak, 1.15 * r_kaki, 0.055 * H)),
                panjang_tapak=u.lebar_samping(0.98, 0.1, 0.17))


# ---------------------------------------------------------------- tubuh
# bentuk kepala Astra: (tinggi -1 dagu .. 1 ubun, setengah lebar, batas depan, batas belakang)
PROFIL_KEPALA = np.array([
    (-1.00, 0.14, 0.60, -0.42), (-0.90, 0.34, 0.80, -0.18), (-0.70, 0.62, 0.90, 0.22), (-0.45, 0.85, 0.94, 0.60),
    (-0.15, 0.97, 0.94, 0.90), (0.20, 1.00, 0.97, 1.05), (0.55, 0.96, 0.92, 1.02), (0.80, 0.80, 0.74, 0.84),
    (0.94, 0.52, 0.46, 0.56), (1.00, 0.14, 0.10, 0.12)])


def proporsi(d, makhluk=False):
    """Ukuran dari foto dibatasi ke proporsi boneka Astra: bahu tegas, pinggang ramping, leher jelas."""
    d, H = dict(d), d["H"]
    besar = 1.4 if makhluk else 1.0                        # makhluk kekar tetap lebih lebar
    d["dada"] = min(d["dada"], 0.084 * H * besar)
    d["bahu"] = float(np.clip(d["bahu"], 1.05 * d["dada"], 1.22 * d["dada"]))
    d["pinggang"] = min(d["pinggang"], 0.61 * d["dada"])
    d["pinggul"] = float(np.clip(d["pinggul"], 1.38 * d["pinggang"], 1.62 * d["pinggang"]))
    d["t_dada"] = min(d["t_dada"], 0.78 * d["dada"])
    d["t_pinggang"] = min(d["t_pinggang"], 0.8 * d["pinggang"])
    d["t_pinggul"] = min(d["t_pinggul"], 0.75 * d["pinggul"])
    return d


def ukur_kepala(u, d):
    """Ukuran kepala dari siluet bila ada lekuk leher yang jelas: (f dagu, setengah lebar/H). Selain itu None."""
    H, fu, fl = d["H"], float(d["f_ubun"]), float(d["f_leher"])
    fs = np.arange(fu + 0.01, fl + 0.036, 0.004)
    lebar = np.array([(u.tengah(f, u.m) or 0) / H for f in fs])
    atas = fs <= fl - 0.02
    if atas.sum() < 4:
        return None
    i = int(np.argmax(np.where(atas, lebar, 0)))
    leher = float(lebar[i:].min()) if lebar[i:].min() > 0 else float(lebar[i])
    if lebar[i] <= 0 or leher > 0.78 * lebar[i]:           # kepala menyatu dengan bahu (rambut / tudung)
        return None
    batas = leher + 0.35 * (lebar[i] - leher)
    sempit = np.flatnonzero(lebar[i:] < batas)
    if not len(sempit):
        return None
    dagu = float(fs[i + sempit[0]])
    return (dagu, float(lebar[i]) / 2) if dagu - fu >= 0.09 else None


def cari_mata_besar(u, d, dagu, setengah):
    """Sepasang bidang gelap besar di wajah (mata alien dan sejenisnya).
    Hasil: daftar titik tepi (x / setengah lebar kepala, s = -1 dagu .. 1 ubun), atau None."""
    H, fu = d["H"], float(d["f_ubun"])
    ya, yb = u.baris(fu), u.baris(dagu)
    w = setengah * H
    xa, xb = max(int(u.cx - w), 0), min(int(u.cx + w) + 1, u.m.shape[1])
    if yb - ya < 20 or xb - xa < 16:
        return None
    abu = cv2.cvtColor(u.foto[ya:yb, xa:xb, :3], cv2.COLOR_RGB2GRAY)
    m = u.m[ya:yb, xa:xb]
    gelap = ((abu < 0.45 * np.median(abu[m])) & m).astype(np.uint8)
    gelap = cv2.morphologyEx(gelap, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    dalam = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    n, label, st, pusat = cv2.connectedComponentsWithStats(gelap)
    calon = {}
    h_, w_ = m.shape
    for i in range(1, n):
        x_, y_, lb, tg, luas = st[i]
        if luas < 0.018 * h_ * w_ or lb > 0.55 * w_ or not 0.3 * h_ < pusat[i][1] < 0.82 * h_:
            continue
        if (~dalam[label == i]).mean() > 0.15:             # menempel tepi: rambut atau tudung
            continue
        sisi = int(pusat[i][0] + xa > u.cx)
        if sisi not in calon or luas > st[calon[sisi], cv2.CC_STAT_AREA]:
            calon[sisi] = i
    if len(calon) < 2 or abs(pusat[calon[0]][1] - pusat[calon[1]][1]) > 0.1 * h_:
        return None
    if any(st[i, cv2.CC_STAT_WIDTH] < 0.7 * st[i, cv2.CC_STAT_HEIGHT] for i in calon.values()):
        return None
    hasil = []
    for sisi in (0, 1):
        c, _ = cv2.findContours((label == calon[sisi]).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        p = max(c, key=cv2.contourArea)[:, 0].astype(float)
        p = p[np.linspace(0, len(p) - 1, 13).astype(int)[:-1]]
        hasil.append(np.c_[(p[:, 0] + xa - u.cx) / w, 1 - 2 * (p[:, 1]) / max(yb - ya, 1)])
    return hasil


def cari_senjata(u, d, daftar):
    """Benda panjang serong yang sumbunya melintang di depan dada: senjata yang dipegang dua tangan."""
    H = d["H"]
    y = lambda f: (1 - f) * H
    for n, (mask, jenis, _) in enumerate(daftar):
        if jenis != "benda":
            continue
        ys, xs = np.nonzero(mask)
        p = np.c_[xs - u.cx, u.y1 - ys]
        nilai, arah = np.linalg.eigh(np.cov(p.T))
        if nilai[1] < 6.0 * max(nilai[0], 1e-6):           # tidak memanjang
            continue
        a = arah[:, 1]
        sudut = np.degrees(np.arctan2(abs(a[1]), abs(a[0])))
        tengah = p.mean(0)
        t = (p - tengah) @ a
        ujung = [tengah + t.min() * a, tengah + t.max() * a]
        moncong, dalam = sorted(ujung, key=lambda q: -abs(q[0]))
        if not 15 <= sudut <= 62 or dalam[1] <= moncong[1] or abs(moncong[0]) < 0.12 * H:
            continue
        r = (dalam - moncong) / max(np.linalg.norm(dalam - moncong), 1e-6)
        sisi = np.sign(moncong[0])
        pangkal = moncong + r * (abs(moncong[0] + sisi * 0.17 * H) / max(abs(r[0]), 1e-6))
        silang = moncong + r * (abs(moncong[0]) / max(abs(r[0]), 1e-6))
        if not y(d["f_kaki"] - 0.02) < silang[1] < y(d["f_bahu"] + 0.06):
            continue
        warna = np.median(u.foto[ys, xs, :3], axis=0)
        return dict(n=n, moncong=moncong, pangkal=pangkal, sisi=1 if sisi > 0 else -1, warna=warna)
    return None


def _pegangan(senjata, d, sendi):
    """Letak siku, pergelangan, dan ujung tangan kedua lengan yang memegang senjata (z ke depan)."""
    H = d["H"]
    y = lambda f: (1 - f) * H
    a, b = senjata["moncong"], senjata["pangkal"]
    z = 1.25 * d["t_dada"] + 0.022 * H
    senjata["z"] = z
    hasil = {}
    for s, tanda in (("A", -1), ("B", 1)):
        depan = tanda == senjata["sisi"]                   # tangan penopang di sisi moncong
        pos = a + (b - a) * (0.44 if depan else 0.70)
        pegang = np.array([pos[0], pos[1] - 0.012 * H, z])
        x_bahu, y_bahu = sendi[0]
        siku = np.array([tanda * (x_bahu + 0.035 * H), y_bahu - (0.17 if depan else 0.15) * H, 0.035 * H])
        ke = pegang - siku
        ke /= np.linalg.norm(ke)
        hasil[s] = (siku, pegang - ke * 0.035 * H, pegang + ke * 0.045 * H)
    return hasil


def telinga_runcing(k, u, d, P, mask):
    """Telinga tegak: alas di sisi atas kepala, ujung di titik terjauh potongan telinga pada foto."""
    ys, xs = np.nonzero(mask)
    p = np.c_[xs - u.cx, u.y1 - ys]
    pusat = (np.asarray(P["kepala"]) + np.asarray(P["kepala_atas"]))[:2] / 2
    ry = (P["kepala_atas"][1] - P["kepala"][1]) / 2
    sisi = 1.0 if p[:, 0].mean() > 0 else -1.0
    skor = (p[:, 1] - pusat[1]) + 0.2 * sisi * p[:, 0]
    ujung = p[skor >= np.percentile(skor, 99)].mean(0)
    rk = min(d["rk"], 0.8 * ry)
    bawah = pusat + (sisi * 0.95 * rk, 0.05 * ry)
    atas = pusat + (sisi * 0.3 * rk, 0.72 * ry)
    tengah = (bawah + atas) / 2
    ujung = tengah + (ujung - tengah) * min(1.0, 2.2 * ry / max(np.linalg.norm(ujung - tengah), 1e-6))
    ujung = tengah + (ujung - tengah) * (1.0, 1.0)
    ujung[0] = sisi * min(abs(ujung[0]), 1.45 * rk)          # tegak, tidak merebah ke samping
    ujung[1] = max(ujung[1], pusat[1] + 1.55 * ry)
    luar = bawah + 0.55 * (ujung - bawah) + (sisi * 0.28 * rk, -0.05 * ry)
    dalam = atas + 0.55 * (ujung - atas) + (-sisi * 0.1 * rk, 0.05 * ry)
    garis = np.array([bawah, luar, ujung, dalam, atas, tengah])
    tebal = 0.17 * rk
    v = np.vstack([np.c_[garis, np.full(6, -0.5 * tebal)], np.c_[garis, np.full(6, 0.5 * tebal)]])
    q = [[i, (i + 1) % 6, (i + 1) % 6 + 6, i + 6] for i in range(6)] + _tutup(0, 6, True) + _tutup(6, 6, False)
    q = np.array(q)
    pp = v[q] - v.mean(0)
    if (np.einsum("ij,ij->i", pp[:, 0], np.cross(pp[:, 1], pp[:, 2]))
            + np.einsum("ij,ij->i", pp[:, 0], np.cross(pp[:, 2], pp[:, 3]))).sum() < 0:
        q = q[:, ::-1]
    k.tambah(v, q, "telinga", "kepala")


def bangun_senjata(k, d, senjata):
    """Senapan sederhana: laras, badan, popor, teropong, dan magasin."""
    H = d["H"]
    a = np.r_[senjata["moncong"], senjata["z"]]
    b = np.r_[senjata["pangkal"], senjata["z"]]
    r = (b - a) / np.linalg.norm(b - a)
    tegak = np.array([-r[1], r[0], 0.0])
    if tegak[1] < 0:
        tegak = -tegak
    L = np.linalg.norm(b - a)
    titik = lambda t, naik=0.0: a + r * t * L + tegak * naik * H

    def batang(t, jari, naik=0.0, n=8):
        v, q, _ = tabung([titik(t_, naik) for t_ in t], [j * H for j in jari], [j * H for j in jari],
                         sumbu=r, n=n)
        k.tambah(v, q, "senjata", "dada")

    batang((0.0, 0.13), (0.013, 0.013))                    # peredam
    batang((0.12, 0.42), (0.007, 0.007))                   # laras
    batang((0.40, 0.50, 0.74), (0.015, 0.019, 0.021))      # pelindung tangan dan badan
    batang((0.73, 0.82, 1.0), (0.014, 0.019, 0.028), -0.004, 6)      # popor
    batang((0.50, 0.53, 0.66, 0.70), (0.008, 0.012, 0.012, 0.014), 0.038)      # teropong
    for t in (0.55, 0.64):                                 # dudukan teropong
        v, q, _ = tabung([titik(t, 0.01), titik(t, 0.033)], [0.006 * H] * 2, [0.006 * H] * 2, sumbu=tegak, n=6)
        k.tambah(v, q, "senjata", "dada")
    v, q, _ = tabung([titik(0.64, -0.052), titik(0.62, -0.012)], [0.012 * H] * 2, [0.009 * H] * 2, n=6)
    k.tambah(v, q, "senjata", "dada")                      # magasin


def susun_tubuh(u, d, ada_telinga=True, rambut=True, makhluk=False, sabuk=None, rok=None, panjang=None, kepala=None, mata_besar=None, senjata=None, tudung=False):
    """Semua bagian tubuh, simetris terhadap bidang x = 0. Hasil: Kumpul, titik rangka (px)."""
    d = proporsi(d, makhluk)
    if kepala is not None:                                  # leher tetap terlihat di bawah dagu yang terukur
        d["f_leher"] = max(d["f_leher"], kepala[0] + 0.024)
    H, k = d["H"], Kumpul()
    y = lambda f: (1 - f) * H
    P = {}

    # batang tubuh: satu selubung, bobot tulang belakang berganti halus menurut tinggi
    f_b, f_k = d["f_bahu"], d["f_kaki"]
    perut = f_b + 0.55 * (f_k - f_b)
    simpul = [(f_k + 0.025, 0.55 * d["pinggul"], 0.75 * d["t_pinggul"]),
              (f_k - 0.005, 0.93 * d["pinggul"], d["t_pinggul"]),
              (f_k - 0.045, d["pinggul"], d["t_pinggul"]),
              (perut + 0.015, d["pinggang"], d["t_pinggang"]),
              (perut - 0.022, 1.02 * d["pinggang"], 1.02 * d["t_pinggang"]),
              (f_b + 0.125, 0.82 * d["dada"], 0.86 * d["t_dada"]),
              (f_b + 0.082, d["dada"], 1.04 * d["t_dada"]),
              (f_b + 0.032, 0.99 * d["bahu"], 0.82 * d["t_dada"]),
              (min(f_b + 0.006, max(d["f_leher"] + 0.016, f_b - 0.028)), 0.92 * d["bahu"], 0.66 * d["t_dada"]),
              (d["f_leher"] - 0.004, 1.5 * d["leher_n"], 1.35 * d["leher_n"])]
    fs = np.array([s[0] for s in simpul])
    halus_f = np.concatenate([np.linspace(a, b, max(2, int(round(abs(a - b) / 0.022)) + 1))[:-1]
                              for a, b in zip(fs[:-1], fs[1:])] + [fs[-1:]])
    rx = np.interp(-halus_f, -fs, [s[1] for s in simpul])
    rz = np.interp(-halus_f, -fs, [s[2] for s in simpul])
    pusat = np.c_[np.zeros(len(halus_f)), y(halus_f), np.zeros(len(halus_f))]
    v, q, cincin = tabung(pusat, rx, rz, sumbu=(0, 1, 0), n=10)
    y_pinggul, y_perut, y_dada = y(f_k - 0.06), y(perut), y(f_b + 0.1)
    w = np.zeros((len(v), len(rangka.SENDI)))
    naik1 = np.clip((v[:, 1] - y_perut + 0.04 * H) / (0.08 * H), 0, 1)
    naik2 = np.clip((v[:, 1] - y_dada + 0.04 * H) / (0.08 * H), 0, 1)
    w[:, rangka.SENDI.index("pinggul")] = 1 - naik1
    w[:, rangka.SENDI.index("perut")] = naik1 * (1 - naik2)
    w[:, rangka.SENDI.index("dada")] = naik1 * naik2
    k.tambah(v, q, [("badan", i) for i in cincin], w)
    if sabuk is None and rok is not None and rok[0] < 0.8:
        sabuk = perut + 0.012
    if sabuk is not None:
        sabuk = float(np.clip(sabuk, perut - 0.01, f_k - 0.04))
        fp = [sabuk + 0.014, sabuk - 0.018]
        v, q, _ = tabung([(0, y(f_), 0) for f_ in fp], [1.08 * np.interp(-f_, -halus_f, rx) for f_ in fp],
                         [1.09 * np.interp(-f_, -halus_f, rz) for f_ in fp], sumbu=(0, 1, 0), n=10)
        k.tambah(v, q, "sabuk", "perut")
    if rok is not None and rok[0] < 0.8:     # rok pendek: pelat-pelat terpisah seperti baju zirah
        f_ujung, lebar = rok
        f_ujung = min(f_ujung, f_k + 0.15)
        atas_f = perut + 0.012
        lebar = float(np.clip(lebar, 1.25 * d["pinggul"], 1.6 * d["pinggul"]))
        tebal = 0.007 * H
        for a0, a1, tambah, turun in ((-25, 25, 1.14, 0.05), (27, 96, 1.0, 0.0), (101, 177, 1.02, 0.01),
                                      (-96, -27, 1.0, 0.0), (-177, -101, 1.02, 0.01)):
            fs_ = np.linspace(atas_f, f_ujung + turun, 5)
            t_ = (fs_ - atas_f) / (fs_[-1] - atas_f)
            rx_ = np.interp(t_, [0, 0.35, 1], [1.1 * d["pinggang"], 1.12 * d["pinggul"], lebar]) * tambah
            rz_ = np.interp(t_, [0, 0.35, 1], [1.12 * d["t_pinggang"], 1.18 * d["t_pinggul"],
                                               1.45 * d["t_pinggul"]]) * tambah
            sudut = np.radians(np.linspace(a0, a1, 4))
            v, n_ = [], len(sudut)
            for f_, a_, b_ in zip(fs_, rx_, rz_):
                luar = np.c_[a_ * np.sin(sudut), np.full(n_, y(f_)), b_ * np.cos(sudut)]
                dalam = np.c_[(a_ - tebal) * np.sin(sudut), np.full(n_, y(f_)), (b_ - tebal) * np.cos(sudut)]
                v.append(np.vstack([luar, dalam[::-1]]))
            v, m_ = np.vstack(v), 2 * n_
            q = [[i * m_ + j, i * m_ + (j + 1) % m_, (i + 1) * m_ + (j + 1) % m_, (i + 1) * m_ + j]
                 for i in range(len(fs_) - 1) for j in range(m_)]
            q = np.array(q + _tutup(0, m_, True) + _tutup((len(fs_) - 1) * m_, m_, False))
            pp = v[q] - v.mean(0)
            if (np.einsum("ij,ij->i", pp[:, 0], np.cross(pp[:, 1], pp[:, 2]))
                    + np.einsum("ij,ij->i", pp[:, 0], np.cross(pp[:, 2], pp[:, 3]))).sum() < 0:
                q = q[:, ::-1]
            w = np.zeros((len(v), len(rangka.SENDI)))
            bawah = np.clip((y(f_k - 0.04) - v[:, 1]) / (0.09 * H), 0, 1)
            kanan = np.clip(0.5 + v[:, 0] / (0.08 * H), 0, 1)
            if a0 == -25:                       # kain depan tidak terbelah: ikut rata-rata kedua paha
                kanan = np.full(len(v), 0.5)
            w[:, rangka.SENDI.index("pinggul")] = 1 - bawah
            w[:, rangka.SENDI.index("pahaA")] = bawah * (1 - kanan)
            w[:, rangka.SENDI.index("pahaB")] = bawah * kanan
            k.tambah(v, q, "tabard" if a0 == -25 else "rok", w)
    elif rok is not None:                    # jubah panjang: selubung, ikut paha masing-masing
        f_ujung, lebar = rok
        fs_ = np.linspace(f_ujung, perut + 0.03, 11)
        t_ = (fs_ - fs_[0]) / (fs_[-1] - fs_[0])                       # 0 di ujung bawah, 1 di pinggang
        rx_ = np.interp(t_, [0, 0.6, 1], [lebar, 1.08 * d["pinggul"], 1.09 * d["pinggang"]])
        rz_ = np.interp(t_, [0, 0.6, 1], [max(0.75 * lebar, 1.15 * d["t_pinggul"]), 1.14 * d["t_pinggul"],
                                           1.08 * d["t_pinggang"]])
        v, q, _ = tabung(np.c_[np.zeros(11), y(fs_), np.zeros(11)], rx_, rz_, sumbu=(0, 1, 0), n=12)
        w = np.zeros((len(v), len(rangka.SENDI)))
        f_lt = d["f_kaki"] + 0.5 * (0.945 - d["f_kaki"])
        halus = lambda a_: a_ * a_ * (3 - 2 * a_)
        bawah = halus(np.clip((y(f_k - 0.06) - v[:, 1]) / (0.16 * H), 0, 1))       # ikut paha
        betis = halus(np.clip((y(f_lt - 0.06) - v[:, 1]) / (0.12 * H), 0, 1))      # ikut betis
        kanan = halus(np.clip(0.5 + v[:, 0] / (2.0 * lebar), 0, 1))                # peralihan selebar rok
        w[:, rangka.SENDI.index("pinggul")] = 1 - bawah
        for tulang_, sisi_ in (("A", 1 - kanan), ("B", kanan)):
            w[:, rangka.SENDI.index("paha" + tulang_)] = bawah * (1 - betis) * sisi_
            w[:, rangka.SENDI.index("lutut" + tulang_)] = bawah * betis * sisi_
        k.tambah(v, q, "rok", w)
    P["pinggul"] = (0, y_pinggul, 0)
    P["perut"] = (0, y_perut, 0)
    P["dada"] = (0, y_dada, 0)

    # leher dan kepala: leher selalu terlihat, kepala lonjong berdagu
    atas = y(d["f_ubun"]) - 0.01 * H
    y_leher, y_dagu = y(d["f_leher"] + 0.01), y(d["f_leher"]) + 0.034 * H
    atas = max(atas, y_dagu + 0.132 * H)
    ry = (atas - y_dagu) / 2
    rk = float(np.clip(d["rk"], 0.62 * ry, 0.74 * ry))
    tk = float(np.clip(d["t_kepala"], 0.82 * rk, 1.02 * rk))
    if kepala is not None:
        atas = y(d["f_ubun"]) - 0.008 * H
        y_dagu = y(kepala[0])
        ry = (atas - y_dagu) / 2
        rk = float(np.clip(0.96 * kepala[1] * H, 0.62 * ry, 1.1 * ry))
        tk = float(np.clip(d["t_kepala"], 0.82 * rk, 1.02 * rk))
    c = np.array([0.0, y_dagu + ry, 0.0])
    rn = d["leher_n"] = min(d["leher_n"], (0.68 if makhluk else 0.46) * rk)
    v, q, _ = tabung([(0, y_leher - 0.02 * H, -0.006 * H), (0, y(d["f_leher"]) + 0.012 * H, -0.006 * H),
                      (0, c[1] - 0.45 * ry, -0.006 * H)], [1.08 * rn, 0.92 * rn, rn], [1.08 * rn, 0.92 * rn, rn],
                     sumbu=(0, 1, 0), n=12)
    k.tambah(v, q, "leher", "leher")
    v, q, _ = tabung([(0, y(d["f_leher"] + 0.006), -0.006 * H), (0, y(d["f_leher"] - 0.01), -0.006 * H)],
                     [1.34 * rn, 1.14 * rn], [1.34 * rn, 1.14 * rn], sumbu=(0, 1, 0), n=12)
    k.tambah(v, q, "kerah", "dada")                        # cincin pemisah badan dan leher
    s_, lebar_, depan_, belakang_ = PROFIL_KEPALA.T
    pusat = np.c_[np.zeros(len(s_)), c[1] + ry * s_, (depan_ - belakang_) / 2 * tk]
    v, q, _ = tabung(pusat, rk * lebar_, (depan_ + belakang_) / 2 * tk, sumbu=(0, 1, 0), n=16)
    k.tambah(v, q, "wajah", "kepala")
    P["leher"] = (0, y_leher, 0)
    P["kepala"] = (0, y_dagu, 0)
    P["kepala_atas"] = (0, atas, 0)

    def muka_z(x, yy):
        """Permukaan depan kepala di (x, yy)."""
        s = np.clip((yy - c[1]) / ry, -1, 1)
        lebar, dpn, blk = (np.interp(s, s_, a) for a in (lebar_, depan_, belakang_))
        x_ = min(abs(x) / max(rk * lebar, 1e-6), 1)
        return tk * ((dpn - blk) / 2 + (dpn + blk) / 2 * np.sqrt(1 - x_ * x_))

    y_mata = c[1] - 0.06 * ry
    for tepi in mata_besar or []:                            # mata besar: bidang lonjong mengikuti foto
        px = np.clip(tepi[:, 0], -0.86, 0.86) * rk
        py = c[1] + np.clip(tepi[:, 1], -0.75, 0.75) * ry
        mx, my = px.mean(), py.mean()

        def cincin(skala, angkat):
            x_, y_ = mx + skala * (px - mx), my + skala * (py - my)
            return np.c_[x_, y_, [muka_z(a, b) + angkat * rk for a, b in zip(x_, y_)]]

        v = np.vstack([cincin(1.0, -0.06), cincin(1.0, 0.02), cincin(0.6, 0.075)])
        n_ = len(px)
        q = [[i * n_ + j, i * n_ + (j + 1) % n_, (i + 1) * n_ + (j + 1) % n_, (i + 1) * n_ + j]
             for i in range(2) for j in range(n_)]
        q = np.array(q + _tutup(0, n_, True) + _tutup(2 * n_, n_, False))
        pp = v[q] - v.mean(0)
        if (np.einsum("ij,ij->i", pp[:, 0], np.cross(pp[:, 1], pp[:, 2]))
                + np.einsum("ij,ij->i", pp[:, 0], np.cross(pp[:, 2], pp[:, 3]))).sum() < 0:
            q = q[:, ::-1]
        k.tambah(v, q, "mata", "kepala")
        v, q, _ = bola((mx - 0.06 * rk, my + 0.06 * rk, muka_z(mx - 0.06 * rk, my + 0.06 * rk) + 0.085 * rk),
                       0.035 * rk, 0.045 * rk, 0.014 * rk, n=8, lapis=5)
        k.tambah(v, q, "putih_mata", "kepala")
    for tanda in (-1, 1):
        x = tanda * 0.38 * rk
        z = muka_z(x, y_mata)
        if mata_besar:
            pass
        elif makhluk:
            v, q, _ = bola((x, y_mata, z - 0.05 * rk), 0.17 * rk, 0.13 * rk, 0.1 * rk, n=12, lapis=5)
            k.tambah(v, q, "putih_mata", "kepala")
            v, q, _ = bola((x - tanda * 0.01 * rk, y_mata, z + 0.035 * rk), 0.088 * rk, 0.098 * rk, 0.04 * rk,
                           n=10, lapis=5)
            k.tambah(v, q, "mata", "kepala")
            v, q, _ = anggota((x - tanda * 0.15 * rk, y_mata + 0.22 * rk, muka_z(x, y_mata + 0.22 * rk) - 0.012 * rk),
                              (x + tanda * 0.17 * rk, y_mata + 0.22 * rk,
                               muka_z(x * 1.35, y_mata + 0.22 * rk) - 0.016 * rk),
                              0.014 * rk, 0.022 * rk, 0.012 * rk, n=6)
            k.tambah(v, q, "alis", "kepala")
        else:                                  # mata Astra: lonjong gelap dengan bintik terang
            v, q, _ = bola((x, y_mata, z - 0.025 * rk), 0.11 * rk, 0.15 * rk, 0.07 * rk, n=12, lapis=7)
            k.tambah(v, q, "mata", "kepala")
            v, q, _ = bola((x - 0.035 * rk, y_mata + 0.05 * rk, z + 0.04 * rk), 0.028 * rk, 0.034 * rk, 0.012 * rk,
                           n=8, lapis=5)
            k.tambah(v, q, "putih_mata", "kepala")
        if ada_telinga:
            v, q, _ = bola((tanda * 0.98 * rk, y_mata - 0.08 * ry, -0.04 * tk), 0.11 * rk, 0.22 * rk, 0.17 * rk,
                           n=10, lapis=5)
            k.tambah(v, q, "telinga", "kepala")
    if makhluk:                                 # moncong pendek, hidung gelap, sepasang taring
        ys_ = y_mata - 0.36 * ry
        zs_ = muka_z(0, ys_) - 0.12 * rk
        v, q, _ = bola((0, ys_, zs_), 0.44 * rk, 0.3 * rk, 0.36 * rk, n=14, lapis=7)
        k.tambah(v, q, "moncong", "kepala")
        v, q, _ = bola((0, ys_ + 0.13 * rk, zs_ + 0.32 * rk), 0.17 * rk, 0.1 * rk, 0.09 * rk, n=8, lapis=5)
        k.tambah(v, q, "cuping", "kepala")
        ym = ys_ - 0.17 * rk
        v, q, _ = anggota((-0.24 * rk, ym, zs_ + 0.24 * rk), (0.24 * rk, ym, zs_ + 0.24 * rk),
                          0.04 * rk, 0.07 * rk, 0.04 * rk, n=8)
        k.tambah(v, q, "mulut", "kepala")
        for tanda in (-1, 1):
            v, q, _ = anggota((tanda * 0.13 * rk, ym, zs_ + 0.28 * rk), (tanda * 0.12 * rk, ym - 0.2 * rk, zs_ + 0.27 * rk),
                              0.055 * rk, 0.04 * rk, 0.008 * rk, n=8)
            k.tambah(v, q, "taring", "kepala")
    if mata_besar:                                           # hidung dan mulut turun di bawah mata
        y_mata = c[1] - 0.2 * ry
    if not makhluk:
        yh, yb = y_mata - 0.02 * ry, y_mata - 0.37 * ry
        za, zb_ = muka_z(0, yh), muka_z(0, yb)
        v = np.array([                       # bawah: alas lebar di muka, ujung runcing menjorok
            (-0.17 * rk, yb, muka_z(0.17 * rk, yb) - 0.04 * rk), (0.17 * rk, yb, muka_z(0.17 * rk, yb) - 0.04 * rk),
            (0.012 * rk, yb + 0.03 * ry, zb_ + 0.21 * rk), (-0.012 * rk, yb + 0.03 * ry, zb_ + 0.21 * rk),
            (-0.018 * rk, yh, za - 0.04 * rk), (0.018 * rk, yh, za - 0.04 * rk),
            (0.008 * rk, yh, za + 0.012 * rk), (-0.008 * rk, yh, za + 0.012 * rk)])
        q = np.array([[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]])
        pp = v[q] - v.mean(0)
        if (np.einsum("ij,ij->i", pp[:, 0], np.cross(pp[:, 1], pp[:, 2]))
                + np.einsum("ij,ij->i", pp[:, 0], np.cross(pp[:, 2], pp[:, 3]))).sum() < 0:
            q = q[:, ::-1]
        k.tambah(v, q, "hidung", "kepala")
        ym = y_mata - 0.56 * ry
        v, q, _ = anggota((-0.17 * rk, ym, muka_z(0.17 * rk, ym) - 0.01 * rk), (0.17 * rk, ym, muka_z(0.17 * rk, ym) - 0.01 * rk),
                          0.018 * rk, 0.03 * rk, 0.018 * rk, n=8)
        k.tambah(v, q, "mulut", "kepala")
    if tudung:                                  # kerudung menutup kepala, wajah terbuka, mantel di bahu
        nj, ni = 20, 10
        sdt = 2 * np.pi * (np.arange(nj) + 0.5) / nj
        cs, sn = np.cos(sdt), np.sin(sdt)
        bawah = np.where(sn > 0.55, 0.5, np.where(sn > 0.2, 0.05, -1.0))
        t = bawah[None, :] + (1.0 - bawah[None, :]) * (np.linspace(0, 1, ni) ** 0.8)[:, None]
        lb, dp, bl = (np.interp(t, s_, a) for a in (lebar_, depan_, belakang_))
        lb = np.maximum(lb, np.interp(t, [-1, -0.3, 0.3], [0.85, 0.95, 0.0]))
        dp, bl = 1.14 * dp + 0.04, np.maximum(1.2 * bl + 0.04, np.interp(t, [-1, 0], [0.75, 0.0]))
        v = np.stack([1.2 * rk * lb * cs, c[1] + ry * t * 1.1,
                      (dp - bl) / 2 * tk + (dp + bl) / 2 * tk * sn], axis=-1).reshape(-1, 3)
        _, q, _ = tabung(np.c_[np.zeros(ni), np.arange(ni), np.zeros(ni)], np.ones(ni), np.ones(ni),
                         sumbu=(0, 1, 0), n=nj)
        k.tambah(v, q, "tudung", "kepala")
        v, q, _ = tabung([(0, y(f_b + 0.1), -0.01 * H), (0, y(f_b + 0.035), -0.008 * H), (0, y_dagu, -0.012 * H)],
                         [1.12 * d["bahu"], 1.02 * d["bahu"], 0.9 * rk],
                         [1.45 * d["t_dada"], 1.3 * d["t_dada"], 0.8 * tk], sumbu=(0, 1, 0), n=16)
        v[:16:2, 1] -= 0.035 * H                       # tepi bawah bergerigi seperti daun / rumbai
        k.tambah(v, q, "tudung", "dada")
        for tanda in (-1, 1):                          # kacamata pelindung
            x = tanda * 0.36 * rk
            z = muka_z(x, c[1] - 0.06 * ry)
            v, q, _ = bola((x, c[1] - 0.06 * ry, z + 0.02 * rk), 0.36 * rk, 0.2 * rk, 0.1 * rk, n=8, lapis=5)
            k.tambah(v, q, "kacamata", "kepala")
        v, q, _ = anggota((-0.12 * rk, c[1] - 0.04 * ry, muka_z(0, c[1]) + 0.07 * rk),
                          (0.12 * rk, c[1] - 0.04 * ry, muka_z(0, c[1]) + 0.07 * rk), 0.04 * rk, 0.04 * rk, 0.04 * rk, n=8)
        k.tambah(v, q, "kacamata", "kepala")
    elif rambut:                                # tudung rambut; tepi bawah mengikuti garis dahi
        nj, ni = 20, 10
        sdt = 2 * np.pi * (np.arange(nj) + 0.5) / nj
        cs, sn = np.cos(sdt), np.sin(sdt)
        sisi_x = np.clip(np.abs(cs) * 1.05, 0, 1)
        if panjang is not None:                                    # belah tengah
            garis = 0.7 - 0.5 * sisi_x ** 1.6
        else:
            garis = 0.5 - 0.4 * sisi_x ** 4
        bawah = np.where(sn > 0.3, garis, np.where(sn > -0.05, -0.12, -0.5))
        t = bawah[None, :] + (1.0 - bawah[None, :]) * (np.linspace(0, 1, ni) ** 0.8)[:, None]
        lb, dp, bl = (np.interp(t, s_, a) for a in (lebar_, depan_, belakang_))
        dp, bl = 1.09 * dp + 0.02, 1.12 * bl + 0.02
        v = np.stack([1.11 * rk * lb * cs, c[1] + ry * t * 1.07,
                      (dp - bl) / 2 * tk + (dp + bl) / 2 * tk * sn], axis=-1).reshape(-1, 3)
        _, q, _ = tabung(np.c_[np.zeros(ni), np.arange(ni), np.zeros(ni)], np.ones(ni), np.ones(ni),
                         sumbu=(0, 1, 0), n=nj)
        k.tambah(v, q, "rambut", "kepala")

    if panjang is not None and not tudung:       # rambut panjang berbelah tengah: poni, sisi, punggung
        yu = y(panjang)
        def tudung_z(x, yy):
            t_ = (yy - c[1]) / (1.07 * ry)
            lb, dp, bl = (np.interp(t_, s_, a) for a in (lebar_, depan_, belakang_))
            dp, bl = 1.09 * dp + 0.02, 1.12 * bl + 0.02
            x_ = min(abs(x) / max(1.11 * rk * lb, 1e-6), 0.9)
            return tk * ((dp - bl) / 2 + (dp + bl) / 2 * np.sqrt(1 - x_ * x_))

        poni = [((0.03, 1.1), (0.05, 0.74)), ((0.46, 1.06), (0.42, 0.58)), ((0.84, 0.86), (0.74, 0.34)),
                ((1.08, 0.50), (0.86, 0.05)), ((1.16, 0.02), (0.98, -0.42))]        # (tepi luar, tepi dalam)
        for tanda in (-1, 1):
            depan = []
            for luar, dalam in poni:
                for x_, s_t in (luar, dalam):
                    x, yy = tanda * x_ * rk, c[1] + s_t * ry
                    depan.append((x, yy, max(tudung_z(x, min(yy, c[1] + 1.02 * ry)), 0.35 * tk) + 0.13 * rk))
            depan = np.array(depan)
            m_ = len(poni)
            v = np.vstack([depan, depan - (0, 0, 0.24 * rk)])
            q = []
            for i in range(m_ - 1):
                a, b, e, g = 2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2
                o = 2 * m_
                q += [[a, b, e, g], [a + o, g + o, e + o, b + o], [a, g, g + o, a + o], [b, b + o, e + o, e]]
            z_ = 2 * m_ - 2
            q += [[0, 2 * m_, 2 * m_ + 1, 1], [z_, z_ + 1, z_ + 1 + 2 * m_, z_ + 2 * m_]]
            q = np.array(q)
            pp = v[q] - v.mean(0)
            if (np.einsum("ij,ij->i", pp[:, 0], np.cross(pp[:, 1], pp[:, 2]))
                    + np.einsum("ij,ij->i", pp[:, 0], np.cross(pp[:, 2], pp[:, 3]))).sum() < 0:
                q = q[:, ::-1]
            k.tambah(v, q, "rambut", "kepala")
            v, q, _ = tabung([(tanda * 1.14 * rk, yu, -0.26 * tk), (tanda * 1.16 * rk, (yu + c[1]) / 2, -0.12 * tk),
                              (tanda * 1.06 * rk, c[1] + 0.05 * ry, -0.05 * tk),
                              (tanda * 0.8 * rk, c[1] + 0.7 * ry, -0.08 * tk)],
                             [0.27 * rk, 0.3 * rk, 0.24 * rk, 0.2 * rk], [0.5 * tk, 0.66 * tk, 0.68 * tk, 0.4 * tk],
                             sumbu=(0, 1, 0), n=6)
            k.tambah(v, q, "rambut", "kepala")
        zb_ = max(1.05 * d["t_dada"], 0.86 * tk)
        v, q, _ = tabung([(0, yu, -zb_), (0, y_leher, -1.02 * zb_), (0, c[1], -0.78 * tk),
                          (0, c[1] + 0.75 * ry, -0.3 * tk)], [1.1 * rk, 1.28 * rk, 1.18 * rk, 0.7 * rk],
                         [0.3 * tk, 0.4 * tk, 0.55 * tk, 0.45 * tk], sumbu=(0, 1, 0), n=8)
        k.tambah(v, q, "rambut", "kepala")

    # lengan dan kaki: cermin kiri-kanan
    sendi, r = ukur_lengan(u, d)
    kaki = ukur_kaki(u, d)
    if not makhluk:
        r = [float(np.clip(r[0], 0.025 * H, 0.027 * H)), float(np.clip(r[1], 0.02 * H, 0.022 * H)),
             float(np.clip(r[2], 0.015 * H, 0.017 * H))]
    geser = max(sendi[0][0] - (d["bahu"] + 0.6 * r[0]), 0.0)
    sendi = [(x - geser * f_, y_) for (x, y_), f_ in zip(sendi, (1.0, 0.75, 0.55, 0.5))]
    genggam = None if senjata is None else _pegangan(senjata, d, sendi)
    for s, tanda in (("A", -1), ("B", 1)):
        bahu, siku, pergelangan, ujung = [np.array([tanda * a, b, 0.0]) for a, b in sendi]
        siku[2], pergelangan[2] = -0.006 * H, 0.008 * H
        if genggam is not None:
            siku, pergelangan, ujung = (p.copy() for p in genggam[s])
        tl = (lambda nama: "dada") if genggam is not None else (lambda nama: f"{nama}{s}")
        for nama, p in (("bahu", bahu), ("siku", siku), ("tangan", pergelangan), ("ujung_tangan", ujung)):
            P[nama + s] = tuple(p)

        def pasang(vq, kunci, tulang):
            k.tambah(vq[0], vq[1], kunci, tulang)

        pasang(bola(bahu, (1.55 if makhluk else 1.72) * r[0]), ("sendi_bahu", s), tl("bahu"))
        pasang(anggota(bahu, siku, 0.95 * r[0], 1.02 * r[0], 0.82 * r[1]), ("lengan_atas", s), tl("bahu"))
        pasang(bola(siku, 1.25 * r[1], n=12, lapis=6), ("sendi_siku", s), tl("siku"))
        pasang(anggota(siku, pergelangan, 0.85 * r[1], 1.12 * r[1], 0.75 * r[2]), ("lengan_bawah", s), tl("siku"))
        pasang(bola(pergelangan, 1.1 * r[2], n=10, lapis=5), ("sendi_tangan", s), tl("tangan"))
        arah = ujung - pergelangan
        panjang = float(np.clip(np.linalg.norm(arah), 0.07 * H, 0.11 * H))
        arah = arah / max(np.linalg.norm(arah), 1e-6)
        t = np.array([0.0, 0.2, 0.5, 0.78, 1.0])
        v, q, _ = tabung(pergelangan + np.outer(t * panjang, arah), r[2] * np.array([0.75, 1.0, 1.05, 0.8, 0.4]),
                         r[2] * np.array([0.7, 0.75, 0.62, 0.5, 0.3]), sumbu=arah, n=10)
        k.tambah(v, q, ("tangan", s), tl("tangan"))
        jempol = pergelangan + arah * 0.3 * panjang + np.array([-tanda * 0.7 * r[2], 0, 0.6 * r[2]])
        pasang(anggota(jempol, jempol + arah * 0.3 * panjang + np.array([-tanda * 0.5 * r[2], 0, 0.2 * r[2]]),
                       0.42 * r[2], 0.4 * r[2], 0.25 * r[2], n=8), ("tangan", s), tl("tangan"))

        paha, lutut, mata_kaki = [np.array([tanda * kaki[n_][0], kaki[n_][1], 0.0]) for n_ in ("paha", "lutut", "kaki")]
        lutut[2] = 0.008 * H
        mata_kaki[2] = -0.012 * H
        depan_kaki = mata_kaki + np.array([tanda * 0.012 * H, -0.045 * H, 0.75 * kaki["panjang_tapak"]])
        P[f"paha{s}"], P[f"lutut{s}"], P[f"kaki{s}"] = tuple(paha), tuple(lutut), tuple(mata_kaki)
        P[f"ujung_kaki{s}"] = tuple(depan_kaki)
        rp, rl, rm = kaki["r_paha"], kaki["r_lutut"], kaki["r_kaki"]
        pasang(anggota(paha + [0, 0.01 * H, 0], lutut, rp, 0.95 * rp, 0.8 * rl), ("paha", s), f"paha{s}")
        pasang(bola(lutut, 1.3 * rl, n=14, lapis=7), ("sendi_lutut", s), f"lutut{s}")
        pasang(anggota(lutut, mata_kaki, 0.82 * rl, 1.08 * rl, 0.82 * rm), ("betis", s), f"lutut{s}")
        pasang(bola(mata_kaki, 1.15 * rm, n=12, lapis=5), ("sendi_kaki", s), f"kaki{s}")
        # telapak: tumit sampai ujung jari, alas rata
        L, lb = kaki["panjang_tapak"], kaki["tapak"]
        zs = mata_kaki[2] + L * np.array([-0.24, -0.12, 0.15, 0.45, 0.66, 0.76])
        tinggi = H * np.array([0.038, 0.062, 0.06, 0.04, 0.03, 0.018])
        lebar = lb * np.array([0.6, 0.85, 0.95, 1.05, 0.95, 0.55])
        a = 2 * np.pi * (np.arange(10) + 0.5) / 10
        v = np.vstack([np.c_[tanda * kaki["kaki"][0] + tanda * 0.012 * H * i / 5 + lw * np.cos(a),
                             np.maximum(tg / 2 + tg / 2 * np.sin(a) * 1.25, 0), np.full(10, z)]
                       for i, (z, tg, lw) in enumerate(zip(zs, tinggi, lebar))])
        q = [[i * 10 + j, i * 10 + (j + 1) % 10, (i + 1) * 10 + (j + 1) % 10, (i + 1) * 10 + j]
             for i in range(5) for j in range(10)]
        q = np.array(q + _tutup(0, 10, True) + _tutup(50, 10, False))
        pp = v[q] - v.mean(0)
        if (np.einsum("ij,ij->i", pp[:, 0], np.cross(pp[:, 1], pp[:, 2]))
                + np.einsum("ij,ij->i", pp[:, 0], np.cross(pp[:, 2], pp[:, 3]))).sum() < 0:
            q = q[:, ::-1]
        k.tambah(v, q, ("kaki", s), f"kaki{s}")
    return k, P


# ---------------------------------------------------------------- lempeng (sayap, telinga, senjata, jubah)
def cari_lempeng(u, k, d):
    """Sisa siluet di luar tubuh. Hasil: daftar (mask, jenis, tulang)."""
    H = d["H"]
    v, q, kunci, w = k.hasil()
    proyeksi = np.zeros(u.m.shape, np.uint8)
    px = np.c_[u.cx + v[:, 0], u.y1 - v[:, 1]]
    for muka in np.round(px[q] * 4).astype(np.int32):
        cv2.fillConvexPoly(proyeksi, muka, 1, cv2.LINE_8, 2)
    # badan boneka lebih ramping daripada foto; selisihnya bukan benda tambahan
    baris = lambda f: u.y1 - (1 - f) * H
    fb, fk = d["f_bahu"], d["f_kaki"]
    isi = [(d["bahu"], fb + 0.02), (d["dada"], fb + 0.09), (d["pinggang"], fb + 0.55 * (fk - fb)), (d["pinggul"], fk)]
    tepi = [(u.cx + w_, baris(f)) for w_, f in isi] + [(u.cx - w_, baris(f)) for w_, f in isi[::-1]]
    cv2.fillPoly(proyeksi, [np.round(tepi).astype(np.int32)], 1)
    ya, yb = baris(d["f_ubun"]), baris(d["f_leher"])
    cv2.ellipse(proyeksi, (int(u.cx), int((ya + yb) / 2)), (int(1.1 * d["rk"]), int((yb - ya) / 2)), 0, 0, 360, 1, -1)
    lingkar = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(r) | 1, int(r) | 1))
    sisa = u.m & (cv2.dilate(proyeksi, lingkar(0.045 * H)) == 0)
    sisa[max(int(u.y1 - 0.025 * H), 0):] = False                        # bayangan lantai
    sisa = cv2.morphologyEx(sisa.astype(np.uint8), cv2.MORPH_OPEN, lingkar(0.012 * H)) > 0
    # sayap dan jubah simetris: gabungkan dengan cerminannya
    x = np.arange(u.m.shape[1])
    asal = np.round(2 * u.cx - x).astype(int)
    ada = (asal >= 0) & (asal < len(x))
    cermin = np.zeros_like(sisa)
    cermin[:, ada] = sisa[:, asal[ada]]
    kiri, kanan = sisa[:, x < u.cx].sum(), sisa[:, x >= u.cx].sum()
    simetris = min(kiri, kanan) > 0.6 * max(kiri, kanan, 1)
    if simetris:
        sisa = sisa | cermin
    n, label, st, pusat = cv2.connectedComponentsWithStats(sisa.astype(np.uint8))
    hasil, jubah = [], np.zeros(u.m.shape, bool)
    inti_badan = cv2.erode(proyeksi, lingkar(0.012 * H)) > 0
    for i in range(1, n):
        luas = st[i, cv2.CC_STAT_AREA]
        bagian = label == i
        tebal = cv2.distanceTransform(bagian.astype(np.uint8), cv2.DIST_L2, 3).max()
        panjang = max(st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT])
        atas = st[i, cv2.CC_STAT_TOP] - u.y0
        kepala = atas + st[i, cv2.CC_STAT_HEIGHT] < (d["f_leher"] + 0.04) * H
        cukup = luas > 0.012 * H * H or (kepala and luas > 0.0006 * H * H) \
            or (panjang > 0.18 * H and tebal > 0.008 * H and luas > 0.003 * H * H)
        if not cukup:
            continue
        if st[i, cv2.CC_STAT_HEIGHT] < 0.5 * st[i, cv2.CC_STAT_WIDTH] and st[i, cv2.CC_STAT_TOP] > u.y1 - 0.14 * H:
            continue                                        # pipih di lantai: bayangan
        # tumbuhkan kembali sampai menempel ke badan (tadi dipotong berjarak dari tubuh)
        bagian = (cv2.dilate(bagian.astype(np.uint8), lingkar(0.06 * H)) > 0) & u.m & ~inti_badan
        cx_, cy_ = pusat[i]
        dx, yy = cx_ - u.cx, u.y1 - cy_
        if not kepala and yy < 0.42 * H and abs(dx) < 1.9 * d["pinggul"] and st[i, cv2.CC_STAT_HEIGHT] > 0.18 * H:
            jubah |= bagian                                   # kain yang menjuntai di samping kaki
            continue
        if kepala:
            hasil.append((bagian, "kepala", "kepala"))
        elif luas > 0.03 * H * H and yy > 0.4 * H:
            # bidang besar di belakang badan; celah di balik lengan ditutup
            penuh = cv2.morphologyEx(bagian.astype(np.uint8), cv2.MORPH_CLOSE, lingkar(0.11 * H)) > 0
            pangkal = np.abs(x - u.cx) > 0.55 * d["dada"]
            penuh &= pangkal[None, :] | bagian
            hasil.append((penuh, "sayap", "dada"))
        else:
            sendi = {s: rangka.SENDI.index(f"tangan{s}") for s in "AB"}
            jarak = {}
            for s in "AB":
                tangan = v[w[:, sendi[s]] > 0.5].mean(0)
                ys_, xs_ = np.nonzero(bagian)
                jarak[s] = float(np.min(np.hypot(xs_ - u.cx - tangan[0], u.y1 - ys_ - tangan[1])))
            s = min(jarak, key=jarak.get)
            if jarak[s] < 0.08 * H:
                hasil.append((bagian, "benda", f"tangan{s}"))
            else:
                hasil.append((bagian, "hiasan", "dada" if yy > 0.55 * H else "pinggul"))
    if jubah.any():
        kolom_ = np.clip(asal, 0, len(x) - 1)
        jubah |= jubah[:, kolom_] & ada[None, :]
        ys_, xs_ = np.nonzero(jubah)
        atas_ = int(u.y1 - (1 - d["f_kaki"] + 0.08) * H)                 # digantung dari pinggang
        bawah_ = int(min(ys_.max(), u.y1 - 0.09 * H))
        ramping = proporsi(d)["pinggul"]                                  # lebar pinggul boneka
        setengah = float(np.clip(np.percentile(np.abs(xs_ - u.cx), 88), 1.25 * ramping, 1.75 * ramping))
        atas2 = 0.95 * ramping
        bentuk_ = np.zeros(u.m.shape, np.uint8)
        titik_ = [(u.cx - atas2, atas_), (u.cx + atas2, atas_), (u.cx + setengah, bawah_),
                  (u.cx + 0.45 * setengah, bawah_ - 0.025 * H), (u.cx, bawah_),
                  (u.cx - 0.45 * setengah, bawah_ - 0.025 * H), (u.cx - setengah, bawah_)]
        cv2.fillPoly(bentuk_, [np.round(titik_).astype(np.int32)], 1)
        hasil.append((bentuk_ > 0, "jubah", "pinggul"))
    return hasil


def lempeng(mask, u, z, setengah, sapu=0.0, batas=0.0):
    """Lempeng tertutup dari mask: kisi quad yang tepinya dirapikan ke garis luar."""
    sel = max(3, int(round(0.012 * u.H)))
    h, w = mask.shape
    kecil = cv2.resize(mask.astype(np.float32), (max(1, w // sel), max(1, h // sel)),
                       interpolation=cv2.INTER_AREA) > 0.4
    kisi = np.pad(kecil, 1)
    while True:                                     # sel yang hanya bersentuhan sudut ditambal
        a, b, c, e = kisi[:-1, :-1], kisi[:-1, 1:], kisi[1:, :-1], kisi[1:, 1:]
        silang1 = a & e & ~b & ~c
        silang2 = b & c & ~a & ~e
        if not (silang1.any() or silang2.any()):
            break
        kisi[:-1, 1:] |= silang1
        kisi[:-1, :-1] |= silang2
    sel_y, sel_x = np.nonzero(kisi)
    if not len(sel_y):
        return None
    sx, sy = w / max(1, w // sel), h / max(1, h // sel)
    nomor, titik = {}, []

    def sudut(i, j):
        if (i, j) not in nomor:
            nomor[i, j] = len(titik)
            titik.append(((j - 1) * sx, (i - 1) * sy))
        return nomor[i, j]

    atas, tepi = [], []
    for i, j in zip(sel_y, sel_x):
        a, b, c, e = sudut(i, j), sudut(i, j + 1), sudut(i + 1, j + 1), sudut(i + 1, j)
        atas.append((a, e, c, b))                   # menghadap depan (y gambar ke bawah)
        for ada, sisi in ((kisi[i - 1, j], (a, b)), (kisi[i, j + 1], (b, c)),
                          (kisi[i + 1, j], (c, e)), (kisi[i, j - 1], (e, a))):
            if not ada:
                tepi.append(sisi)
    titik = np.array(titik, float)
    pinggir = np.unique(np.array(tepi))
    kontur, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    garis = np.vstack([c_[:, 0] for c_ in kontur]).astype(float) + 0.5
    for i in pinggir:                               # tepi bergerigi ditarik ke garis luar
        jarak = np.hypot(*(garis - titik[i]).T)
        j = int(np.argmin(jarak))
        if jarak[j] < 1.1 * sel:
            titik[i] = garis[j]
    n = len(titik)
    dx = titik[:, 0] - u.cx
    depan = np.c_[dx, u.y1 - titik[:, 1], z + setengah - sapu * np.maximum(np.abs(dx) - batas, 0)]
    v = np.vstack([depan, depan - [0, 0, 2 * setengah]])
    q = [list(m) for m in atas] + [[m[0] + n, m[3] + n, m[2] + n, m[1] + n] for m in atas]
    q += [[a, b, b + n, a + n] for a, b in tepi]
    q = np.array(q)
    p = v[q] - v.mean(0)
    isi = (np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2]))
           + np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 2], p[:, 3]))).sum()
    if isi < 0:
        q = q[:, ::-1]
    return v, q


def bersayap(mask, u, d):
    """Sayap, bukan jubah: melebar jauh dan puncaknya di atas bahu."""
    ys, xs = np.nonzero(mask)
    return np.abs(xs - u.cx).max() > 0.36 * d["H"] and ys.min() < u.baris(d["f_bahu"] - 0.02)


def pangkal_sayap(mask, u, d):
    """Sambungkan selaput sayap ke punggung."""
    hasil = mask.astype(np.uint8).copy()
    ya, yb, yc = [u.baris(d["f_bahu"] + t) for t in (0.0, 0.14, 0.27)]
    for tanda in (-1, 1):
        ys, xs = np.nonzero(mask)
        pilih = (xs - u.cx) * tanda > 0
        ys, xs = ys[pilih], xs[pilih]
        if not len(ys):
            continue
        dalam = []
        for baris in (ya, yc):
            dekat = np.abs(ys - ys[np.argmin(np.abs(ys - baris))]) <= 2
            x_ = xs[dekat][np.argmin((xs[dekat] - u.cx) * tanda)]
            dalam.append((int(x_ + tanda * 0.03 * d["H"]), int(ys[dekat].mean())))
        x0 = int(u.cx + tanda * 0.3 * d["dada"])
        cv2.fillPoly(hasil, [np.array([(x0, ya), dalam[0], dalam[1], (x0, yb)])], 1)
    return hasil > 0


def tulang_sayap(k, mask, u, d, z, tebal, sapu, batas, n_):
    """Tulang lengan sayap dan jari-jarinya sebagai batang tipis di atas selaput."""
    H = d["H"]
    for tanda in (-1, 1):
        sisi = mask & (((np.arange(mask.shape[1]) - u.cx) * tanda > 0.06 * H)[None, :])
        kontur, _ = cv2.findContours(sisi.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not kontur:
            continue
        lambung = cv2.convexHull(max(kontur, key=cv2.contourArea))[:, 0].astype(float)
        puncak = lambung[np.argmin(lambung[:, 1])]
        bahu = np.array([u.cx + tanda * 0.55 * d["dada"], u.baris(d["f_bahu"] + 0.05)])
        ujung = []
        calon = [p for p in lambung if p[1] > puncak[1] + 0.12 * H]
        while calon and len(ujung) < 3:
            jauh = [min(np.linalg.norm(p - q) for q in ujung + [puncak, bahu]) for p in calon]
            i = int(np.argmax(jauh))
            if jauh[i] < 0.09 * H:
                break
            ujung.append(calon.pop(i))

        def ruang(p):
            x = p[0] - u.cx
            return np.array([x, u.y1 - p[1], z - sapu * max(abs(x) - batas, 0)])

        garis = [(bahu, puncak, 0.014, 0.009)] + [(puncak, p, 0.008, 0.003) for p in ujung]
        for a, b, ra, rb in garis:
            a, b = ruang(a), ruang(b)
            v, q, _ = tabung(np.array([a, (a + b) / 2, b]), [ra * H, (ra + rb) / 2 * H, rb * H],
                             [max(ra * H, 2.0 * tebal), max((ra + rb) / 2 * H, 1.8 * tebal), max(rb * H, 1.6 * tebal)],
                             sumbu=b - a, n=8)
            k.tambah(v, q, ("tulang", n_), "dada")
        v, q, _ = anggota(ruang(puncak), ruang(puncak + [tanda * 0.012 * H, -0.035 * H]),
                          0.008 * H, 0.006 * H, 0.001 * H, n=8)
        k.tambah(v, q, ("cakar", n_), "dada")


# ---------------------------------------------------------------- warna
def _sisi_belakang(rapi, u):
    """Foto belakang disejajarkan dengan foto depan (dicerminkan, tinggi disamakan)."""
    if "belakang" not in rapi:
        return u.foto, u.m
    b = rapi["belakang"][:, ::-1]
    m = b[..., 3] > 127
    ys, xs = np.nonzero(m)
    if not len(ys):
        return u.foto, u.m
    skala = u.H / (ys.max() - ys.min() + 1)
    pita = (ys < ys.min() + 0.3 * (ys.max() - ys.min())) & (ys > ys.min() + 0.05 * (ys.max() - ys.min()))
    cx = float(np.median(xs[pita]))
    M = np.float32([[skala, 0, u.cx - skala * cx], [0, skala, u.y0 - skala * ys.min()]])
    hasil = cv2.warpAffine(np.ascontiguousarray(b), M, (u.foto.shape[1], u.foto.shape[0]), flags=cv2.INTER_NEAREST)
    return hasil, hasil[..., 3] > 127


def _lab(c):
    c = np.clip(c, 0, 255).astype(np.uint8).reshape(1, 1, 3)
    return cv2.cvtColor(c, cv2.COLOR_RGB2LAB).reshape(3).astype(float) * (0.4, 1.3, 1.3)


def _jarak(a, b):
    return float(np.linalg.norm(_lab(a) - _lab(b)))


def _ruas(warna, maks=4, ambang=14.0, minim=2):
    """Deretan warna pita menjadi beberapa ruas rata. Hasil: daftar rentang indeks."""
    ruas = [[i] for i in range(len(warna))]
    rata = lambda r: np.median(warna[r], axis=0)
    while len(ruas) > 1:
        beda = [_jarak(rata(ruas[i]), rata(ruas[i + 1])) for i in range(len(ruas) - 1)]
        pendek = [i for i, r in enumerate(ruas) if len(r) < minim]
        if pendek:
            i = min(pendek, key=lambda i: len(ruas[i]))
            j = min((j for j in (i - 1, i) if 0 <= j < len(beda)), key=lambda j: beda[j])
        else:
            j = int(np.argmin(beda))
            if beda[j] >= ambang and len(ruas) <= maks:
                break
        ruas[j:j + 2] = [ruas[j] + ruas[j + 1]]
    return ruas


def warnai(u, rapi, v, q, kunci, d, warna_senjata=None):
    """Satu warna rata per bagian / pita, diambil dari foto, lalu dibatasi ke palet kecil."""
    foto_b, mask_b = _sisi_belakang(rapi, u)
    h, w = u.m.shape
    pusat = v[q].mean(axis=1)
    normal = np.cross(v[q[:, 2]] - v[q[:, 0]], v[q[:, 3]] - v[q[:, 1]])
    belakang = normal[:, 2] < 0
    hadap = np.abs(normal[:, 2]) > 0.65 * np.linalg.norm(normal, axis=1)      # muka yang terlihat jelas di foto
    X = np.clip(np.round(u.cx + pusat[:, 0]).astype(int), 0, w - 1)
    Y = np.clip(np.round(u.y1 - pusat[:, 1]).astype(int), 0, h - 1)
    inti = cv2.erode(u.m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    inti_b = cv2.erode(mask_b.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    r = max(2, int(0.008 * d["H"]))

    def contoh(i):
        foto, m = (foto_b, inti_b) if belakang[i] else (u.foto, inti)
        ya, xa = slice(max(Y[i] - r, 0), Y[i] + r + 1), slice(max(X[i] - r, 0), X[i] + r + 1)
        return foto[ya, xa, :3][m[ya, xa]]

    def median(daftar):
        jelas = [i for i in daftar if hadap[i]]                 # sisi tepi sering kena bayangan atau latar
        px = [contoh(i) for i in (jelas or daftar)]
        px = [a for a in px if len(a)]
        return None if not px else np.median(np.vstack(px), axis=0)

    # warna kulit / bulu per belahan wajah
    fu, fl = d["f_ubun"], d["f_leher"]
    f = lambda t: u.baris(fu + t * (fl - fu))

    def petak(ya, yb, xa, xb, cara=50):
        a = u.foto[ya:yb, int(xa):int(xb)]
        a = a[..., :3][a[..., 3] > 127]
        return np.percentile(a, cara, axis=0) if len(a) else np.array([190.0, 160, 140])

    rk = d["rk"]
    kulit2 = [petak(f(0.5), f(0.82), u.cx - 0.6 * rk, u.cx - 0.08 * rk),
              petak(f(0.5), f(0.82), u.cx + 0.08 * rk, u.cx + 0.6 * rk)]
    rambut2 = [petak(f(0.03), f(0.28), u.cx - 0.5 * rk, u.cx, 40), petak(f(0.03), f(0.28), u.cx, u.cx + 0.5 * rk, 40)]
    rona = lambda p: float(np.linalg.norm((_lab(p[0]) - _lab(p[1]))[1:]))       # beda terang saja = bayangan
    if _jarak(*kulit2) < 16 or rona(kulit2) < 11:
        kulit2 = [np.mean(kulit2, axis=0)] * 2
    if _jarak(*rambut2) < 16 or rona(rambut2) < 7:
        rambut2 = [np.mean(rambut2, axis=0)] * 2
    kulit, rambut = np.mean(kulit2, axis=0), np.mean(rambut2, axis=0)

    warna = np.zeros((len(q), 3))
    kelompok, rantai = {}, {}
    for i, kn in enumerate(kunci):
        sisi = int(pusat[i, 0] >= 0)
        jenis = kn[0] if isinstance(kn, tuple) else kn
        if jenis == "badan":
            rantai.setdefault(("badan", sisi, int(belakang[i])), {}).setdefault(kn[1], []).append(i)
        elif jenis in ("paha", "betis", "lengan_atas", "lengan_bawah"):
            nama = "kaki" if jenis in ("paha", "betis") else "lengan"
            pita = int(pusat[i, 1] / (0.028 * d["H"]))
            rantai.setdefault((nama, kn[1], 0), {}).setdefault(pita, []).append(i)
        elif jenis == "rok":
            tengah = abs(pusat[i, 0]) < 0.45 * d["pinggul"] and not belakang[i]
            kelompok.setdefault(("rok_depan" if tengah else "rok", 0), []).append(i)
        elif jenis == "lempeng":
            kelompok.setdefault((jenis, kn[1], int(belakang[i]), sisi), []).append(i)
        else:
            kelompok.setdefault((kn, sisi), []).append(i)

    # belahan kiri dan kanan yang hampir sama dijadikan satu warna (simetris)
    def mirip(a, b):
        pasang = [(x, y) for x, y in ((median(a[p]), median(b[p])) for p in set(a) & set(b))
                  if x is not None and y is not None]
        return bool(pasang) and np.median([np.linalg.norm((_lab(x) - _lab(y))[1:]) for x, y in pasang]) < 9 \
            and np.median([_jarak(x, y) for x, y in pasang]) < 24

    satukan = []
    for (nama, sisi, blk) in list(rantai):
        pasangan = (nama, 1 if nama == "badan" else "B", blk)
        if sisi == (0 if nama == "badan" else "A") and pasangan in rantai:
            if mirip(rantai[(nama, sisi, blk)], rantai[pasangan]):
                satukan.append(((nama, sisi, blk), pasangan))
    for a, b in satukan:
        for pita, ix in rantai.pop(b).items():
            rantai[a].setdefault(pita, []).extend(ix)
    for (nama, _, _), pita in rantai.items():
        urut = sorted(pita)
        nilai = [median(pita[p]) for p in urut]
        nilai = np.array([kulit if c is None else c for c in nilai])
        for ruas in _ruas(nilai, maks=3 if nama == "badan" else 4, ambang=17.0 if nama == "badan" else 14.0,
                          minim=3 if len(nilai) > 8 else 2):
            ix = [i for j in ruas for i in pita[urut[j]]]
            c = median(ix)
            warna[ix] = kulit if c is None else c

    for g, ix in kelompok.items():
        kn, sisi = (g[0], g[-1]) if len(g) == 2 else ("lempeng", g[3])
        jenis = kn[0] if isinstance(kn, tuple) else kn
        c = None
        if jenis in ("wajah", "hidung", "telinga"):
            c = kulit2[sisi]
        elif jenis == "moncong":
            c = kulit2[sisi] * 1.08
        elif jenis == "leher":
            c = kulit2[sisi] * 0.92
        elif jenis == "rambut":
            c = rambut2[sisi]
        elif jenis == "lempeng":
            c = median(ix)
        elif jenis == "kerah":
            c = _warna_baris(u, d["f_bahu"] + 0.04, 0.5 * d["dada"])
            c = None if c is None else c * 0.6
        elif jenis == "tabard":                 # warna kain tengah, selalu terbedakan dari roknya
            fk = d["f_kaki"]
            c = _warna_baris(u, fk - 0.01, 0.22 * d["pinggul"])
        elif jenis == "jubah":
            c = median(ix)
            c = None if c is None else c * 0.62
        elif jenis == "sabuk":
            c = _warna_baris(u, d["f_kaki"] - 0.03, 0.6 * d["pinggul"])
            c = None if c is None else c * (0.8 if d.get("telanjang") else 0.55)
        elif jenis not in ("mata", "alis", "mulut", "taring", "cuping", "tulang", "cakar", "putih_mata"):
            c = median(ix)
        warna[ix] = kulit if c is None else c
    # tulang sayap: warna selaputnya, lebih gelap
    for i, kn in enumerate(kunci):
        if isinstance(kn, tuple) and kn[0] in ("tulang", "cakar"):
            sel = [j for j, o in enumerate(kunci) if o == ("lempeng", kn[1])
                   and (pusat[j, 0] >= 0) == (pusat[i, 0] >= 0)]
            c = np.median(warna[sel], axis=0) if sel else kulit
            warna[i] = c * (0.66 if kn[0] == "tulang" else 0.35)

    # sendi bola memakai warna anggota di dekatnya
    dekat = {"sendi_bahu": "lengan_atas", "sendi_siku": "lengan_atas", "sendi_tangan": "lengan_bawah",
             "sendi_lutut": "paha", "sendi_kaki": "betis"}
    for g, ix in kelompok.items():
        if isinstance(g, tuple) and g[0] in dekat:
            sumber = [i for i, kn in enumerate(kunci) if isinstance(kn, tuple) and kn[0] == dekat[g[0]]
                      and kn[1] == g[1]]
            if sumber:
                y_ = pusat[sumber, 1]
                jarak = np.abs(y_ - pusat[ix, 1].mean())
                pilih = np.array(sumber)[np.argsort(jarak)[:2 * N]]
                warna[ix] = np.median(warna[pilih], axis=0) * 0.9

    if d.get("telanjang"):
        lengan_ = [i for i, kn in enumerate(kunci) if isinstance(kn, tuple) and kn[0] == "lengan_atas"]
        y_ban = 0.5 * d["H"]
        sab = [i for i, kn in enumerate(kunci) if kn == "sabuk"]
        if sab:
            y_ban = float(pusat[sab, 1].mean())
        dada_ = [i for i, kn in enumerate(kunci)
                 if isinstance(kn, tuple) and kn[0] == "badan" and pusat[i, 1] > y_ban]
        for sisi_, huruf in ((0, "A"), (1, "B")):          # per belahan, supaya badan dua warna tetap
            l_ = [i for i in lengan_ if kunci[i][1] == huruf]
            d_ = [i for i in dada_ if int(pusat[i, 0] >= 0) == sisi_]
            if l_ and d_ and _jarak(np.median(warna[d_], axis=0), np.median(warna[l_], axis=0)) < 45:
                warna[d_] = np.median(warna[l_], axis=0) * 1.03

    # palet kecil supaya bidang warnanya bersih
    lab = cv2.cvtColor(np.clip(warna, 0, 255).astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB)
    lab = lab.reshape(-1, 3).astype(np.float32) * np.array([0.6, 1.3, 1.3], np.float32)
    K = int(min(12, len(np.unique(lab, axis=0))))
    cv2.setRNGSeed(0)
    _, label, _ = cv2.kmeans(lab, K, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.2),
                             4, cv2.KMEANS_PP_CENTERS)
    label = label.ravel()
    palet = np.array([np.median(warna[label == i], axis=0) if (label == i).any() else kulit for i in range(K)])
    # bagian kecil berwarna tetap
    tetap = {"mata": [38, 30, 30], "alis": rambut * 0.7, "mulut": kulit * 0.45 + np.array([30.0, 0, 0]),
             "taring": [232, 224, 204], "cuping": kulit * 0.55, "putih_mata": [228, 224, 220],
             "kacamata": [112, 124, 112]}
    ix_kain = [i for i, kn in enumerate(kunci) if kn == "tabard"]
    if ix_kain:                                     # kain tengah selalu terbedakan dari rok di sekitarnya
        kain = np.median(warna[ix_kain], axis=0)
        samping = [i for i, kn in enumerate(kunci) if kn == "rok"]
        if samping and _jarak(kain, np.median(warna[samping], axis=0)) < 45:
            kain = np.median(warna[samping], axis=0) * np.array([0.64, 0.68, 0.76])
        tetap["tabard"] = kain
    if warna_senjata is not None:                   # logam gelap, terbedakan dari baju
        tetap["senjata"] = np.asarray(warna_senjata, float) * 0.55 + 6
    for i, kn in enumerate(kunci):
        if isinstance(kn, str) and kn in tetap:
            label[i] = K + list(tetap).index(kn)
    palet = np.vstack([palet] + [np.asarray(c, float) for c in tetap.values()])
    palet[:K] = 255 * (np.clip(palet[:K], 0, 255) / 255) ** 0.9       # angkat bayangan sedikit
    abu = palet[:K].mean(axis=1, keepdims=True)
    palet[:K] = abu + 1.15 * (palet[:K] - abu)                        # warna sedikit lebih segar
    return np.clip(palet, 0, 255), label


# ---------------------------------------------------------------- model lengkap
def bentuk(rapi, titik):
    """Mesh Astra dalam piksel foto depan: v, q, warna palet, nomor warna, bobot, titik rangka, ukuran."""
    u = Ukur(rapi, titik)
    d = ukur_tubuh(u)
    d["leher_n"] = min(d["leher"], 0.025 * d["H"])
    # telinga besar (hewan) yang menonjol menggantikan telinga manusia
    H = d["H"]
    fu, fl = d["f_ubun"], d["f_leher"]
    kolom = np.abs(np.arange(u.m.shape[1]) - u.cx)
    luar = u.m[u.y0:u.baris(fu + 0.5 * (fl - fu))] & (kolom > 1.25 * d["rk"])[None, :]
    bertelinga = luar.sum() > 0.0008 * H ** 2

    def med(f0, f1):
        a = u.foto[u.baris(fu + f0 * (fl - fu)):u.baris(fu + f1 * (fl - fu)),
                   int(u.cx - 0.4 * d["rk"]):int(u.cx + 0.4 * d["rk"])]
        return np.median(a[..., :3][a[..., 3] > 127], axis=0) if (a[..., 3] > 127).any() else np.zeros(3)

    beda = np.linalg.norm(med(0.03, 0.28) - med(0.55, 0.75))
    # makhluk: telinga sewarna wajah yang menjulang di atas ubun-ubun
    makhluk = False
    tinggi = luar[:max(u.baris(fu + 0.02) - u.y0, 0)]
    if bertelinga and tinggi.sum() > 0.0006 * H ** 2:
        ys_, xs_ = np.nonzero(luar)
        warna_telinga = np.median(u.foto[ys_ + u.y0, xs_, :3], axis=0)
        makhluk = _jarak(warna_telinga, med(0.45, 0.8)) < 45
    dahi = _jarak(med(0.03, 0.28), med(0.3, 0.42))
    jatuh = _cari_rambut(u, d, med(0.03, 0.28)) if dahi > 9 and not makhluk else None
    berambut = dahi > 16 or (dahi > 9 and (beda > 38 or jatuh is not None))
    tudung = False
    kepala = None if bertelinga else ukur_kepala(u, d)
    mata = None if kepala is None else cari_mata_besar(u, d, *kepala)
    if kepala is None and jatuh is None and not bertelinga:
        # kepala menyatu dengan bahu dan puncaknya lain warna dari wajah: rambut panjang atau tudung
        lebar_dagu = (u.tengah(fl, u.m) or 0) / H
        lebar_atas = max((u.tengah(f_, u.m) or 0) / H for f_ in np.arange(fu + 0.02, fl - 0.02, 0.01))
        if lebar_dagu > 0.82 * lebar_atas and _jarak(med(0.02, 0.18), med(0.5, 0.75)) > 14:
            puncak, muka_ = med(0.02, 0.18), med(0.5, 0.75)
            dada_ = _warna_baris(u, float(d["f_bahu"]) + 0.08, 0.6 * d["dada"])
            tudung = bool(muka_.mean() < 0.55 * puncak.mean() and dada_ is not None
                          and _jarak(puncak, dada_) < 45)       # wajah gelap di balik kain sewarna baju
            bahu_ = []                                          # warna kedua bahu
            for tanda in (-1, 1):
                x = int(u.cx + tanda * 0.85 * d["dada"])
                a = u.foto[u.baris(float(d["f_bahu"]) + 0.03):u.baris(float(d["f_bahu"]) + 0.07),
                           max(x - 4, 0):x + 5]
                if (a[..., 3] > 127).any():
                    bahu_.append(np.median(a[..., :3][a[..., 3] > 127], axis=0))
            # kostum bertudung: kepala sewarna bahu dan tak ada bahu terbuka -> bukan rambut
            kostum = (not any(_jarak(b_, muka_) < 30 for b_ in bahu_)
                      and any(_jarak(b_, puncak) < 45 for b_ in bahu_))
            kulit_wajah = muka_[0] - muka_[2] > 12              # wajah abu-abu / berbulu bukan acuan
            if tudung or (kulit_wajah and not kostum):
                jatuh, berambut = float(d["f_bahu"] + 0.06), True
    susun = functools.partial(susun_tubuh, u, d, ada_telinga=not bertelinga, rambut=berambut or makhluk,
                              makhluk=makhluk, sabuk=_perlu_sabuk(u, d), rok=_cari_rok(u, d),
                              panjang=jatuh if berambut else None, kepala=kepala, mata_besar=mata, tudung=tudung)
    k, P = susun()
    daftar = cari_lempeng(u, k, d)
    senjata = cari_senjata(u, d, daftar)
    if senjata is not None:
        daftar = [b for i, b in enumerate(daftar) if i != senjata["n"]]
    elif tudung:                                   # tanpa senjata: cukup penutup kepala biasa
        tudung = False
        susun = functools.partial(susun, tudung=False)
        k, P = susun()
        daftar = cari_lempeng(u, k, d)
    rok_ = _cari_rok(u, d)
    if rok_ is not None and rok_[0] >= 0.8:
        daftar = [b for b in daftar if b[1] != "jubah"]
    if tudung:
        daftar = [b for b in daftar if b[1] != "kepala"]
    if senjata is not None:
        k, P = susun(senjata=senjata)
        bangun_senjata(k, d, senjata)
    def menjulang(mask):                        # pusat daun telinga berada di atas tengah kepala
        ys_ = np.nonzero(mask)[0]
        return u.y1 - ys_.mean() > (1 - float(d["f_ubun"] + 0.35 * (d["f_leher"] - d["f_ubun"]))) * d["H"]

    if makhluk and sum(j == "kepala" and menjulang(m_) for m_, j, _ in daftar) >= 2:
        for mask, jenis, _ in daftar:
            if jenis == "kepala":
                telinga_runcing(k, u, d, P, mask)
        daftar = [b for b in daftar if b[1] != "kepala"]
    for n, (mask, jenis, tulang) in enumerate(daftar):
        if jenis in ("benda", "hiasan"):                 # tepi disederhanakan supaya bersegi bersih
            c_, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            halus_ = np.zeros(mask.shape, np.uint8)
            cv2.fillPoly(halus_, [cv2.approxPolyDP(a, 0.008 * H, True) for a in c_], 1)
            mask = halus_ > 0
        z, tebal = {"jubah": (-1.3 * d["t_pinggul"] - 0.02 * H, 0.006 * H),
                    "sayap": (-d["t_dada"] - 0.012 * H, 0.006 * H), "kepala": (-0.1 * d["t_kepala"], 0.018 * H),
                    "benda": (0.03 * H, 0.009 * H), "hiasan": (-d["t_dada"] - 0.008 * H, 0.008 * H)}[jenis]
        sapu, batas, sayap = 0.0, 0.0, False
        if jenis == "sayap":
            sayap = bersayap(mask, u, d)
            sapu, batas = (0.3, d["dada"]) if sayap else (0.0, 0.0)
            if sayap:
                mask = pangkal_sayap(mask, u, d)
        hasil = lempeng(mask, u, z, tebal, sapu, batas)
        if hasil is not None:
            if jenis == "jubah":                        # menggantung dari punggung, ujung bawah agak mengembang
                v_ = np.array(hasil[0], float)
                t_ = (v_[:, 1].max() - v_[:, 1]) / max(np.ptp(v_[:, 1]), 1e-6)
                v_[:, 2] += (-1.08 * d["t_pinggang"]) * (1 - t_) + (-1.55 * d["t_pinggul"]) * t_ - z
                hasil = (v_, hasil[1])
            k.tambah(hasil[0], hasil[1], "jubah" if jenis == "jubah" else ("lempeng", n), tulang)
            if sayap:
                tulang_sayap(k, mask, u, d, z, tebal, sapu, batas, n)
    v, q, kunci, w = k.hasil()
    palet, label = warnai(u, rapi, v, q, kunci, d, None if senjata is None else senjata["warna"])
    return dict(v=v, q=q, palet=palet, label=label, bobot=w, P=P, ukuran=d, kunci=kunci, mata_besar=mata is not None,
                lempeng=[j for _, j, _ in daftar], makhluk=makhluk, pegang=senjata is not None)


def _warna_baris(u, f, lebar):
    a = u.foto[u.baris(f - 0.012):u.baris(f + 0.012), int(u.cx - lebar):int(u.cx + lebar)]
    a = a[..., :3][a[..., 3] > 127]
    return np.median(a, axis=0) if len(a) else None


def _perlu_sabuk(u, d):
    """Ketinggian sabuk: batas tempat warna atasan berganti menjadi warna bawahan (None bila sewarna)."""
    atas = _warna_baris(u, d["f_bahu"] + 0.1, 0.6 * d["dada"])
    bawah = _warna_baris(u, d["f_kaki"] - 0.03, 0.6 * d["pinggul"])
    if atas is None or bawah is None:
        return None
    if _jarak(atas, bawah) <= 20:                 # sewarna: cari garis bayangan ban pinggang
        fs = np.arange(d["f_bahu"] + 0.18, d["f_kaki"] - 0.02, 0.005)
        baris = [_warna_baris(u, f, 0.6 * d["pinggang"]) for f in fs]
        if len(fs) < 20 or any(b is None for b in baris):
            return None
        terang = np.array([np.mean(b) for b in baris])
        lekuk = [min(np.median(terang[i - 8:i - 3]), np.median(terang[i + 3:i + 8])) - terang[i]
                 for i in range(8, len(fs) - 8)]
        if max(lekuk) < 25:
            return None
        d["telanjang"] = True                     # dada terbuka: diwarnai seperti lengan
        return float(fs[8 + int(np.argmax(lekuk))])
    for f in np.arange(d["f_bahu"] + 0.14, d["f_kaki"] - 0.02, 0.008):
        a = _warna_baris(u, f, 0.5 * d["pinggul"])
        if a is not None and _jarak(a, bawah) < 0.5 * _jarak(a, atas):
            return float(f)
    return None


def _cari_rok(u, d):
    """Rok atau jubah: tidak ada celah antara kedua kaki jauh di bawah pangkal paha."""
    # gaun / jubah satu potong: satu siluet, sewarna, sampai jauh di bawah lutut
    warna = _warna_baris(u, d["f_kaki"] - 0.02, 0.3 * d["pinggul"])
    jauh, lolos, akhir = 0, 0, None
    for f in np.arange(d["f_kaki"] + 0.03, 0.9, 0.008):
        r = _rentang(u.m[u.baris(f)])
        c = _warna_baris(u, f, 0.25 * d["pinggul"])
        utuh = len(r or []) == 1 and c is not None and warna is not None and _jarak(c, warna) < 25 \
            and (u.tengah(f) or 0) >= 1.2 * d["pinggul"]
        jauh = 0 if utuh else jauh + 1
        lolos += int(utuh)
        if jauh > 4:
            break
        if utuh:
            akhir = float(f)
    if akhir is not None and akhir >= d["f_kaki"] + 0.28 and lolos * 0.008 >= 0.75 * (akhir - d["f_kaki"] - 0.03):
        w = u.tengah(akhir) or 2 * d["pinggul"]
        return max(akhir, 0.8), float(np.clip(w / 2, 0.8 * d["pinggul"], 1.6 * d["pinggul"]))
    ujung, lebar = None, 0.0
    for f in np.arange(d["f_kaki"] + 0.03, 0.9, 0.008):
        w = u.tengah(f)
        if not w or w < 1.45 * d["pinggul"]:
            break
        ujung, lebar = float(f), w / 2
    if ujung is None or ujung < d["f_kaki"] + 0.11:
        return None
    if ujung < 0.88:                              # jubah di belakang kaki bukan rok panjang
        ujung = min(ujung, d["f_kaki"] + 0.2)
    return ujung, float(np.clip(lebar, 1.05 * d["pinggul"], 2.1 * d["pinggul"]))


def _cari_rambut(u, d, warna):
    """Ketinggian ujung rambut bila menjuntai melewati dagu di samping wajah."""
    rk, ujung = d["rk"], None
    for f in np.arange(d["f_leher"] - 0.01, d["f_bahu"] + 0.2, 0.008):
        baris = u.foto[u.baris(f)]
        kena = []
        for tanda in (-1, 1):
            xa, xb = sorted((int(u.cx + tanda * 0.7 * rk), int(u.cx + tanda * 1.5 * rk)))
            a = baris[max(xa, 0):xb]
            a = a[a[:, 3] > 127][:, :3]
            cocok = sum(_jarak(p, warna) < 17 for p in a[::max(1, len(a) // 12)])
            kena.append(cocok / max(len(a[::max(1, len(a) // 12)]), 1) > 0.45 and len(a) > 0.3 * rk)
        if not any(kena):
            break
        ujung = float(f)
    return ujung if ujung is not None and ujung > d["f_leher"] + 0.025 else None


def normal_bersegi(v, q, sudut=31.0):
    """Normal per sudut muka: tepi tajam tetap tajam, permukaan bulat tetap halus."""
    n = np.cross(v[q[:, 2]] - v[q[:, 0]], v[q[:, 3]] - v[q[:, 1]])      # panjangnya sebanding luas
    satu = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    sekitar = [[] for _ in range(len(v))]
    for i, muka in enumerate(q.tolist()):
        for a in muka:
            sekitar[a].append(i)
    hasil = np.zeros((len(q), 4, 3))
    batas = np.cos(np.radians(sudut))
    for i, muka in enumerate(q.tolist()):
        for j, a in enumerate(muka):
            s = sekitar[a]
            hasil[i, j] = n[s][satu[s] @ satu[i] > batas].sum(axis=0)
    return hasil / np.maximum(np.linalg.norm(hasil, axis=2, keepdims=True), 1e-12)


def atlas_palet(palet, T=512, kisi=8):
    """Atlas tekstur berisi petak warna rata. Hasil: atlas RGB dan uv pusat tiap warna."""
    atlas = np.full((T, T, 3), 128, np.uint8)
    s = T // kisi
    uv = []
    for i, c in enumerate(palet):
        r, k = divmod(i, kisi)
        atlas[r * s:(r + 1) * s, k * s:(k + 1) * s] = np.round(c).astype(np.uint8)
        uv.append(((k + 0.5) / kisi, (r + 0.5) / kisi))
    return atlas, np.array(uv)
