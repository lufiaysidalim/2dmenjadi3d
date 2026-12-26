"""Gerakan untuk rangka rantai (hewan, tumbuhan, lengan robot) dan bagian mekanik.

Sumbu badan: F = ke depan, U = ke atas, L = ke samping (kiri objek).
Setiap gerakan mengisi rotasi lokal sendi; pada pose istirahat semua rotasi nol,
sehingga sumbu lokal sama dengan sumbu badan.
"""

import numpy as np
from scipy.spatial.transform import Rotation

import properti

PI = np.pi
TAU = 2 * np.pi
Y = np.array([0.0, 1.0, 0.0])


def _n(a):
    a = np.asarray(a, float)
    return a / max(np.linalg.norm(a), 1e-9)


def _halus(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


class Kerangka:
    """nama, induk (nomor, -1 untuk akar), pos (J,3), ujung (J,3), rantai [{peran, sisi, urut, sendi}]"""

    def __init__(self, nama, induk, pos, ujung, rantai, v, idx, bobot, depan):
        self.nama, self.induk = nama, induk
        self.pos, self.ujung, self.rantai = pos, ujung, rantai
        self.J = len(nama)
        lompat = max(1, len(v) // 2500)
        self.v, self.ji, self.jw = v[::lompat], idx[::lompat], bobot[::lompat]
        self.min, self.max = v.min(0), v.max(0)
        self.ukuran = self.max - self.min
        self.S = float(self.ukuran.max())
        self.F = _n(depan)
        self.U = Y
        self.L = _n(np.cross(self.U, self.F))
        d = ujung - pos
        self.d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)

    def peran(self, *p):
        return [r for r in self.rantai if r["peran"] in p]


class Bingkai:
    """Satu frame: diisi oleh fungsi gerakan."""

    def __init__(self, k):
        self.k = k
        self.rot = np.zeros((k.J, 3))          # vektor rotasi lokal
        self.akar = np.zeros(3)                # geser akar (satuan ukuran badan)
        self.putar = np.eye(3)                 # putar seluruh badan
        self.geser = {}                        # geser lokal sendi
        self.skala = {}

    def sumbu(self, j, arah):
        a = np.cross(self.k.d[j], arah)
        if np.linalg.norm(a) < 0.25:            # tulang sejajar arah tujuan
            a = np.cross(self.k.d[j], self.k.L if abs(self.k.d[j] @ self.k.L) < 0.8 else self.k.U)
        return _n(a)

    def ke(self, j, arah, sudut):
        """Tekuk tulang sendi j ke suatu arah sebesar sudut."""
        self.rot[j] += self.sumbu(j, arah) * sudut

    def pada(self, j, sumbu, sudut):
        self.rot[j] += np.asarray(sumbu, float) * sudut


# ---------------------------------------------------------------- bahan gerakan
def langkah(b, t, amp, angkat, fase, rantai=None, tekuk=1.0):
    """Ayunan kaki. fase(r) menentukan giliran tiap kaki."""
    k = b.k
    for r in (k.peran("kaki") if rantai is None else rantai):
        s = TAU * (t + fase(r))
        maju, naik = np.sin(s), max(0.0, np.cos(s))
        j = r["sendi"]
        samping = abs(k.d[j[0]] @ k.L) > 0.6          # kaki menjulur ke samping
        b.ke(j[0], k.F, amp * maju)
        if samping:
            b.ke(j[0], k.U, angkat * naik * 0.6)
        if len(j) > 1:
            if samping:
                b.ke(j[1], k.U, angkat * naik * 0.5)
            else:
                b.ke(j[1], -k.F * r["lutut"], angkat * naik * tekuk * 1.4)
        if len(j) > 2 and not samping:
            b.ke(j[2], k.F * r["lutut"], angkat * naik * tekuk * 0.5)


def gelombang(b, t, amp, panjang=1.0, arah=None, peran=("leher", "ekor"), tumbuh=0.7):
    """Gelombang berjalan sepanjang badan: sudut tiap sendi dihitung eksak."""
    k = b.k
    arah = k.L if arah is None else arah
    sumbu = _n(np.cross(k.F, arah))
    depan = k.pos @ k.F
    lo, hi = k.ujung @ k.F, k.pos @ k.F
    hi, lo = max(hi.max(), lo.max()), min(hi.min(), lo.min())
    rentang = max(hi - lo, 1e-6)

    def sudut(j):
        s = (hi - (depan[j] + k.ujung[j] @ k.F) / 2) / rentang        # 0 kepala .. 1 ekor
        besar = amp * (1 - tumbuh + tumbuh * s)
        return besar * np.sin(TAU * (t - s * panjang))

    for r in k.peran(*peran):
        lalu = 0.0
        for j in r["sendi"]:
            kini = sudut(j)
            b.pada(j, sumbu, kini - lalu)
            lalu = kini


def rantai_ayun(b, t, peran, arah, amp, lag=0.12, fase=lambda r: 0.0, dasar=0.0, kali=1):
    for r in b.k.peran(*peran):
        for n, j in enumerate(r["sendi"]):
            b.ke(j, arah(r) if callable(arah) else arah,
                 (dasar if not n else dasar * 0.3) + amp * np.sin(TAU * (t * kali - n * lag + fase(r))))


def kepak(b, t, amp, dasar=0.0, lag=0.13, kali=1):
    for r in b.k.peran("sayap"):
        lalu = 0.0
        for n, j in enumerate(r["sendi"]):
            kini = dasar + amp * np.sin(TAU * (t * kali - n * lag))
            keluar = _n([b.k.d[j][0], 0, b.k.d[j][2]]) if abs(b.k.d[j] @ b.k.U) < 0.9 else b.k.L * r["sisi"]
            sumbu = _n(np.cross(keluar, b.k.U))
            b.pada(j, sumbu, kini - lalu * 0.75)
            lalu = kini


def kepala(b, turun, goyang=0.0, t=0.0, kali=1):
    for r in b.k.peran("leher"):
        for n, j in enumerate(r["sendi"]):
            bagi = turun / len(r["sendi"])
            b.ke(j, -b.k.U, bagi)
            b.ke(j, b.k.L, goyang * np.sin(TAU * (t * kali - 0.1 * n)) / len(r["sendi"]))


def ekor(b, t, amp, arah=None, kali=1, dasar=0.0):
    rantai_ayun(b, t, ("ekor",), b.k.L if arah is None else arah, amp, lag=0.14, kali=kali, dasar=dasar)


def lompat(t, tinggi):
    """(ketinggian, jongkok) untuk satu lompatan."""
    u = np.clip((t - 0.25) / 0.5, 0, 1)
    jongkok = np.sin(PI / 2 * t / 0.25) if t < 0.25 else (np.sin(PI * (t - 0.75) / 0.25) * 0.8 if t > 0.75 else 0.0)
    return tinggi * 4 * u * (1 - u), max(jongkok, 0.0) if not 0 < u < 1 else 0.0


def jongkok_kaki(b, besar):
    for r in b.k.peran("kaki"):
        j = r["sendi"]
        if abs(b.k.d[j[0]] @ b.k.L) > 0.6:
            b.ke(j[0], b.k.U, besar * 0.5)
            if len(j) > 1:
                b.ke(j[1], -b.k.U, besar * 0.9)
        else:
            b.ke(j[0], b.k.F * r["lutut"], besar * 0.6)
            if len(j) > 1:
                b.ke(j[1], -b.k.F * r["lutut"], besar * 1.2)
            if len(j) > 2:
                b.ke(j[2], b.k.F * r["lutut"], besar * 0.6)


def _giliran(pola):
    return lambda r: pola.get((r["urut"], 1 if r["sisi"] >= 0 else -1), 0.0)


JALAN = _giliran({(1, 1): 0.0, (0, 1): -0.25, (1, -1): -0.5, (0, -1): -0.75})
TROT = _giliran({(0, 1): 0.0, (1, -1): 0.0, (1, 1): 0.5, (0, -1): 0.5})
CANTER = _giliran({(1, -1): 0.0, (1, 1): -0.3, (0, -1): -0.3, (0, 1): -0.55})
GALLOP = _giliran({(1, 1): 0.0, (1, -1): -0.1, (0, 1): -0.5, (0, -1): -0.6})


def silang(r):
    """Langkah berselang-seling untuk 6, 8, atau banyak kaki."""
    return 0.5 * ((r["urut"] + (r["sisi"] > 0)) % 2) + 0.04 * r["urut"]


def gelombang_kaki(r):
    return -0.14 * r["urut"] + (0.5 if r["sisi"] > 0 else 0.0)


# ---------------------------------------------------------------- daftar gerakan hewan
# tiap entri: (detik, jumlah frame, cara menapak, fungsi(b, t, keluarga))
G = {}


def gerak(nama, detik=2.0, frame=32, tapak="tanah"):
    def pasang(f):
        G[nama] = (detik, frame, tapak, f)
        return f
    return pasang


BERENANG = ("ikan", "paus", "pari", "belut")
MELATA = ("belut", "ulat")


@gerak("Idle", 3.0, 24)
def _idle(b, t, kel):
    kepala(b, 0.06 * np.sin(TAU * t), 0.25, t)
    ekor(b, t, 0.08)
    if kel in BERENANG:
        gelombang(b, t, 0.08)
        kepak(b, t, 0.15, kali=2)
    rantai_ayun(b, t, ("antena",), b.k.U, 0.08)


@gerak("Walk", 1.4, 32)
def _walk(b, t, kel):
    k = b.k
    fase = silang if kel in ("serangga", "laba", "kepiting", "lobster") else JALAN
    kuat = 0.28 if kel in ("kura",) else 0.38
    langkah(b, t, kuat, 0.4, fase)
    b.akar[1] = 0.008 * np.cos(2 * TAU * t)
    kepala(b, 0.08 * np.sin(2 * TAU * t), 0.12, t)
    ekor(b, t, 0.12)
    rantai_ayun(b, t, ("antena",), k.U, 0.12, kali=2)
    if kel in ("kadal", "katak"):
        gelombang(b, t, 0.18, 0.7)


@gerak("Run", 0.7, 24, "tanah")
def _run(b, t, kel):
    k = b.k
    fase = silang if kel in ("serangga", "laba") else TROT if kel == "kadal" else GALLOP
    if kel == "burung_darat":                          # dua kaki bergantian
        langkah(b, t, 0.55, 0.45, lambda r: 0.0 if r["sisi"] > 0 else 0.5)
    else:
        langkah(b, t, 0.62, 0.65, fase)
    b.akar[1] = 0.04 * abs(np.sin(TAU * t))
    kepala(b, 0.1 + 0.12 * np.sin(TAU * t))
    ekor(b, t, 0.18, k.U)
    rantai_ayun(b, t, ("tulang",), k.U, 0.08)
    if kel == "kadal":
        gelombang(b, t, 0.3, 0.7)


@gerak("Trot", 0.85, 28)
def _trot(b, t, kel):
    langkah(b, t, 0.45, 0.6, TROT)
    b.akar[1] = 0.022 * abs(np.sin(TAU * t))
    kepala(b, -0.1 + 0.06 * np.sin(2 * TAU * t))
    ekor(b, t, 0.15, b.k.U, 2)


@gerak("Canter", 0.8, 28, "tanah")
def _canter(b, t, kel):
    langkah(b, t, 0.55, 0.65, CANTER)
    b.akar[1] = 0.03 * max(0, np.sin(TAU * t))
    b.putar = Rotation.from_rotvec(b.k.L * 0.07 * np.sin(TAU * t)).as_matrix()
    kepala(b, 0.14 * np.sin(TAU * t))
    ekor(b, t, 0.2, b.k.U)


@gerak("Gallop", 0.6, 28, "udara")
def _gallop(b, t, kel):
    langkah(b, t, 0.75, 0.7, GALLOP)
    b.akar[1] = 0.06 * max(0, np.sin(TAU * t))
    b.putar = Rotation.from_rotvec(b.k.L * 0.1 * np.sin(TAU * t + 1)).as_matrix()
    kepala(b, 0.2 * np.sin(TAU * t))
    ekor(b, t, 0.25, b.k.U)


@gerak("Sprint", 0.5, 24, "udara")
def _sprint(b, t, kel):
    _gallop(b, t, kel)
    kepala(b, 0.25)
    rantai_ayun(b, t, ("tulang",), b.k.U, 0.14)


@gerak("Scurry", 0.45, 20)
def _scurry(b, t, kel):
    fase = silang if kel in ("serangga", "laba") else TROT
    langkah(b, t, 0.5, 0.45, fase)
    b.akar[1] = 0.012 * abs(np.sin(2 * TAU * t))
    kepala(b, 0.2)
    ekor(b, t, 0.2, kali=2)
    rantai_ayun(b, t, ("antena",), b.k.U, 0.2, kali=2)


@gerak("Stalk", 2.6, 32)
def _stalk(b, t, kel):
    jongkok_kaki(b, 0.3)
    langkah(b, t, 0.28, 0.35, JALAN)
    kepala(b, 0.45, 0.1, t)
    ekor(b, t, 0.2, dasar=0.05)


@gerak("Sit", 3.0, 16)
def _sit(b, t, kel):
    k = b.k
    miring = 0.42
    b.putar = Rotation.from_rotvec(_n(np.cross(k.F, k.U)) * miring).as_matrix()
    for r in k.peran("kaki"):
        j = r["sendi"]
        if r["urut"] == 0:
            b.ke(j[0], -k.F, miring)
        else:
            b.ke(j[0], k.F, 1.25 - miring)
            b.ke(j[1], -k.F, 1.9)
            if len(j) > 2:
                b.ke(j[2], k.F, 1.1)
    kepala(b, 0.3 + 0.04 * np.sin(TAU * t), 0.3, t)
    ekor(b, t, 0.18)


@gerak("Rest", 4.0, 16)
def _rest(b, t, kel):
    jongkok_kaki(b, 1.1)
    kepala(b, 0.35 + 0.04 * np.sin(TAU * t))
    ekor(b, t, 0.07)


@gerak("Graze", 3.0, 32)
def _graze(b, t, kel):
    kepala(b, 1.45 + 0.1 * np.sin(4 * TAU * t), 0.35, t)
    ekor(b, t, 0.22)


@gerak("Eat", 2.4, 40)
def _eat(b, t, kel):
    jongkok_kaki(b, 0.45)
    kepala(b, 1.15 + 0.14 * np.sin(6 * TAU * t), 0.12, t, kali=3)
    ekor(b, t, 0.18)


@gerak("Sniff", 2.0, 40)
def _sniff(b, t, kel):
    kepala(b, 0.9 + 0.09 * np.sin(8 * TAU * t), 0.5, t)
    ekor(b, t, 0.2, kali=3)
    rantai_ayun(b, t, ("antena",), b.k.U, 0.2, kali=3)


@gerak("Howl", 3.0, 30)
def _howl(b, t, kel):
    k = _halus(t / 0.3) - _halus((t - 0.8) / 0.2)
    kepala(b, -0.9 * k + 0.03 * np.sin(12 * PI * t) * k)
    jongkok_kaki(b, 0.08 * k)
    ekor(b, t, 0.12, b.k.U)


@gerak("Peck", 1.2, 30)
def _peck(b, t, kel):
    k = max(0.0, np.sin(2 * TAU * t)) ** 2
    kepala(b, 0.3 + 1.2 * k)
    ekor(b, t, 0.1, b.k.U, 2)


@gerak("Pounce", 1.6, 40, "lompat")
def _pounce(b, t, kel):
    tinggi, jongkok = lompat(t, 0.28)
    b.akar[1] = tinggi
    b.akar += b.k.F * 0.25 * np.sin(PI * np.clip((t - 0.25) / 0.6, 0, 1))
    jongkok_kaki(b, 0.55 * jongkok)
    u = np.clip((t - 0.25) / 0.5, 0, 1)
    if 0 < u < 1:
        for r in b.k.peran("kaki"):
            b.ke(r["sendi"][0], b.k.F if r["urut"] == 0 else -b.k.F, 0.85 * np.sin(PI * u))
        b.putar = Rotation.from_rotvec(b.k.L * 0.35 * np.cos(PI * u) * -1).as_matrix()
    ekor(b, t, 0.15, b.k.U)


def _satu_lompatan(b, t, tinggi, jauh=0.0):
    k = b.k
    naik, jongkok = lompat(t, tinggi)
    b.akar[1] = naik
    b.akar += k.F * jauh * np.sin(PI * np.clip((t - 0.25) / 0.5, 0, 1))
    jongkok_kaki(b, 0.6 * jongkok)
    u = np.clip((t - 0.25) / 0.5, 0, 1)
    if 0 < u < 1:
        for r in k.peran("kaki"):
            j = r["sendi"]
            belakang = r["urut"] >= 1 or len(k.peran("kaki")) <= 2
            b.ke(j[0], -k.F if belakang else k.F, 0.7 * np.sin(PI * u))
            if len(j) > 1 and belakang:
                b.ke(j[1], -k.F, 0.35 * np.sin(PI * u))
    kepala(b, -0.15 * np.sin(PI * u))
    ekor(b, t, 0.25, k.U)


def luruskan(b, sendi, arah, besar):
    """Putar tulang berurutan dari pangkal supaya tiap tulang mengarah ke arah tujuan (sumbu badan)."""
    k = b.k
    dunia = Rotation.identity()
    for j, tuju in zip(sendi, arah):
        d, t = k.d[j], dunia.inv().apply(_n(tuju))          # tujuan dilihat dari tulang induk
        balik = Rotation.identity()
        if d @ t < -0.5:                                    # hampir berbalik: lipat lewat sumbu samping
            sumbu = k.L - (k.L @ d) * d
            balik = Rotation.from_rotvec(_n(sumbu) * PI)
        d2 = balik.apply(d)
        a = np.cross(d2, t)
        s, c = np.linalg.norm(a), float(d2 @ t)
        sisa = Rotation.from_rotvec(a / s * np.arctan2(s, c)) if s > 1e-6 else Rotation.identity()
        putar = Rotation.from_rotvec((sisa * balik).as_rotvec() * besar)
        b.rot[j] += putar.as_rotvec()
        dunia = dunia * putar


def luruskan_tegak(b, sendi, arah, besar):
    """Seperti luruskan, tetapi punggung tiap ruas tetap menghadap ke atas (kaki katak berayun ke samping,
    tidak terbalik)."""
    k = b.k

    def bingkai(v):
        e1 = _n(v)
        e2 = _n(k.U - (k.U @ e1) * e1)
        return np.column_stack([e1, e2, np.cross(e1, e2)])

    dunia = Rotation.identity()
    for j, tuju in zip(sendi, arah):
        sasaran = Rotation.from_matrix(bingkai(tuju) @ bingkai(k.d[j]).T)
        putar = Rotation.from_rotvec((dunia.inv() * sasaran).as_rotvec() * besar)
        b.rot[j] += putar.as_rotvec()
        dunia = dunia * putar


def _kaki_katak(b, tolak, depan):
    """tolak 0..1: kaki belakang terentang ke belakang; depan 0..1: kaki depan menjulur ke depan."""
    k = b.k
    for r in k.peran("kaki"):
        s = r["sisi"]
        arah = lambda x, y, z: k.L * s * x + k.U * y + k.F * z
        if r["urut"] >= 1:
            luruskan_tegak(b, r["sendi"], [arah(0.45, -0.3, -0.85), arah(0.12, -0.25, -0.96),
                                           arah(0.1, -0.3, -0.95)], tolak)
        else:
            luruskan(b, r["sendi"], [arah(0.4, -0.65, 0.65), arah(0.05, -0.86, 0.5)], depan)


def _lompat_katak(b, t, tinggi, jauh):
    k = b.k
    u = np.clip((t - 0.22) / 0.58, 0, 1)
    ancang = np.sin(PI * t / 0.22) if t < 0.22 else np.sin(PI * (t - 0.8) / 0.2) if t > 0.8 else 0.0
    b.akar[1] = tinggi * 4 * u * (1 - u) - 0.03 * ancang
    b.akar += k.F * jauh * np.sin(PI / 2 * u) * (1 - np.clip((t - 0.84) / 0.16, 0, 1))
    if 0 < u < 1:
        _kaki_katak(b, np.sin(PI * np.clip(u * 1.15, 0, 1)) ** 0.5, np.sin(PI * np.clip(u, 0.05, 1)) ** 0.7)
        # mendongak saat menolak, menukik saat mendarat
        b.putar = Rotation.from_rotvec(-k.L * 0.5 * np.cos(PI * u) * np.sin(PI * u) ** 0.4).as_matrix()
    kepala(b, 0.05 * ancang - 0.1 * np.sin(PI * u))


@gerak("Jump", 1.5, 40, "lompat")
def _jump(b, t, kel):
    if kel == "katak":
        return _lompat_katak(b, t, 0.45, 0.45)
    _satu_lompatan(b, t, 0.4)
@gerak("Leap", 1.5, 40, "lompat")
def _leap(b, t, kel):
    if kel == "katak":
        return _lompat_katak(b, t, 0.4, 0.55)
    if kel != "kaki4":
        return _satu_lompatan(b, t, 0.3, 0.35)
    # hewan berkaki empat: ancang-ancang rendah, badan mendongak saat melompat, lalu menukik untuk mendarat
    k = b.k
    u = np.clip((t - 0.25) / 0.55, 0, 1)
    ancang = np.sin(PI * t / 0.25) if t < 0.25 else np.sin(PI * (t - 0.8) / 0.2) * 0.8 if t > 0.8 else 0.0
    b.akar[1] = 0.42 * 4 * u * (1 - u) - 0.07 * ancang
    b.akar += k.F * 0.45 * np.sin(PI / 2 * u) * (1 - np.clip((t - 0.85) / 0.15, 0, 1))
    jongkok_kaki(b, 0.9 * ancang)
    if 0 < u < 1:
        ayun = np.sin(PI * u) ** 0.6
        for r in k.peran("kaki"):
            j, depan = r["sendi"], r["urut"] == 0
            b.ke(j[0], k.F if depan else -k.F, (1.0 if depan else 1.15) * ayun)
            if len(j) > 1:
                b.ke(j[1], k.F if depan else -k.F, (0.35 if depan else 0.55) * ayun)
        b.putar = Rotation.from_rotvec(-k.L * 0.42 * np.cos(PI * u) * np.sin(PI * u) ** 0.35).as_matrix()
    kepala(b, -0.2 * np.sin(PI * u))
    ekor(b, t, 0.3, k.U)


@gerak("Hop", 1.0, 30, "lompat")
def _hop(b, t, kel):
    if kel == "katak":
        return _lompat_katak(b, t, 0.2, 0.2)
    _satu_lompatan(b, t, 0.18, 0.1)
    if kel == "serangga":
        kepak(b, t, 0.5, kali=6)


@gerak("Climb", 1.8, 32, "udara")
def _climb(b, t, kel):
    k = b.k
    if kel not in ("laba", "kadal"):
        b.putar = Rotation.from_rotvec(_n(np.cross(k.F, k.U)) * PI / 2).as_matrix()
    else:
        b.putar = Rotation.from_rotvec(-k.L * PI / 2).as_matrix()
    fase = silang if kel == "laba" else TROT
    langkah(b, t, 0.4, 0.4, fase)
    b.akar[1] = 0.25 + 0.04 * np.sin(2 * TAU * t)
    ekor(b, t, 0.15)


@gerak("Cling", 3.0, 16, "udara")
def _cling(b, t, kel):
    b.putar = Rotation.from_rotvec(-b.k.L * PI / 2).as_matrix()
    b.akar[1] = 0.3
    kepala(b, -0.25, 0.4, t)
    ekor(b, t, 0.1)


@gerak("Balance", 2.0, 24)
def _balance(b, t, kel):
    k = b.k
    b.putar = Rotation.from_rotvec(k.F * 0.12 * np.sin(TAU * t)).as_matrix()
    ekor(b, t, 0.35, k.L)
    kepala(b, 0.05, -0.3, t)


@gerak("Dig", 1.0, 30)
def _dig(b, t, kel):
    k = b.k
    for r in k.peran("kaki"):
        if r["urut"] == 0:
            s = np.sin(2 * TAU * t + (PI if r["sisi"] < 0 else 0))
            b.ke(r["sendi"][0], k.F, 0.5 + 0.45 * s)
            if len(r["sendi"]) > 1:
                b.ke(r["sendi"][1], -k.F, 0.4 * max(s, 0))
    kepala(b, 0.7)
    b.putar = Rotation.from_rotvec(_n(np.cross(k.U, k.F)) * 0.14).as_matrix()
    ekor(b, t, 0.2, kali=3)


@gerak("Crawl", 2.0, 40)
def _crawl(b, t, kel):
    k = b.k
    if kel in MELATA:
        if kel == "ulat":
            gelombang(b, t, 0.35, 1.4, k.U, tumbuh=0.0)
            b.akar += k.F * 0.03 * np.sin(TAU * t)
        else:
            gelombang(b, t, 0.45, 1.2)
        return
    if kel == "gurita":
        rantai_ayun(b, t, ("tentakel",), lambda r: k.L * r["sisi"], 0.3, 0.16, lambda r: r["urut"] * 0.37)
        rantai_ayun(b, t, ("leher",), k.L, 0.06)
        return
    if kel == "bintang":
        rantai_ayun(b, t, ("tentakel",), k.F, 0.18, 0.18, lambda r: r["urut"] / 5)
        return
    fase = gelombang_kaki if kel == "lipan" else silang if len(k.peran("kaki")) > 4 else JALAN
    jongkok_kaki(b, 0.12 if kel in ("serangga", "laba", "lipan") else 0.35)
    langkah(b, t, 0.3, 0.3, fase)
    kepala(b, 0.1, 0.25, t)
    ekor(b, t, 0.15)
    if kel in ("lipan", "kadal"):
        gelombang(b, t, 0.16, 1.0)
    rantai_ayun(b, t, ("antena",), k.L, 0.18)
    rantai_ayun(b, t, ("sirip",), k.U, 0.2)


@gerak("Attach", 2.0, 24)
def _attach(b, t, kel):
    k = _halus(t / 0.4) - _halus((t - 0.8) / 0.2)
    jongkok_kaki(b, 0.75 * k)
    kepala(b, 0.4 * k)


@gerak("Sidewalk", 0.9, 28)
def _sidewalk(b, t, kel):
    k = b.k
    for r in k.peran("kaki"):
        s = TAU * (t + silang(r))
        b.ke(r["sendi"][0], k.U, 0.3 * max(0, np.cos(s)))
        b.ke(r["sendi"][1], -k.U if np.sin(s) > 0 else k.U, 0.3 * abs(np.sin(s)))
    b.akar += k.L * 0.12 * np.sin(PI * t) * np.sin(PI * t) * 2 - k.L * 0.12
    rantai_ayun(b, t, ("capit",), k.U, 0.08, kali=2)


@gerak("Pinch", 1.6, 32)
def _pinch(b, t, kel):
    k = b.k
    for r in k.peran("capit"):
        j = r["sendi"]
        angkat = 0.45 + 0.12 * np.sin(TAU * t)
        b.ke(j[0], k.U, angkat)
        jepit = max(0.0, np.sin(3 * TAU * t + (PI if r["sisi"] < 0 else 0)))
        b.ke(j[-1], k.L * -r["sisi"], 0.55 * jepit)


@gerak("Raise", 2.4, 32)
def _raise(b, t, kel):
    k = b.k
    h = _halus(t / 0.35) - _halus((t - 0.8) / 0.2)
    for r in k.peran("ekor"):
        for n, j in enumerate(r["sendi"]):
            b.pada(j, _n(np.cross(k.d[j], k.U)), 0.62 * h)
    rantai_ayun(b, t, ("capit",), k.U, 0.1, dasar=0.3 * h)


@gerak("Carry", 1.4, 32)
def _carry(b, t, kel):
    _walk(b, t, kel)
    rantai_ayun(b, t, ("antena", "capit"), b.k.U, 0.05, dasar=0.5)
    kepala(b, -0.35)


@gerak("Communicate", 2.0, 40)
def _communicate(b, t, kel):
    k = b.k
    rantai_ayun(b, t, ("antena",), k.U, 0.45, 0.2, lambda r: 0.25 * r["sisi"], 0.25, 3)
    rantai_ayun(b, t, ("antena",), k.L, 0.2, kali=2)
    kepala(b, 0.1 * np.sin(2 * TAU * t), 0.4, t, 2)


@gerak("Chirp", 1.2, 36)
def _chirp(b, t, kel):
    k = b.k
    for r in k.peran("kaki"):
        if r["urut"] >= 2:
            b.ke(r["sendi"][0], k.U, 0.2 + 0.16 * np.sin(8 * TAU * t))
    kepak(b, t, 0.18, 0.15, kali=8)
    rantai_ayun(b, t, ("antena",), k.U, 0.25, kali=2)


@gerak("Aim", 3.0, 30)
def _aim(b, t, kel):
    k = b.k
    goyang = 0.05 * np.sin(3 * TAU * t)
    kepala(b, -0.15, 0.5 * np.sin(PI * t), 0.25)
    for r in k.peran("kaki"):
        if r["urut"] == 0 and kel == "serangga":
            b.ke(r["sendi"][0], k.F, 0.55 + goyang)
            b.ke(r["sendi"][0], k.U, 0.45)
    rantai_ayun(b, t, ("capit",), k.U, 0.03, dasar=0.45)


@gerak("Grasp", 1.8, 40)
def _grasp(b, t, kel):
    k = b.k
    h = np.sin(PI * np.clip((t - 0.3) / 0.3, 0, 1))
    if kel == "gurita":
        for r in k.peran("tentakel"):
            for n, j in enumerate(r["sendi"]):
                if r["urut"] in (0, 5):
                    b.ke(j, k.F, 0.5 * _halus(np.sin(PI * t)) * (n > 0))
                    b.ke(j, k.L * -r["sisi"], 0.25 * h)
        return
    for r in k.peran("capit"):
        b.ke(r["sendi"][0], k.U, 0.3)
        b.ke(r["sendi"][-1], k.L * -r["sisi"], 0.8 * h)
    for r in k.peran("kaki"):
        if r["urut"] == 0:
            b.ke(r["sendi"][0], k.F, 0.9 * h)
            b.ke(r["sendi"][0], k.U, 0.4)


@gerak("Elytra", 2.0, 32)
def _elytra(b, t, kel):
    h = _halus(t / 0.35) - _halus((t - 0.75) / 0.25)
    for r in b.k.peran("sayap"):
        j = r["sendi"][0]
        b.ke(j, b.k.L * r["sisi"], 0.9 * h)
        b.ke(j, b.k.U, 0.55 * h)


def _terbang(b, t, kel, amp, kali, tinggi, dasar=0.0):
    k = b.k
    kepak(b, t, amp, dasar, kali=kali)
    b.akar[1] = tinggi - 0.03 * np.sin(TAU * t * kali)
    for r in k.peran("kaki"):
        j = r["sendi"]
        b.ke(j[0], -k.F, 0.7 if kel in ("burung",) else 0.2)
    ekor(b, t, 0.08, k.U, kali)


@gerak("Fly", 1.0, 40, "udara")
def _fly(b, t, kel):
    kali = 6 if kel == "serangga" else 3 if kel == "kupu" else 2
    _terbang(b, t, kel, 0.55, kali, 0.45)


gerak("Flap", 0.6, 24, "udara")(lambda b, t, kel: _terbang(b, t, kel, 0.75, 1, 0.3))


@gerak("Flutter", 1.2, 36, "udara")
def _flutter(b, t, kel):
    if kel == "tanaman":
        rantai_ayun(b, t, ("daun",), b.k.F, 0.2, 0.3, lambda r: 0.3 * r["sisi"], kali=4)
        rantai_ayun(b, t, ("daun",), b.k.L, 0.07, 0.35, lambda r: 0.15 * r["sisi"] + 0.2, kali=5)
        return
    _terbang(b, t, kel, 0.85, 2, 0.4, 0.15)
    b.akar += b.k.L * 0.08 * np.sin(TAU * t) + Y * 0.06 * np.sin(2 * TAU * t)


@gerak("Hover", 0.6, 36, "udara")
def _hover(b, t, kel):
    _terbang(b, t, kel, 0.42, 4, 0.4)
    b.akar += b.k.L * 0.02 * np.sin(TAU * t)


@gerak("Glide", 4.0, 32, "udara")
def _glide(b, t, kel):
    k = b.k
    if kel == "pari":
        kepak(b, t, 0.22)
        gelombang(b, t, 0.08, arah=k.U)
        b.akar[1] = 0.1 + 0.02 * np.sin(TAU * t)
        return
    kepak(b, t, 0.06, 0.14)
    b.akar[1] = 0.45 + 0.05 * np.sin(TAU * t)
    b.putar = Rotation.from_rotvec(k.F * 0.16 * np.sin(TAU * t)).as_matrix()


@gerak("Soar", 6.0, 48, "udara")
def _soar(b, t, kel):
    k = b.k
    kepak(b, t, 0.07, 0.24)
    b.putar = Rotation.from_rotvec(Y * TAU * t).as_matrix() @ Rotation.from_rotvec(k.F * 0.3).as_matrix()
    b.akar += np.array([np.cos(TAU * t), 0, -np.sin(TAU * t)]) * 0.15 + Y * (0.45 + 0.06 * np.sin(TAU * t))


@gerak("Land", 2.5, 48, "udara")
def _land(b, t, kel):
    k = b.k
    turun = _halus(t / 0.7)
    di_udara = 1 - _halus((t - 0.65) / 0.2)
    kepak(b, t, 0.65 * di_udara, -0.55 * (1 - di_udara) if kel == "burung" else 0.0, kali=4)
    b.akar[1] = 0.55 * (1 - turun)
    b.putar = Rotation.from_rotvec(_n(np.cross(k.F, k.U)) * 0.3 * np.sin(PI * turun)).as_matrix()


@gerak("Perch", 3.0, 24)
def _perch(b, t, kel):
    k = b.k
    for r in k.peran("sayap"):
        kepak_rapat = -0.75 if kel == "burung" else 0.7 if kel == "kupu" else 0.0
        b.pada(r["sendi"][0], _n(np.cross(k.L * r["sisi"], k.U)), kepak_rapat + 0.04 * np.sin(TAU * t))
    kepala(b, 0.1 * np.sin(2 * TAU * t), 0.6 * np.sign(np.sin(2 * TAU * t)), 0.25)
    ekor(b, t, 0.1, k.U, 2)


@gerak("Fold", 2.4, 32, "tanah")
def _fold_sayap(b, t, kel):
    h = _halus(t / 0.4) - _halus((t - 0.75) / 0.25)
    for r in b.k.peran("sayap"):
        for n, j in enumerate(r["sendi"]):
            sumbu = _n(np.cross(b.k.L * r["sisi"], b.k.U))
            b.pada(j, sumbu, (-1.1 if n == 0 else 2.2 if n == 1 else -2.0) * h)


@gerak("Hang", 3.0, 24, "udara")
def _hang(b, t, kel):
    k = b.k
    _fold_sayap(b, 0.5, kel)
    b.putar = Rotation.from_rotvec(k.F * (PI + 0.08 * np.sin(TAU * t))).as_matrix()
    b.akar[1] = 0.35


@gerak("Turn", 2.5, 40)
def _turn(b, t, kel):
    b.putar = Rotation.from_rotvec(Y * TAU * _halus(t)).as_matrix()
    if kel in BERENANG:
        gelombang(b, t, 0.3, arah=b.k.U if kel == "paus" else b.k.L)
    elif kel == "burung":
        kepak(b, t, 0.3, kali=3)
        b.akar[1] = 0.35
    elif b.k.peran("kaki"):
        langkah(b, t * 3 % 1, 0.2, 0.3, silang if kel == "lipan" else JALAN)


@gerak("Waddle", 1.3, 32)
def _waddle(b, t, kel):
    k = b.k
    langkah(b, t, 0.26, 0.28, lambda r: 0.0 if r["sisi"] > 0 else 0.5)
    b.putar = Rotation.from_rotvec(k.F * 0.14 * np.sin(TAU * t)).as_matrix()
    kepala(b, 0.06 * np.sin(2 * TAU * t))
    ekor(b, t, 0.2, k.L, 2)


@gerak("Swim", 1.4, 36, "udara")
def _swim(b, t, kel):
    k = b.k
    b.akar[1] = 0.2 + 0.02 * np.sin(TAU * t)
    if kel in ("ikan", "belut"):
        gelombang(b, t, 0.42 if kel == "belut" else 0.34, 1.1 if kel == "belut" else 0.75,
                  tumbuh=0.8)
        rantai_ayun(b, t, ("sirip",), k.F, 0.2, kali=2)
    elif kel == "paus":
        gelombang(b, t, 0.3, 0.7, k.U, tumbuh=0.85)
        rantai_ayun(b, t, ("sirip",), k.U, 0.2)
    elif kel == "katak":
        u = (t % 1.0)
        tendang = _halus(u / 0.35) if u < 0.35 else 1 - _halus((u - 0.45) / 0.5)
        _kaki_katak(b, float(tendang), 0.35 + 0.25 * float(tendang))
        b.akar += k.F * 0.06 * np.sin(TAU * (t - 0.2))
        kepala(b, -0.12)
    elif kel == "gurita":
        rantai_ayun(b, t, ("tentakel",), lambda r: k.L * r["sisi"], 0.32, 0.18)
        b.akar[1] += 0.06 * np.sin(TAU * t)
    elif kel == "lobster":
        gelombang(b, t, 0.14, arah=k.U, peran=("ekor",))
        langkah(b, t * 2 % 1, 0.3, 0.2, gelombang_kaki)
    else:
        langkah(b, t, 0.55, 0.35, TROT if kel == "kura" else silang if kel == "laba" else JALAN, tekuk=0.6)
        gelombang(b, t, 0.22, 0.8)
        kepala(b, -0.2)


@gerak("Paddle", 1.2, 32, "udara")
def _paddle(b, t, kel):
    k = b.k
    b.akar[1] = 0.2
    if kel == "kura":
        for r in k.peran("kaki"):
            s = np.sin(TAU * t + (0 if r["urut"] == 0 else PI))
            b.ke(r["sendi"][0], k.F, 0.55 * s)
            b.ke(r["sendi"][1], k.U, 0.2 * np.cos(TAU * t))
        kepala(b, -0.1)
    else:
        rantai_ayun(b, t, ("sirip",), k.L, 0.7, 0.1, lambda r: 0.0, kali=2)
        gelombang(b, t, 0.08)


@gerak("Cruise", 1.0, 28, "udara")
def _cruise(b, t, kel):
    b.akar[1] = 0.2
    gelombang(b, t, 0.2, 0.6, tumbuh=0.9)


@gerak("Burst", 0.45, 20, "udara")
def _burst(b, t, kel):
    b.akar[1] = 0.2
    gelombang(b, t, 0.55, 0.8, tumbuh=0.85)
    rantai_ayun(b, t, ("sirip",), -b.k.F, 0.1, dasar=0.6)


@gerak("Chase", 1.2, 32, "udara")
def _chase(b, t, kel):
    k = b.k
    b.akar[1] = 0.2 + 0.03 * np.sin(2 * TAU * t)
    b.putar = Rotation.from_rotvec(Y * 0.35 * np.sin(TAU * t)).as_matrix()
    gelombang(b, 2 * t % 1, 0.4, 0.8)
    for r in k.peran("rahang"):
        b.ke(r["sendi"][0], -k.U, 0.3 + 0.25 * np.sin(2 * TAU * t))


@gerak("Bite", 1.0, 30, "udara")
def _bite(b, t, kel):
    k = b.k
    buka = np.sin(PI * np.clip(t / 0.55, 0, 1))
    b.akar[1] = 0.2
    b.akar += k.F * 0.12 * np.sin(PI * np.clip((t - 0.25) / 0.45, 0, 1))
    for r in k.peran("rahang"):
        b.ke(r["sendi"][0], -k.U, 0.7 * buka)
    kepala(b, -0.25 * buka)
    gelombang(b, t, 0.18, peran=("ekor",))


@gerak("Bury", 3.0, 32, "bebas")
def _bury(b, t, kel):
    h = _halus(t / 0.4) - _halus((t - 0.8) / 0.2)
    kepak(b, t, 0.3 * h, -0.1 * h, kali=6)
    b.akar[1] = -0.035 * h


@gerak("Dive", 2.5, 40, "udara")
def _dive(b, t, kel):
    k = b.k
    menukik = np.sin(TAU * t)
    b.putar = Rotation.from_rotvec(_n(np.cross(k.U, k.F)) * 0.75 * np.cos(TAU * t)).as_matrix()
    b.akar[1] = 0.3 + 0.2 * menukik
    if kel == "paus":
        gelombang(b, 2 * t % 1, 0.28, 0.7, k.U)
    else:
        langkah(b, 3 * t % 1, 0.4, 0.2, lambda r: 0.0 if r["sisi"] > 0 else 0.5)
        for r in k.peran("sayap"):
            b.ke(r["sendi"][0], k.U, 0.3 * np.sin(3 * TAU * t))


@gerak("Surface", 3.0, 40, "udara")
def _surface(b, t, kel):
    k = b.k
    b.akar[1] = 0.1 + 0.4 * np.sin(PI * t) ** 2
    b.putar = Rotation.from_rotvec(_n(np.cross(k.F, k.U)) * 0.5 * np.sin(TAU * t)).as_matrix()
    gelombang(b, 2 * t % 1, 0.24, 0.7, k.U)


@gerak("Haul", 2.0, 32)
def _haul(b, t, kel):
    k = b.k
    s = np.sin(TAU * t)
    for r in k.peran("kaki"):
        if r["urut"] == 0:
            b.ke(r["sendi"][0], k.F, 0.5 * s)
    gelombang(b, t, 0.18, 0.8, k.U)
    b.akar += k.F * 0.03 * np.sin(TAU * t)
    b.akar[1] = 0.015 * max(s, 0)


@gerak("Undulate", 1.6, 40)
def _undulate(b, t, kel):
    gelombang(b, t, 0.5, 1.2, tumbuh=0.4)


@gerak("Slither", 1.6, 40)
def _slither(b, t, kel):
    gelombang(b, t, 0.62, 1.5, tumbuh=0.45)
    b.akar += b.k.L * 0.02 * np.sin(TAU * t)


@gerak("Coil", 3.0, 36)
def _coil(b, t, kel):
    h = _halus(t / 0.45) - _halus((t - 0.8) / 0.2)
    k = b.k
    sumbu = _n(np.cross(k.F, k.L))
    for r in k.peran("ekor"):
        for j in r["sendi"]:
            b.pada(j, sumbu, -0.78 * h)
    for r in k.peran("leher"):
        for n, j in enumerate(r["sendi"]):
            b.ke(j, k.U, 0.55 * h if n in (1, 2) else -0.35 * h if n > 3 else 0.0)


@gerak("Strike", 1.4, 42)
def _strike(b, t, kel):
    k = b.k
    siap = _halus(t / 0.4) - _halus((t - 0.45) / 0.1)
    hantam = np.sin(PI * np.clip((t - 0.45) / 0.3, 0, 1))
    for r in k.peran("leher"):
        for n, j in enumerate(r["sendi"]):
            if n < 3:
                b.ke(j, k.U, 0.42 * siap + 0.1 * hantam)
            else:
                b.ke(j, -k.U, 0.3 * siap)
            b.ke(j, k.L, 0.22 * siap * (-1) ** n)
    b.akar += k.F * 0.16 * hantam
    gelombang(b, t, 0.2, peran=("ekor",))


@gerak("Burrow", 2.0, 40, "bebas")
def _burrow(b, t, kel):
    k = b.k
    h = _halus(t / 0.6) - _halus((t - 0.85) / 0.15)
    gelombang(b, 2 * t % 1, 0.4, 1.2)
    b.putar = Rotation.from_rotvec(_n(np.cross(k.U, k.F)) * 0.45 * h).as_matrix()
    b.akar[1] = -0.14 * h
    b.akar += k.F * 0.1 * h


@gerak("Contract", 2.0, 32)
def _contract(b, t, kel):
    h = np.sin(PI * t) ** 2
    if kel == "anemon":
        rantai_ayun(b, t, ("tentakel",), lambda r: -b.k.U, 0.03, dasar=0.0)
        for r in b.k.peran("tentakel"):
            for n, j in enumerate(r["sendi"]):
                b.ke(j, b.k.L * -r["sisi"], 0.45 * h)
            b.skala[r["sendi"][0]] = np.full(3, 1 - 0.45 * h)
        return
    for r in b.k.peran("leher", "ekor"):
        for j in r["sendi"]:
            b.geser[j] = -(b.k.pos[j] - b.k.pos[b.k.induk[j]]) * 0.28 * h


@gerak("Extend", 2.0, 32)
def _extend(b, t, kel):
    h = np.sin(PI * t) ** 2
    for r in b.k.peran("leher", "ekor"):
        for j in r["sendi"]:
            b.geser[j] = (b.k.pos[j] - b.k.pos[b.k.induk[j]]) * 0.3 * h


@gerak("Curl", 3.0, 36)
def _curl(b, t, kel):
    h = _halus(t / 0.45) - _halus((t - 0.75) / 0.25)
    k = b.k
    for r in k.peran("leher", "ekor"):
        for j in r["sendi"]:
            b.pada(j, _n(np.cross(k.d[j], -k.U)), 0.52 * h)
    jongkok_kaki(b, 0.5 * h)


@gerak("Flick", 0.9, 30)
def _flick(b, t, kel):
    k = b.k
    h = np.sin(PI * np.clip(t / 0.35, 0, 1))
    if kel == "lobster":
        for r in k.peran("ekor"):
            for j in r["sendi"]:
                b.pada(j, _n(np.cross(k.d[j], -k.U)), 0.45 * h)
        b.akar += -k.F * 0.2 * np.sin(PI * np.clip(t / 0.7, 0, 1))
        b.akar[1] = 0.08 * h
    else:
        kepala(b, -0.2 * h)
        for r in k.peran("leher"):
            b.skala[r["sendi"][-1]] = np.ones(3) * (1 + 0.35 * h)


@gerak("Retract", 3.0, 32)
def _retract(b, t, kel):
    h = _halus(t / 0.35) - _halus((t - 0.7) / 0.3)
    anggota = b.k.peran("leher", "ekor", "kaki", "tentakel")
    for r in anggota:
        if kel == "gurita" and r["peran"] != "tentakel":
            continue
        b.skala[r["sendi"][0]] = np.full(3, 1 - (0.62 if r["peran"] != "kaki" else 0.45) * h)


@gerak("Jet", 1.2, 36, "udara")
def _jet(b, t, kel):
    k = b.k
    sembur = np.sin(PI * np.clip(t / 0.4, 0, 1))
    b.akar[1] = 0.15 + 0.25 * (_halus(t / 0.4) - _halus((t - 0.4) / 0.6))
    for r in k.peran("tentakel"):
        for j in r["sendi"]:
            b.ke(j, k.L * -r["sisi"], 0.2 * sembur)
    for r in k.peran("leher"):
        b.skala[r["sendi"][0]] = np.array([1 - 0.12 * sembur, 1 + 0.08 * sembur, 1 - 0.12 * sembur])


@gerak("Wiggle", 1.4, 36, "udara")
def _wiggle(b, t, kel):
    b.akar[1] = 0.15
    rantai_ayun(b, t, ("tentakel",), b.k.L, 0.4, 0.22, lambda r: r["urut"] * 0.21, kali=2)
    rantai_ayun(b, t, ("tentakel",), b.k.F, 0.2, 0.2, lambda r: r["urut"] * 0.4)


@gerak("Reach", 2.4, 36)
def _reach(b, t, kel):
    k = b.k
    h = np.sin(PI * t) ** 2
    if kel == "lengan_robot":
        for r in k.peran("lengan_robot"):
            for n, j in enumerate(r["sendi"]):
                b.pada(j, [0, 0, 1], (0.0, 0.55, -0.75, -0.35)[min(n, 3)] * h)
        return
    if kel == "bintang":
        for r in k.peran("tentakel"):
            for n, j in enumerate(r["sendi"]):
                b.ke(j, k.F, 0.4 * h * (r["urut"] == 0))
        return
    for r in k.peran("tentakel"):
        if r["urut"] in (0, 5):
            for j in r["sendi"]:
                b.ke(j, k.L * r["sisi"], 0.16 * h)
                b.ke(j, k.U, 0.34 * h)


@gerak("Pulse", 1.6, 40, "udara")
def _pulse(b, t, kel):
    k = b.k
    s = np.sin(TAU * t)
    b.akar[1] = 0.2 + 0.07 * np.sin(TAU * t - 1.4)
    for r in k.peran("tepi"):
        for n, j in enumerate(r["sendi"]):
            b.ke(j, -k.U, 0.3 * s if n else 0.18 * s)
    for r in k.peran("payung"):
        b.skala[r["sendi"][0]] = np.array([1 - 0.1 * s, 1 + 0.12 * s, 1 - 0.1 * s])
    rantai_ayun(b, t, ("tentakel",), lambda r: k.L * r["sisi"], 0.14, 0.2)


@gerak("Drift", 6.0, 40, "udara")
def _drift(b, t, kel):
    k = b.k
    b.akar[1] = 0.25 + 0.05 * np.sin(TAU * t)
    b.akar += k.L * 0.14 * np.sin(TAU * t)
    b.putar = Rotation.from_rotvec(k.F * 0.14 * np.cos(TAU * t)).as_matrix()
    rantai_ayun(b, t, ("tentakel",), k.L, 0.16, 0.2, lambda r: r["urut"] * 0.2, kali=2)


@gerak("Sway", 3.0, 36)
def _sway(b, t, kel):
    k = b.k
    if kel == "tanaman":
        rantai_ayun(b, t, ("batang",), k.L, 0.045, 0.1)
        rantai_ayun(b, t, ("daun",), k.L, 0.08, 0.16, lambda r: 0.1 * r["sisi"])
    else:
        rantai_ayun(b, t, ("tentakel",), k.L, 0.24, 0.18, lambda r: r["urut"] * 0.11)
        rantai_ayun(b, t, ("tentakel",), k.F, 0.12, 0.18, lambda r: r["urut"] * 0.29)


@gerak("Rotate", 4.0, 48)
def _rotate_lengan(b, t, kel):
    b.putar = Rotation.from_rotvec(Y * TAU * t).as_matrix()


@gerak("Grip", 1.8, 32)
def _grip(b, t, kel):
    h = np.sin(PI * t) ** 2
    for r in b.k.peran("lengan_robot"):
        b.pada(r["sendi"][-1], [0, 0, 1], 0.6 * h)
        b.skala[r["sendi"][-1]] = np.array([1 - 0.25 * h, 1.0, 1.0])


# ---------------------------------------------------------------- penyelesaian
def _dunia(k, b):
    """Rotasi global, posisi, dan skala tiap sendi untuk satu bingkai."""
    lokal = Rotation.from_rotvec(b.rot).as_matrix()
    R = np.zeros((k.J, 3, 3))
    P = np.zeros((k.J, 3))
    S = np.ones((k.J, 3, 3))
    geser = np.zeros((k.J, 3))
    for j in range(k.J):
        i = k.induk[j]
        skala = np.diag(b.skala.get(j, np.ones(3)))
        if i < 0:
            lokal[j] = b.putar @ lokal[j]
            geser[j] = k.pos[j] + b.akar * k.S
            R[j], P[j], S[j] = lokal[j], geser[j], skala
        else:
            geser[j] = k.pos[j] - k.pos[i] + b.geser.get(j, 0)
            M = R[i] @ S[i]
            P[j] = P[i] + M @ geser[j]
            R[j], S[j] = R[i] @ lokal[j], S[i] @ skala
    return lokal, geser, R @ S, P


def _kulit(k, M, P):
    hasil = np.zeros_like(k.v)
    for c in range(4):
        j = k.ji[:, c]
        hasil += k.jw[:, c, None] * (np.einsum("nij,nj->ni", M[j], k.v - k.pos[j]) + P[j])
    return hasil


def rekam(k, nama, detik, n, tapak, isi):
    """isi(b, t) mengisi satu bingkai. Hasil: klip siap ditulis ke GLB."""
    rot = np.zeros((n + 1, k.J, 4))
    geser = np.zeros((n + 1, k.J, 3))
    skala = np.ones((n + 1, k.J, 3))
    bingkai = []
    for i in range(n + 1):
        b = Bingkai(k)
        isi(b, i / n)
        bingkai.append(b)
        lokal, g, M, P = _dunia(k, b)
        if tapak != "bebas":
            naik = -_kulit(k, M, P)[:, 1].min()
            if tapak == "udara" or (tapak == "lompat" and 0.2 < i / n < 0.8):
                naik = max(naik, 0.0)
            g[0, 1] += naik
        q = Rotation.from_matrix(lokal).as_quat()
        if i:
            q[np.sum(q * rot[i - 1], axis=1) < 0] *= -1
        rot[i], geser[i] = q, g
        for j, s in b.skala.items():
            skala[i, j] = s
    return dict(nama=nama, waktu=np.linspace(0, detik, n + 1), rot=rot, geser=geser,
                skala=skala if any(b.skala for b in bingkai) else None, properti=())


def klip_diam(k):
    return rekam(k, "Original", 1.0, 1, "bebas", lambda b, t: None)


def klip_hewan(k, keluarga, daftar):
    hasil = [klip_diam(k)]
    for nama in daftar:
        detik, n, tapak, f = G[nama]
        hasil.append(rekam(k, nama, detik, n, tapak, lambda b, t: f(b, t % 1.0 if t < 1 else 1.0, keluarga)))
    return hasil
