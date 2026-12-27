"""Database karakter Astra (data/astra_karakter.json): warna, corak, mata, dan jumlah kepala dari gambar konsep.

Diterapkan setelah model dibentuk dari foto dan proporsinya disesuaikan. Bentuk tetap dari foto; yang
diambil dari acuan hanya warna tiap bagian, corak, dan (untuk manusia) jumlah kepala."""
import json
import os

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

MAKS_WARNA = 64          # kapasitas atlas palet (8 × 8)


def muat():
    di_sini = os.path.dirname(os.path.abspath(__file__))
    for jalur in ("astra_karakter.json", os.path.join(di_sini, "..", "data", "astra_karakter.json")):
        if os.path.exists(jalur):
            with open(jalur, encoding="utf-8") as f:
                return json.load(f)
    return None


def cari(kode):
    data = muat() if kode else None
    return next((k for k in data["karakter"] if k["kode"] == kode), None) if data else None


def cocok(acuan, manusia):
    """Apakah acuan ini bisa dipakai pada mesin manusia / mesin hewan."""
    if manusia:
        return acuan["bentuk"] == "manusia" or bool(acuan.get("juga_manusia"))
    return acuan["bentuk"] == "hewan"


def _rgb(teks):
    return np.array([int(teks[i:i + 2], 16) for i in (1, 3, 5)], float)


def _pilih(warna, *nama, gelap=1.0):
    """Warna pertama yang tersedia di antara nama-nama bagian."""
    for n in nama:
        if n in warna:
            return _rgb(warna[n]) * gelap
    return None


def _normal(v, q):
    n = np.cross(v[q[:, 2]] - v[q[:, 0]], v[q[:, 3]] - v[q[:, 1]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _pasang(b, warna_muka):
    """Jadikan warna per muka sebagai palet baru."""
    bulat = np.clip(np.round(warna_muka), 0, 255).astype(np.int32)
    palet, label = np.unique(bulat, axis=0, return_inverse=True)
    if len(palet) > MAKS_WARNA:
        raise ValueError("Palet acuan terlalu banyak warna.")
    b["palet"], b["label"] = palet.astype(float), label.ravel()


# ---------------------------------------------------------------- manusia
def _manusia(b, warna):
    v, q = np.asarray(b["v"], float), np.asarray(b["q"])
    asli = np.asarray(b["palet"], float)[np.asarray(b["label"])]
    pusat = v[q].mean(axis=1)
    P = b["P"]
    pinggang = float(P["perut"][1])
    kulit = _pilih(warna, "kulit", "badan")
    hasil = asli.copy()
    for i, kn in enumerate(b["kunci"]):
        jenis = kn[0] if isinstance(kn, tuple) else kn
        c = None
        if jenis in ("wajah", "hidung", "telinga", "moncong"):
            c = kulit
        elif jenis == "leher":
            c = kulit * 0.93
        elif jenis == "cuping":
            c = kulit * 0.62
        elif jenis == "mulut":
            c = kulit * 0.58
        elif jenis == "rambut":
            c = _pilih(warna, "rambut", "kepala", "badan")
        elif jenis == "alis":
            c = _pilih(warna, "rambut", "badan", gelap=0.75)
        elif jenis == "mata":
            c = _pilih(warna, "mata")
        elif jenis in ("lempeng", "tulang", "cakar") and "sayap" in warna and \
                str(kn[1]).isdigit() and b["lempeng"][int(kn[1])] == "sayap":
            c = _pilih(warna, "sayap", gelap={"lempeng": 1.0, "tulang": 0.7, "cakar": 0.4}[jenis])
        elif jenis == "badan":
            c = _pilih(warna, "celana", "badan") if pusat[i, 1] < pinggang else _pilih(warna, "baju", "badan")
        elif jenis == "kerah":
            c = _pilih(warna, "kerah") if "kerah" in warna else _pilih(warna, "baju", "badan", gelap=0.82)
        elif jenis == "tudung":
            c = _pilih(warna, "baju", "badan")
        elif jenis == "jubah":
            c = _pilih(warna, "baju", "sayap", "badan", gelap=0.72)
        elif jenis == "lengan_atas":
            c = _pilih(warna, "lengan", "baju", "badan")
        elif jenis == "lengan_bawah":
            c = _pilih(warna, "lengan_bawah", "lengan", "badan")
        elif jenis == "tangan":
            c = _pilih(warna, "tangan", "kulit", "badan")
        elif jenis == "paha":
            c = _pilih(warna, "celana", "badan")
        elif jenis == "betis":
            c = _pilih(warna, "betis", "celana", "badan")
        elif jenis == "kaki":
            c = _pilih(warna, "sepatu", "telapak", "badan")
        elif jenis in ("rok", "tabard"):
            c = _pilih(warna, "rok", "celana", "badan", gelap=1.0 if jenis == "rok" else 0.8)
        elif jenis == "sabuk":
            c = _pilih(warna, "sabuk") if "sabuk" in warna else _pilih(warna, "celana", "badan", gelap=0.8)
        elif jenis in ("sendi_bahu", "sendi_siku", "sendi_tangan"):
            c = _pilih(warna, "sendi") if "sendi" in warna else _pilih(warna, "badan", gelap=0.86)
        elif jenis in ("sendi_lutut", "sendi_kaki"):
            c = _pilih(warna, "sendi_kaki", "sendi") if ("sendi" in warna) else _pilih(warna, "badan", gelap=0.86)
        if c is not None:
            hasil[i] = c
    _pasang(b, hasil)


# ---------------------------------------------------------------- hewan
def _bagi(b, faktor):
    """Bagi muka tiap bagian tertutup menjadi n×n supaya corak punya cukup bidang (tetap tertutup rapat)."""
    v, q = np.asarray(b["v"], float), np.asarray(b["q"])
    idx, bobot = np.asarray(b["idx"]), np.asarray(b["bobot"], float)
    nj = len(b["nama"])
    padat = np.zeros((len(v), nj))
    np.add.at(padat, (np.repeat(np.arange(len(v)), idx.shape[1]), idx.ravel()), bobot.ravel())
    a = np.r_[q[:, 0], q[:, 1], q[:, 2], q[:, 3]]
    c = np.r_[q[:, 1], q[:, 2], q[:, 3], q[:, 0]]
    _, pulau = connected_components(coo_matrix((np.ones(len(a)), (a, c)), shape=(len(v), len(v))), directed=False)
    milik = pulau[q[:, 0]]
    n_pulau = {}
    for i, kn in enumerate(b["kunci"]):
        n_pulau[milik[i]] = max(n_pulau.get(milik[i], 1), faktor.get(kn, 1))

    baru_v, baru_w, q_baru, kunci, sisi = list(v), list(padat), [], [], {}

    def titik(isi_v, isi_w):
        baru_v.append(isi_v)
        baru_w.append(isi_w)
        return len(baru_v) - 1

    def pinggir(i, j, k, n):                      # titik ke-k (dari i) pada rusuk i–j, dipakai bersama
        if k == 0:
            return int(i)
        if k == n:
            return int(j)
        lo, hi, kl = (i, j, k) if i < j else (j, i, n - k)
        kunci_sisi = (int(lo), int(hi), kl, n)
        if kunci_sisi not in sisi:
            t = kl / n
            sisi[kunci_sisi] = titik(v[lo] * (1 - t) + v[hi] * t, padat[lo] * (1 - t) + padat[hi] * t)
        return sisi[kunci_sisi]

    for m, muka in enumerate(q):
        n = n_pulau[milik[m]]
        if n == 1:
            q_baru.append(list(muka))
            kunci.append(b["kunci"][m])
            continue
        p0, p1, p2, p3 = (int(x) for x in muka)
        kisi = [[0] * (n + 1) for _ in range(n + 1)]
        for r in range(n + 1):
            for s in range(n + 1):
                if r == 0:
                    kisi[r][s] = pinggir(p0, p1, s, n)
                elif r == n:
                    kisi[r][s] = pinggir(p3, p2, s, n)
                elif s == 0:
                    kisi[r][s] = pinggir(p0, p3, r, n)
                elif s == n:
                    kisi[r][s] = pinggir(p1, p2, r, n)
                else:
                    t, u = r / n, s / n
                    cp = [(1 - t) * (1 - u), (1 - t) * u, t * u, t * (1 - u)]
                    kisi[r][s] = titik(sum(k * v[p] for k, p in zip(cp, muka)),
                                       sum(k * padat[p] for k, p in zip(cp, muka)))
        for r in range(n):
            for s in range(n):
                q_baru.append([kisi[r][s], kisi[r][s + 1], kisi[r + 1][s + 1], kisi[r + 1][s]])
                kunci.append(b["kunci"][m])

    padat = np.array(baru_w)
    k = max(idx.shape[1], 1)
    urut = np.argsort(-padat, axis=1)[:, :k]
    w = np.take_along_axis(padat, urut, axis=1)
    b["v"], b["q"], b["kunci"] = np.array(baru_v), np.array(q_baru, dtype=q.dtype), kunci
    b["idx"] = urut.astype(idx.dtype)
    b["bobot"] = (w / np.maximum(w.sum(1, keepdims=True), 1e-9)).astype(np.asarray(b["bobot"]).dtype)


def _acak(sel, benih):
    """Angka 0..1 yang tetap untuk tiap sel kisi (N,3)."""
    x = (sel * np.array([127.1, 311.7, 74.7])).sum(-1) + benih * 53.3
    return np.modf(np.abs(np.sin(x) * 43758.5453))[0]


def _butir(titik, ukuran, benih=1):
    """Jarak ke dua pusat butir terdekat (kisi acak 3D), dalam satuan ukuran sel."""
    g = titik / ukuran
    dasar = np.floor(g)
    d = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                sel = dasar + [dx, dy, dz]
                pusat = sel + np.stack([_acak(sel, benih + i) for i in range(3)], axis=-1)
                d.append(np.linalg.norm(g - pusat, axis=-1))
    d = np.sort(np.array(d), axis=0)
    return d[0], d[1]


def _corak(jenis, pusat, normal, kunci, L, lantai):
    """Muka mana yang berwarna corak."""
    x, y, z = pusat[:, 0] / L, (pusat[:, 1] - lantai) / L, pusat[:, 2] / L
    x = np.abs(x)                                             # corak simetris kiri-kanan
    ada = lambda *n: np.isin(kunci, n)
    atas = normal[:, 1] > -0.35
    badan = ada("badan", "leher", "tempurung") & atas
    kaki, ekor, kepala = ada("kaki"), ada("ekor"), ada("kepala") & (normal[:, 1] > 0.15) & (normal[:, 2] < 0.75)
    if jenis == "loreng":
        fase = z * 6.5 + 0.22 * np.sin(y * 13) + 0.12 * np.sin(x * 21)
        return (badan & (np.mod(fase, 1) < 0.3)) | (ekor & (np.mod(z * 12, 1) < 0.4)) | \
            (kaki & (np.mod(y * 10, 1) < 0.26)) | (kepala & (np.mod(x * 13 + 0.25, 1) < 0.3))
    titik = np.c_[x, y, z]
    if jenis == "bintik":
        d1, _ = _butir(titik, 0.14)
        return (badan | kaki | ada("leher")) & (d1 < 0.43) & atas
    if jenis == "belang":
        d1, _ = _butir(titik, 0.36, 7)
        return (badan | kepala | ada("kaki") & (y > 0.3)) & (d1 < 0.62)
    if jenis == "tempurung":
        d1, d2 = _butir(titik, 0.2, 3)
        return (ada("tempurung") | (badan | ekor) & (normal[:, 1] > -0.1)) & (d2 - d1 < 0.2)
    return np.zeros(len(kunci), bool)


def _hewan(b, acuan):
    warna, corak = acuan["warna"], acuan.get("corak")
    if corak:
        _bagi(b, {"badan": 3, "tempurung": 3, "ekor": 3, "leher": 3, "kepala": 2, "kaki": 2})
    v, q = np.asarray(b["v"], float), np.asarray(b["q"])
    kunci = np.array([str(k) for k in b["kunci"]])
    pusat, normal = v[q].mean(axis=1), _normal(v, q)
    if corak:                                   # muka hasil pembagian: warna asal dari muka induknya
        asli = np.tile(_rgb(warna["badan"]), (len(q), 1))
    else:
        asli = np.asarray(b["palet"], float)[np.asarray(b["label"])]
    hasil = asli.copy()
    terang_mata = "mata" in warna and _rgb(warna["mata"]).mean() > 150
    nada = {"taring": [232, 224, 204], "lidah": [170, 60, 70], "duri": [204, 196, 182], "duri_gelap": [62, 46, 38]}
    for i, kn in enumerate(kunci):
        bawah = normal[i, 1] < -0.45
        c = None
        if kn == "badan":
            c = _pilih(warna, "perut", "badan") if bawah else _pilih(warna, "badan")
        elif kn == "leher":
            c = _pilih(warna, "perut", "badan") if bawah else _pilih(warna, "leher", "badan")
        elif kn == "kepala":
            c = _pilih(warna, "moncong", "perut", "badan") if normal[i, 1] < -0.35 else _pilih(warna, "kepala", "badan")
        elif kn == "moncong":
            c = _pilih(warna, "moncong", "perut", "kepala", "badan")
        elif kn == "muka":
            c = _pilih(warna, "muka", "perut", "badan")
        elif kn == "telinga":
            depan = normal[i, 2] > 0.45
            c = _pilih(warna, "telinga_dalam", "telinga", "badan") if depan else _pilih(warna, "telinga", "kepala", "badan")
        elif kn.startswith("sendi_"):
            c = _pilih(warna, "sendi") if "sendi" in warna else _pilih(warna, "badan", gelap=0.86)
        elif kn == "telapak":
            c = _pilih(warna, "telapak", "kaki", "badan")
        elif kn in ("kaki", "ekor", "sayap", "tempurung", "surai", "punggung", "perut", "tepi"):
            c = _pilih(warna, kn, "badan")
        elif kn == "paruh":
            c = _pilih(warna, "paruh", "moncong")
        elif kn == "mata":
            c = _pilih(warna, "mata") if "mata" in warna else np.array([30.0, 24, 22])
        elif kn == "putih":                                   # kilau mata
            c = _pilih(warna, "mata") if terang_mata else np.array([232.0, 228, 222])
        elif kn == "hidung":
            c = _pilih(warna, "hidung") if "hidung" in warna else _pilih(warna, "badan", gelap=0.32)
        elif kn == "mulut":
            c = _pilih(warna, "badan", gelap=0.4)
        elif kn in nada:
            c = np.array(nada[kn], float)
        else:
            c = _pilih(warna, "badan")
        if c is not None:
            hasil[i] = c
    if corak:
        badan = kunci == "badan"
        L = float(np.ptp(v[np.unique(q[badan]), 2])) if badan.any() else float(np.ptp(v[:, 2]))
        kena = _corak(corak["jenis"], pusat, normal, kunci, max(L, 1e-6), v[:, 1].min())
        hasil[kena] = _rgb(corak["warna"])
    _pasang(b, hasil)


def terapkan(b, kode, manusia):
    """Ubah warna (dan corak) b sesuai acuan. Hasil: keterangan untuk pengguna, atau None bila tanpa acuan."""
    acuan = cari(kode)
    if acuan is None:
        return None
    nama = f"{acuan['kode']} {acuan['nama']}"
    if not cocok(acuan, manusia):
        jenis = "manusia / humanoid" if acuan["bentuk"] == "manusia" else "hewan"
        return dict(kode=None, keterangan=f"Acuan {nama} untuk {jenis}; model ini beda jenis, "
                                          "jadi warnanya tetap dari foto.")
    if manusia:
        _manusia(b, acuan["warna"])
        isi = "warna"
    else:
        _hewan(b, acuan)
        isi = "warna dan corak" if acuan.get("corak") else "warna"
    return dict(kode=acuan["kode"], keterangan=f"Acuan database: {nama} ({isi}). Bentuk tetap mengikuti foto Anda.")
