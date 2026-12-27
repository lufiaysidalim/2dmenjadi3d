"""Figur karakter manusia mengikuti gambar acuan Astra (lihat figur.py).

Ukuran dan letak tiap bagian serta teksturnya disimpan di figur_mc_data.py. Angkanya diperoleh dengan
mencocokkan figur terhadap ketiga sudut pandang gambar acuan (siluet dan batas bagian); teksturnya diambil dari
gambar acuan itu sendiri setelah pengaruh lampu dihilangkan.

Sendinya memakai nama rangka humanoid (rangka.SENDI), sehingga gerakan orang (pose.py) langsung berlaku.
Sisi A = kanan karakter (x negatif, busur), sisi B = kiri karakter (x positif, pisau).
"""

import numpy as np

from figur import Figur, batang, bola, loft, pipih, rgb, satuan

GERAK_ORANG = ["Idle", "Walk", "Run", "Jump", "Attack", "Crouch"]


def _sendi_bagian(nama):
    """Tulang pembawa tiap bagian, dari awalan namanya."""
    s = nama[-1]
    awalan = nama.split("_")[0].rstrip("0123456789")
    if awalan in ("muka", "hidung", "mulut", "mata", "kuping", "rambut"):
        return "badan:4"
    if awalan in ("jaket", "kaus", "leher", "saku", "tepi"):
        return ("halus", "badan")
    if awalan in ("tudung", "kerah", "tali"):
        return "badan:2"
    if awalan == "celana":
        return "badan:0"
    if awalan in ("bahu", "lengan"):
        return f"lengan{s}:0"
    if awalan in ("siku", "bawah", "manset"):
        return f"lengan{s}:1"
    if awalan in ("telapak", "jari", "jempol", "pergelangan"):
        return f"lengan{s}:2"
    if awalan in ("pinggulbola", "paha"):
        return f"tungkai{s}:0"
    if awalan in ("lutut", "betis", "bot"):
        return f"tungkai{s}:1"
    if awalan in ("sepatu", "sol"):
        return f"tungkai{s}:2"
    if awalan == "busur":
        return "lenganA:2"
    if awalan == "pisau":
        return "lenganB:2"
    raise KeyError(nama)


def bola_kubus(n):
    """Bola satuan bermuka quad (kubus yang digembungkan), tertutup rapat. Hasil: arah titik (V, 3) dan quad."""
    nomor, titik, muka = {}, [], []

    def t(p):
        if p not in nomor:
            nomor[p] = len(titik)
            titik.append(p)
        return nomor[p]

    for sumbu in range(3):
        for sisi in (0, n):
            u, v = (sumbu + 1) % 3, (sumbu + 2) % 3
            for i in range(n):
                for j in range(n):
                    sudut = []
                    for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        p = [0, 0, 0]
                        p[sumbu], p[u], p[v] = sisi, i + di, j + dj
                        sudut.append(t(tuple(p)))
                    muka.append(sudut if sisi else sudut[::-1])
    d = np.tan((np.array(titik, float) / n * 2 - 1) * np.pi / 4)
    return d / np.linalg.norm(d, axis=1, keepdims=True), np.array(muka)


def bentuk_bagian(jenis, a, opsi):
    """Mesh satu bagian dari barisan angkanya, ditambah geseran tiap titik (opsi "geser", milimeter) bila ada."""
    v, q = _bentuk_dasar(jenis, a, opsi)
    if "geser" in opsi:
        v = v + np.asarray(opsi["geser"], float) / 1000
    return v, q


def _bentuk_dasar(jenis, a, opsi):
    """Mesh dasar satu bagian dari barisan angkanya.

    loft   : [x, y, z, rx, depan, belakang]
    pipih  : [x, y, z, lebar, tebal]
    batang : [x, y, z, jari]
    bola   : [x, y, z, rx, ry, rz]
    kubus  : [x, y, z, rx, ry, rz] dengan opsi "jari" (pengali jari-jari tiap titik): bola bersegi empat
    """
    a = np.asarray(a, float)
    if jenis == "loft":
        b = a.copy()
        b[:, 3:] = np.maximum(b[:, 3:], .002)
        return loft(b, n=opsi.get("n", 12), kotak=opsi.get("kotak", .86))
    if jenis == "pipih":
        return pipih(a[:, :3], np.maximum(a[:, 3], .0012), np.maximum(a[:, 4], .001), opsi["hadap"],
                     n=opsi.get("n", 6))
    if jenis == "batang":
        return batang(a[:, :3], np.maximum(a[:, 3], .0012), n=opsi.get("n", 8))
    if jenis == "kubus":
        d, q = bola_kubus(opsi.get("n", 5))
        jari = np.asarray(opsi.get("jari", np.ones(len(d))), float)
        return a[0, :3] + d * a[0, 3:] * jari[:, None], q
    if jenis == "bola":
        x, y, z, rx, ry, rz = a[0]
        return bola((x, y, z), max(rx, .002), max(ry, .002), max(rz, .002), n=opsi.get("n", 14),
                    lapis=opsi.get("lapis", 9))
    raise KeyError(jenis)


def mc(w):
    import figur_mc_data as data
    J = data.SENDI
    f = Figur((0, J["pinggul"][1], 0))
    f.tulang("badan", "tulang", [J[n] for n in ("pinggul", "perut", "dada", "leher", "kepala", "kepala_atas")])
    for s in "AB":
        f.tulang(f"lengan{s}", "lengan", [J[n + s] for n in ("bahu", "siku", "tangan", "ujung_tangan")],
                 induk="badan:2")
    for s in "AB":
        f.tulang(f"tungkai{s}", "kaki", [J[n + s] for n in ("paha", "lutut", "kaki", "ujung_kaki")])
    f.atlas = data.atlas()                     # tekstur dari gambar acuan, satu petak per bidang
    for nama, jenis, opsi, baris in data.BAGIAN:
        f.tambah(bentuk_bagian(jenis, baris, opsi), w["baju"], _sendi_bagian(nama), opsi.get("bagi", 1))
    return f, "humanoid", GERAK_ORANG


BENTUK = {"SA-088": mc}
