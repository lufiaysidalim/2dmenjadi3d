"""Gerakan benda dan mesin: tiap bagian kaku digerakkan oleh satu sendi di porosnya.

Sumbu: x ke kanan, y ke atas, z ke depan (ke arah kamera foto utama).
"""

import numpy as np
from scipy.spatial.transform import Rotation

import gerak
import properti
from gerak import PI, TAU, Y, _halus

X = np.array([1.0, 0.0, 0.0])
Z = np.array([0.0, 0.0, 1.0])


def _sekali(t):
    """0 -> 1 (tahan) -> 0, untuk tombol yang membuka lalu kembali ke awal."""
    return _halus(t / 0.4) - _halus((t - 0.65) / 0.35)


def _buka(t):
    return _halus(t / 0.8)


def _tutup(t):
    return 1 - _halus(t / 0.8)


def klip_mekanik(k, keluarga, daftar, bagian):
    """bagian: [dict(nama, bentuk, jenis, sendi, pusat, lebar, tinggi, radius)] dalam meter.

    Hasil: (klip, properti). Properti (jarum jam, batang engkol, kotak konveyor)
    memakai sendinya sendiri yang sudah disiapkan pada kerangka.
    """
    S = k.S
    ambil = {p["nama"]: p for p in bagian}
    lebar, tinggi, tebal = k.ukuran

    def putar(b, p, sumbu, sudut):
        b.rot[p["sendi"]] = np.asarray(sumbu, float) * sudut

    def geser(b, p, vektor):
        b.geser[p["sendi"]] = np.asarray(vektor, float)

    def statis(nama):
        def isi(b, t):
            if nama == "Spin":
                b.putar = Rotation.from_rotvec(Y * TAU * t).as_matrix()
            elif nama == "Lift":
                b.akar[1] = 0.25 * _sekali(t)
                b.putar = Rotation.from_rotvec(Z * 0.08 * _sekali(t)).as_matrix()
            else:                                   # Push
                b.akar[0] = 0.35 * _sekali(t) - 0.0
        return 3.0, 36, isi

    def gerakan(nama):
        if keluarga == "statis":
            return statis(nama)

        if keluarga == "pegas":
            def isi(b, t):
                h = _buka(t) if nama == "Compress" else _tutup(t)
                b.skala[0] = np.array([1 + 0.12 * h, 1 - 0.45 * h, 1 + 0.12 * h])
            return 1.0, 30, isi

        if keluarga == "engsel":
            def isi(b, t):
                h = _buka(t) if nama == "Open" else _tutup(t)
                for p in bagian:
                    tanda = -1 if k.pos[p["sendi"]][0] <= p["pusat"][0] else 1
                    putar(b, p, Y, tanda * 1.75 * h)
            return 1.8, 36, isi

        if keluarga == "geser":
            def isi(b, t):
                h = _buka(t) if nama == "Open" else _tutup(t)
                for p in bagian:
                    geser(b, p, Z * max(0.45 * p["lebar"], tebal * 0.9) * h)
            return 1.5, 30, isi

        if keluarga == "tuas":
            def isi(b, t):
                h = _buka(t) if nama == "Activate" else _tutup(t)
                for p in bagian:
                    putar(b, p, Z, 0.6 - 1.2 * h)
            return 1.0, 24, isi

        if keluarga == "katup":
            def isi(b, t):
                h = _halus(t)
                for p in bagian:
                    putar(b, p, Z, (1.5 * TAU if nama == "Off" else -1.5 * TAU) * h)
            return 2.4, 72, isi

        if keluarga == "lipat":
            def isi(b, t):
                h = _buka(t) if nama == "Fold" else _tutup(t)
                for p in bagian:
                    atas = p["pusat"][1] > k.pos[p["sendi"]][1]
                    putar(b, p, X, (1.0 if atas else -1.0) * 2.6 * h)
            return 2.2, 44, isi

        if keluarga == "kunci":
            def isi(b, t):
                h = _buka(t) if nama == "Lock" else _tutup(t)
                for p in bagian:
                    geser(b, p, X * 0.28 * p["lebar"] * h)
            return 1.0, 24, isi

        if keluarga == "roda":
            def isi(b, t):
                if nama == "Roll":
                    r = max((p["radius"] for p in bagian), default=lebar / 2)
                    b.akar[0] = r * np.sin(TAU * t) * PI * 0.6 / S
                    sudut = -PI * 0.6 * np.sin(TAU * t)
                else:
                    sudut = -TAU * t
                for p in bagian:
                    putar(b, p, Z, sudut)
            return 2.4, 72, isi

        if keluarga == "gigi":
            def isi(b, t):
                dasar = max((p["radius"] for p in bagian), default=1.0)
                for n, p in enumerate(bagian):
                    # kecepatan berbanding terbalik dengan jari-jari, arah berselang-seling
                    kali = max(1, round(dasar / max(p["radius"], 1e-6)))
                    putar(b, p, Z, (-1) ** n * TAU * t * kali)
            return 4.0, 96, isi

        if keluarga in ("engkol", "piston", "pompa", "mesin"):
            def isi(b, t):
                if keluarga == "engkol":
                    disk, tor = bagian[0], bagian[-1]
                    a = TAU * t
                    putar(b, disk, Z, a)
                    langkah = disk["radius"] * 0.7
                    dx = langkah * (np.cos(a) - 1)
                    geser(b, tor, X * dx)
                    if "_batang" in ambil:
                        pin = k.pos[disk["sendi"]] + np.array([np.cos(a), np.sin(a), 0]) * langkah
                        tuju = k.pos[tor["sendi"]] + X * dx
                        d = tuju - pin
                        batang = ambil["_batang"]
                        geser(b, batang, pin - k.pos[batang["sendi"]])
                        putar(b, batang, Z, np.arctan2(d[1], d[0]))
                        b.skala[batang["sendi"]] = np.array([np.hypot(d[0], d[1]), 1.0, 1.0])
                elif keluarga == "piston":
                    urutan = (0, 0.5, 0.75, 0.25)
                    for n, p in enumerate(bagian):
                        geser(b, p, Y * 0.18 * p["tinggi"] * np.sin(TAU * (t + urutan[n % 4])))
                elif keluarga == "pompa":
                    for p in bagian:
                        if p["bentuk"] == "lingkaran":
                            putar(b, p, Z, -TAU * t)
                        else:
                            geser(b, p, Y * 0.22 * p["tinggi"] * np.sin(TAU * t))
                else:
                    for n, p in enumerate(bagian):
                        fase = t - n * 0.22
                        if p["bentuk"] == "lingkaran":
                            putar(b, p, Z, TAU * t * (-1) ** n)
                        elif n % 2 == 0:
                            geser(b, p, Y * 0.2 * p["tinggi"] * np.sin(TAU * fase))
                        else:
                            geser(b, p, X * 0.16 * p["lebar"] * np.sin(TAU * fase))
            return 2.0, 48, isi

        if keluarga == "kipas":
            def isi(b, t):
                for p in bagian:
                    putar(b, p, Z, -TAU * t * 2)
            return 2.0, 72, isi

        if keluarga == "konveyor":
            def isi(b, t):
                for p in bagian:
                    if p["nama"].startswith("_kotak"):
                        u = (t + int(p["nama"][6:]) / 3) % 1.0
                        geser(b, p, X * u * p["jarak"])
                        kecil = min(1.0, u / 0.06, (1 - u) / 0.06)
                        b.skala[p["sendi"]] = np.full(3, max(kecil, 0.001))
                    else:
                        putar(b, p, Z, -TAU * t * 2)
            return 3.0, 72, isi

        if keluarga == "kendaraan":
            def isi(b, t):
                if nama == "Brake":
                    u = np.clip(t / 0.65, 0, 1)
                    sudut = -TAU * 3 * (u - u * u / 2) * 2 / 2
                    anggukan = np.sin(PI * np.clip((t - 0.4) / 0.4, 0, 1))
                    b.putar = Rotation.from_rotvec(Z * 0.05 * anggukan).as_matrix()
                else:
                    sudut = -TAU * 2 * t
                    b.akar[1] = 0.006 * abs(np.sin(6 * PI * t))
                if nama == "Steer":
                    b.putar = Rotation.from_rotvec(Y * 0.45 * np.sin(TAU * t)).as_matrix()
                for p in bagian:
                    putar(b, p, Z, sudut * p.get("arah", 1))
            return 2.5, 90, isi

        if keluarga == "jam":
            def isi(b, t):
                detik = np.floor(t * 12 + 1e-6) / 12 if nama == "Tick" else t
                putar(b, ambil["_menit"], Z, -TAU * detik)
                putar(b, ambil["_jam"], Z, -TAU * detik / 12)
            return (12.0, 96, isi) if nama == "Tick" else (6.0, 72, isi)

        return statis("Spin")

    tambahan = tuple(p["benda"] for p in bagian if p.get("benda"))
    if keluarga == "engkol" and daftar:              # batang sudah tersambung pada pose awal
        isi_awal = gerakan(daftar[0])[2]
        awal = gerak.rekam(k, "Original", 1.0, 1, "bebas", lambda b, t: isi_awal(b, 0.0))
    else:
        awal = gerak.klip_diam(k)
    awal["properti"] = tambahan if keluarga != "konveyor" else ()
    hasil = [awal]
    for nama in daftar:
        detik, n, isi = gerakan(nama)
        klip = gerak.rekam(k, nama, detik, n, "bebas", isi)
        klip["properti"] = tambahan
        hasil.append(klip)

    benda = {}
    for p in bagian:
        if not p.get("benda"):
            continue
        if p["nama"] == "_batang":
            isi = [properti.balok((0.5, 0, 0), (1.0, 0.035 * tinggi, 0.03 * tinggi), properti.BAJA)]
        elif p["nama"].startswith("_kotak"):
            u = p["lebar"]
            isi = [properti.balok((0, 0, 0), (u, u * 0.8, min(u, tebal)), properti.KAYU)]
        else:
            r = p["radius"]
            panjang, tebal_jarum = (r * 0.8, r * 0.04) if p["nama"] == "_menit" else (r * 0.55, r * 0.07)
            isi = [properti.balok((0, panjang / 2, 0), (tebal_jarum, panjang, r * 0.03), properti.HITAM),
                   properti.tabung((0, 0, -r * 0.03), (0, 0, r * 0.04), r * 0.06, properti.BAJA)]
        benda[p["benda"]] = dict(bagian=isi, induk=p["sendi"], t=np.zeros(3), q=np.array([0, 0, 0, 1.0]))
    return hasil, benda
