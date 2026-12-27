"""Templat rangka tiap keluarga objek, dan penempatan otomatisnya pada siluet.

Koordinat (u, v) = 0..1 terhadap kotak rapat foto utama (u ke kanan, v ke bawah).
Untuk foto SAMPING, templat menganggap kepala menghadap ke KIRI.

Rangka rantai : akar + beberapa rantai sendi (tulang punggung, kaki, sayap, ...).
Bagian mekanik: lingkaran / kotak yang dipisah menjadi benda kaku dengan porosnya.
"""

import cv2
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import dijkstra

from rangka import _Graf


def rantai(nama, peran, titik, induk="akar", sisi=0, urut=0, cari=True, lutut=1):
    """titik: posisi tiap sendi lalu ujungnya. cari: tempelkan ujung ke tonjolan siluet."""
    return dict(nama=nama, peran=peran, titik=[tuple(map(float, t)) for t in titik],
                induk=induk, sisi=sisi, urut=urut, cari=cari, lutut=lutut)


def _lurus(a, b, n):
    """n sendi + 1 ujung, berjarak sama dari a ke b."""
    return [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n + 1)]


def bagian(nama, bentuk, a, b, poros, jenis="putar"):
    """lingkaran: a = pusat, b = titik di tepi. kotak: a, b = dua sudut berseberangan."""
    return dict(nama=nama, bentuk=bentuk, a=a, b=b, poros=poros, jenis=jenis)


def lingkaran(nama, cx, cy, r, jenis="putar"):
    return bagian(nama, "lingkaran", (cx, cy), (cx + r, cy), (cx, cy), jenis)


def kotak(nama, x0, y0, x1, y1, poros=None, jenis="geser"):
    return bagian(nama, "kotak", (x0, y0), (x1, y1), poros or ((x0 + x1) / 2, (y0 + y1) / 2), jenis)


# ---------------------------------------------------------------- templat rantai
def _empat_kaki(o):
    pendek, kecil = o.get("kaki") == "pendek", o.get("kecil")
    telapak = 0.9 if pendek else 0.98
    ekor = {"tegak": _lurus((0.76, 0.45), (0.86, 0.05), 3),
            "besar": _lurus((0.76, 0.5), (0.99, 0.82), 3)}.get(o.get("ekor"), _lurus((0.78, 0.42), (0.98, 0.5), 3))
    r = [rantai("punggung", "tulang", [(0.55, 0.45), (0.42, 0.44), (0.32, 0.42)], cari=False),
         rantai("leher", "leher", [(0.3, 0.4), (0.19, 0.27), (0.05, 0.2 if not kecil else 0.35)], induk="punggung1"),
         rantai("ekor", "ekor", ekor)]
    for nama, x_atas, x_bawah, urut, lutut in (("depan", 0.3, 0.24, 0, 1), ("blk", 0.7, 0.74, 1, -1)):
        for sisi, geser, ak in ((1, -0.02, "A"), (-1, 0.07, "B")):
            induk = "punggung1" if urut == 0 else "akar"
            r.append(rantai(f"kaki_{nama}{ak}", "kaki",
                            [(x_atas + geser * 0.6, 0.52), (x_bawah + geser, 0.74), (x_bawah + geser, 0.9),
                             (x_bawah + geser - 0.03, telapak)],
                            induk=induk, sisi=sisi, urut=urut, lutut=lutut))
    return r


def _burung(o):
    membran = o.get("sayap") == "membran"
    r = [rantai("leher", "leher", [(0.5, 0.42), (0.5, 0.28), (0.5, 0.08)]),
         rantai("ekor", "ekor", [(0.5, 0.62), (0.5, 0.76), (0.5, 0.88)], cari=False)]
    for ak, s in (("A", -1), ("B", 1)):
        x = lambda d: 0.5 + s * d
        r.append(rantai(f"sayap{ak}", "sayap", [(x(0.09), 0.42), (x(0.22), 0.36), (x(0.35), 0.38),
                                                (x(0.49), 0.42 if not membran else 0.3)], sisi=s))
        r.append(rantai(f"kaki{ak}", "kaki", [(x(0.07), 0.68), (x(0.09), 0.82), (x(0.1), 0.97)],
                        sisi=s, lutut=-1))
    return r


def _burung_darat(o):
    r = [rantai("punggung", "tulang", [(0.6, 0.52), (0.45, 0.48)], cari=False),
         rantai("leher", "leher", [(0.4, 0.42), (0.28, 0.26), (0.22, 0.12), (0.04, 0.14)], induk="punggung0"),
         rantai("ekor", "ekor", [(0.72, 0.52), (0.84, 0.55), (0.98, 0.58)]),
         rantai("sayap", "sayap", [(0.48, 0.45), (0.62, 0.52), (0.76, 0.56)], induk="punggung0", sisi=1, cari=False)]
    for ak, s, g in (("A", 1, 0.0), ("B", -1, 0.08)):
        r.append(rantai(f"kaki{ak}", "kaki", [(0.55 + g, 0.62), (0.51 + g, 0.8), (0.52 + g, 0.96)],
                        sisi=s, lutut=-1))
    return r


def _ikan(o):
    r = [rantai("kepala", "leher", [(0.42, 0.5), (0.28, 0.5), (0.02, 0.5)]),
         rantai("badan", "ekor", [(0.46, 0.5), (0.62, 0.5), (0.76, 0.5), (0.86, 0.5), (0.98, 0.5)])]
    besar = o.get("sirip_besar")
    r.append(rantai("sirip_atas", "sirip", [(0.52, 0.3), (0.56, 0.05 if besar else 0.14)], sisi=1))
    r.append(rantai("sirip_bawah", "sirip", [(0.52, 0.7), (0.56, 0.95 if besar else 0.86)], sisi=-1))
    if o.get("rahang"):
        r.append(rantai("rahang", "rahang", [(0.22, 0.6), (0.04, 0.66)], induk="kepala1", cari=False))
    return r


def _paus(o):
    return [rantai("kepala", "leher", [(0.42, 0.48), (0.26, 0.46), (0.02, 0.52)]),
            rantai("badan", "ekor", [(0.46, 0.48), (0.62, 0.5), (0.76, 0.52), (0.88, 0.5), (0.99, 0.42)]),
            rantai("sirip", "sirip", [(0.34, 0.66), (0.44, 0.92)], sisi=1)]


def _pari(o):
    r = [rantai("kepala", "leher", [(0.5, 0.34), (0.5, 0.06)], cari=False),
         rantai("ekor", "ekor", [(0.5, 0.52), (0.5, 0.68), (0.5, 0.84), (0.5, 0.99)])]
    for ak, s in (("A", -1), ("B", 1)):
        r.append(rantai(f"sayap{ak}", "sayap", [(0.5 + s * 0.12, 0.34), (0.5 + s * 0.28, 0.34),
                                                (0.5 + s * 0.49, 0.4)], sisi=s))
    return r


def _belut(o):
    return [rantai("depan", "leher", _lurus((0.5, 0.5), (0.02, 0.5), 6)),
            rantai("belakang", "ekor", _lurus((0.5, 0.5), (0.98, 0.5), 6))]


def _kadal(o):
    r = [rantai("punggung", "tulang", [(0.5, 0.52), (0.5, 0.4)], cari=False),
         rantai("leher", "leher", [(0.5, 0.32), (0.5, 0.2), (0.5, 0.02)], induk="punggung0"),
         rantai("ekor", "ekor", [(0.5, 0.58), (0.5, 0.7), (0.52, 0.82), (0.55, 0.98)])]
    for nama, y, yt, urut in (("depan", 0.34, 0.22, 0), ("blk", 0.56, 0.68, 1)):
        for ak, s in (("A", -1), ("B", 1)):
            r.append(rantai(f"kaki_{nama}{ak}", "kaki", [(0.5 + s * 0.1, y), (0.5 + s * 0.28, y),
                                                         (0.5 + s * 0.45, yt)],
                            induk="punggung0" if urut == 0 else "akar", sisi=s, urut=urut))
    return r


def _kura(o):
    r = [rantai("leher", "leher", [(0.5, 0.26), (0.5, 0.14), (0.5, 0.02)]),
         rantai("ekor", "ekor", [(0.5, 0.8), (0.5, 0.97)])]
    for nama, y, yt, urut in (("depan", 0.35, 0.2, 0), ("blk", 0.68, 0.86, 1)):
        for ak, s in (("A", -1), ("B", 1)):
            r.append(rantai(f"kaki_{nama}{ak}", "kaki", [(0.5 + s * 0.26, y), (0.5 + s * 0.36, (y + yt) / 2),
                                                         (0.5 + s * 0.46, yt)], sisi=s, urut=urut))
    return r


def _katak(o):
    r = [rantai("leher", "leher", [(0.5, 0.4), (0.5, 0.24), (0.5, 0.03)])]
    for ak, s in (("A", -1), ("B", 1)):
        r.append(rantai(f"kaki_depan{ak}", "kaki", [(0.5 + s * 0.17, 0.4), (0.5 + s * 0.34, 0.45),
                                                    (0.5 + s * 0.4, 0.28)], sisi=s, urut=0))
        r.append(rantai(f"kaki_blk{ak}", "kaki", [(0.5 + s * 0.14, 0.66), (0.5 + s * 0.44, 0.56),
                                                  (0.5 + s * 0.25, 0.82), (0.5 + s * 0.45, 0.97)], sisi=s, urut=1))
    return r


def _radial_kaki(n_pasang, atas, bawah, jari=0.49, sendi=3):
    r = []
    for i in range(n_pasang):
        f = i / max(n_pasang - 1, 1)
        y = atas + (bawah - atas) * f
        yt = 0.06 + 0.88 * f
        for ak, s in (("A", -1), ("B", 1)):
            titik = [(0.5 + s * 0.09, y), (0.5 + s * jari * 0.55, y + (yt - y) * 0.35)]
            if sendi == 3:
                titik.append((0.5 + s * jari * 0.82, y + (yt - y) * 0.7))
            titik.append((0.5 + s * jari, yt))
            r.append(rantai(f"kaki{i}{ak}", "kaki", titik, sisi=s, urut=i))
    return r


def _laba(o):
    r = _radial_kaki(4, 0.38, 0.62)
    r.append(rantai("perut", "ekor", [(0.5, 0.58), (0.5, 0.7), (0.5, 0.9)], cari=False))
    if o.get("ekor"):
        r[-1] = rantai("ekor", "ekor", [(0.5, 0.6), (0.5, 0.7), (0.5, 0.8), (0.5, 0.9), (0.5, 0.99)])
    if o.get("capit"):
        for ak, s in (("A", -1), ("B", 1)):
            r.append(rantai(f"capit{ak}", "capit", [(0.5 + s * 0.08, 0.32), (0.5 + s * 0.2, 0.18),
                                                    (0.5 + s * 0.14, 0.02)], sisi=s))
    return r


def _serangga(o):
    r = _radial_kaki(3, 0.38, 0.58)
    r += [rantai("kepala", "leher", [(0.5, 0.3), (0.5, 0.18)], cari=False),
          rantai("perut", "ekor", [(0.5, 0.58), (0.5, 0.74), (0.5, 0.96)])]
    if o.get("antena") or o.get("capit"):
        peran = "capit" if o.get("capit") else "antena"
        for ak, s in (("A", -1), ("B", 1)):
            r.append(rantai(f"{peran}{ak}", peran, [(0.5 + s * 0.06, 0.18), (0.5 + s * 0.14, 0.08),
                                                    (0.5 + s * 0.22, 0.01)], induk="kepala0", sisi=s))
    if o.get("sayap"):
        for ak, s in (("A", -1), ("B", 1)):
            r.append(rantai(f"sayap{ak}", "sayap", [(0.5 + s * 0.08, 0.4), (0.5 + s * 0.24, 0.5),
                                                    (0.5 + s * 0.36, 0.64)], sisi=s, cari=False))
    return r


def _kupu(o):
    r = [rantai("kepala", "leher", [(0.5, 0.36), (0.5, 0.2)], cari=False),
         rantai("perut", "ekor", [(0.5, 0.56), (0.5, 0.72), (0.5, 0.9)], cari=False)]
    empat = o.get("sayap") == 2
    for ak, s in (("A", -1), ("B", 1)):
        r.append(rantai(f"sayap{ak}", "sayap", [(0.5 + s * 0.05, 0.4), (0.5 + s * 0.26, 0.28),
                                                (0.5 + s * 0.47, 0.26 if empat else 0.14)], sisi=s))
        r.append(rantai(f"sayap_blk{ak}", "sayap", [(0.5 + s * 0.05, 0.52), (0.5 + s * 0.24, 0.6),
                                                    (0.5 + s * 0.42, 0.62 if empat else 0.82)], sisi=s, urut=1))
        r.append(rantai(f"antena{ak}", "antena", [(0.5 + s * 0.03, 0.22), (0.5 + s * 0.14, 0.03)],
                        induk="kepala0", sisi=s, cari=not empat))
    return r


def _ulat(o):
    return [rantai("depan", "leher", _lurus((0.5, 0.55), (0.02, 0.55), 5)),
            rantai("belakang", "ekor", _lurus((0.5, 0.55), (0.98, 0.55), 5))]


def _kepiting(o):
    r = []
    for i in range(4):
        y = 0.46 + 0.09 * i
        for ak, s in (("A", -1), ("B", 1)):
            r.append(rantai(f"kaki{i}{ak}", "kaki", [(0.5 + s * 0.2, y), (0.5 + s * 0.36, y - 0.02 + 0.05 * i),
                                                     (0.5 + s * 0.48, y + 0.04 + 0.03 * i)], sisi=s, urut=i))
    for ak, s in (("A", -1), ("B", 1)):
        r.append(rantai(f"capit{ak}", "capit", [(0.5 + s * 0.2, 0.36), (0.5 + s * 0.36, 0.24),
                                                (0.5 + s * 0.24, 0.04)], sisi=s))
    return r


def _lobster(o):
    r = [rantai("kepala", "leher", [(0.5, 0.42), (0.5, 0.26)], cari=False),
         rantai("ekor", "ekor", [(0.5, 0.52), (0.5, 0.64), (0.5, 0.76), (0.5, 0.87), (0.5, 0.99)])]
    for i in range(3):
        y = 0.38 + 0.08 * i
        for ak, s in (("A", -1), ("B", 1)):
            r.append(rantai(f"kaki{i}{ak}", "kaki", [(0.5 + s * 0.1, y), (0.5 + s * 0.26, y + 0.02),
                                                     (0.5 + s * 0.4, y + 0.08)], sisi=s, urut=i))
    for ak, s in (("A", -1), ("B", 1)):
        r.append(rantai(f"capit{ak}", "capit", [(0.5 + s * 0.1, 0.32), (0.5 + s * 0.28, 0.22),
                                                (0.5 + s * 0.24, 0.03)], sisi=s))
        r.append(rantai(f"antena{ak}", "antena", [(0.5 + s * 0.05, 0.24), (0.5 + s * 0.16, 0.1),
                                                  (0.5 + s * 0.42, 0.02)], induk="kepala0", sisi=s))
    return r


def _lipan(o):
    r = [rantai("depan", "leher", _lurus((0.5, 0.5), (0.5, 0.02), 5), cari=False),
         rantai("belakang", "ekor", _lurus((0.5, 0.5), (0.5, 0.98), 5), cari=False)]
    for i in range(8):
        y = 0.12 + 0.76 * i / 7
        induk = f"depan{min(4, int((0.5 - y) / 0.096))}" if y < 0.5 else f"belakang{min(4, int((y - 0.5) / 0.096))}"
        for ak, s in (("A", -1), ("B", 1)):
            r.append(rantai(f"kaki{i}{ak}", "kaki", [(0.5 + s * 0.2, y), (0.5 + s * 0.34, y),
                                                     (0.5 + s * 0.49, y + 0.02)],
                            induk=induk, sisi=s, urut=i, cari=False))
    return r


def _gurita(o):
    r = [rantai("kepala", "leher", [(0.5, 0.38), (0.5, 0.22), (0.5, 0.02)])]
    for i in range(6):
        f = i / 5
        x = 0.04 + 0.92 * f
        y = 0.97 - 0.3 * abs(f - 0.5) * 2 * 0.8
        r.append(rantai(f"tentakel{i}", "tentakel", _lurus((0.34 + 0.32 * f, 0.5), (x, y), 4),
                        sisi=-1 if f < 0.5 else 1, urut=i))
    return r


def _ubur(o):
    r = [rantai("payung", "payung", [(0.5, 0.3), (0.5, 0.04)], cari=False)]
    for ak, s in (("A", -1), ("B", 1)):
        r.append(rantai(f"tepi{ak}", "tepi", [(0.5 + s * 0.14, 0.26), (0.5 + s * 0.3, 0.3),
                                              (0.5 + s * 0.48, 0.4)], sisi=s))
    for i in range(5):
        x = 0.18 + 0.16 * i
        r.append(rantai(f"tentakel{i}", "tentakel", _lurus((x * 0.6 + 0.2, 0.42), (x, 0.98), 4),
                        sisi=-1 if i < 2 else 1, urut=i))
    return r


def _anemon(o):
    r = []
    for i in range(7):
        f = i / 6
        x, y = 0.02 + 0.96 * f, 0.02 + 0.34 * (2 * f - 1) ** 2
        r.append(rantai(f"tentakel{i}", "tentakel", _lurus((0.3 + 0.4 * f, 0.56), (x, y), 3),
                        sisi=-1 if f < 0.5 else 1, urut=i))
    r.append(rantai("kaki", "batang", [(0.5, 0.72), (0.5, 0.96)], cari=False))
    return r


def _bintang(o):
    n = o.get("lengan", 5)
    r = []
    for i in range(n):
        a = 2 * np.pi * i / n
        x, y = 0.5 + 0.48 * np.sin(a), min(1.0, 0.52 - 0.5 * np.cos(a))  # tetap di dalam bingkai
        r.append(rantai(f"lengan{i}", "tentakel", _lurus((0.5 + 0.1 * np.sin(a), 0.52 - 0.1 * np.cos(a)), (x, y), 3),
                        urut=i))
    return r


def _tanaman(o):
    return [rantai("batang", "batang", _lurus((0.5, 0.95), (0.5, 0.45), 3), cari=False),
            rantai("pucuk", "daun", _lurus((0.5, 0.42), (0.5, 0.03), 3), induk="batang2"),
            rantai("dahanA", "daun", _lurus((0.46, 0.55), (0.06, 0.35), 3), induk="batang1", sisi=-1),
            rantai("dahanB", "daun", _lurus((0.54, 0.55), (0.94, 0.35), 3), induk="batang1", sisi=1)]


def _lengan_robot(o):
    return [rantai("lengan", "lengan_robot", [(0.72, 0.82), (0.68, 0.45), (0.4, 0.18), (0.18, 0.38), (0.08, 0.55)],
                   cari=False)]


RANTAI = {
    "kaki4": (_empat_kaki, (0.52, 0.45)), "burung": (_burung, (0.5, 0.52)),
    "burung_darat": (_burung_darat, (0.6, 0.52)), "ikan": (_ikan, (0.44, 0.5)),
    "paus": (_paus, (0.44, 0.48)), "pari": (_pari, (0.5, 0.42)), "belut": (_belut, (0.5, 0.5)),
    "kadal": (_kadal, (0.5, 0.52)), "kura": (_kura, (0.5, 0.52)), "katak": (_katak, (0.5, 0.55)),
    "laba": (_laba, (0.5, 0.5)), "serangga": (_serangga, (0.5, 0.48)), "kupu": (_kupu, (0.5, 0.46)),
    "ulat": (_ulat, (0.5, 0.55)), "kepiting": (_kepiting, (0.5, 0.56)), "lobster": (_lobster, (0.5, 0.46)),
    "lipan": (_lipan, (0.5, 0.5)), "gurita": (_gurita, (0.5, 0.45)), "ubur": (_ubur, (0.5, 0.34)),
    "anemon": (_anemon, (0.5, 0.64)), "bintang": (_bintang, (0.5, 0.52)),
    "tanaman": (_tanaman, (0.5, 0.97)), "lengan_robot": (_lengan_robot, (0.72, 0.92)),
}


def audit_struktur_template(keluarga=None, opsi=None):
    """Audit definisi rantai rangka sebelum dipakai menempel pada siluet.

    Memeriksa koordinat ternormalisasi, nama unik, panjang rantai, metadata,
    dan referensi induk ke sendi yang benar-benar tersedia. Tidak mengubah template.
    """
    pilihan = [keluarga] if keluarga is not None else sorted(RANTAI)
    hasil = []
    for nama_keluarga in pilihan:
        if nama_keluarga not in RANTAI:
            raise ValueError(f"Keluarga template tidak dikenal: {nama_keluarga}")
        buat, pusat = RANTAI[nama_keluarga]
        daftar = buat(opsi or {})
        masalah = []
        nama_rantai = [r.get("nama") for r in daftar]
        if len(nama_rantai) != len(set(nama_rantai)):
            masalah.append("nama_rantai_duplikat")
        sendi_valid = {"akar"}
        for r in daftar:
            n = r.get("nama")
            titik = r.get("titik")
            if not isinstance(n, str) or not n.strip():
                masalah.append("nama_rantai_tidak_valid")
                continue
            if not isinstance(titik, (list, tuple)) or len(titik) < 2:
                masalah.append(f"rantai_titik_kurang:{n}")
                continue
            for i, xy in enumerate(titik):
                try:
                    x, y = float(xy[0]), float(xy[1])
                    if not np.isfinite([x, y]).all():
                        raise ValueError
                    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                        masalah.append(f"koordinat_di_luar_rentang:{n}:{i}")
                except (TypeError, ValueError, IndexError):
                    masalah.append(f"koordinat_tidak_valid:{n}:{i}")
            for i in range(len(titik) - 1):
                sendi_valid.add(f"{n}{i}")
            sendi_valid.add(f"{n}_ujung")
            if not isinstance(r.get("peran"), str) or not r.get("peran"):
                masalah.append(f"peran_tidak_valid:{n}")
            if not isinstance(r.get("induk", "akar"), str):
                masalah.append(f"induk_tidak_valid:{n}")
            if r.get("sisi", 0) not in (-1, 0, 1):
                masalah.append(f"sisi_tidak_valid:{n}")
            if not isinstance(r.get("cari", True), bool):
                masalah.append(f"flag_cari_tidak_valid:{n}")
        for r in daftar:
            induk = r.get("induk", "akar")
            if induk not in sendi_valid:
                masalah.append(f"induk_tidak_ditemukan:{r.get('nama')}:{induk}")
        try:
            cx, cy = float(pusat[0]), float(pusat[1])
            if not np.isfinite([cx, cy]).all() or not (0 <= cx <= 1 and 0 <= cy <= 1):
                masalah.append("pusat_di_luar_rentang")
        except (TypeError, ValueError, IndexError):
            masalah.append("pusat_tidak_valid")
        hasil.append({
            "family": nama_keluarga, "chain_count": len(daftar),
            "joint_count": sum(max(0, len(r.get("titik", [])) - 1) for r in daftar),
            "status": "valid" if not masalah else "review_required",
            "issues": masalah,
            "template_points_are_normalized": True,
            "note": "Validasi struktur template, bukan validasi anatomi biologis atau kecocokan terhadap foto."
        })
    return {"status": "valid" if all(x["status"] == "valid" for x in hasil) else "review_required",
            "family_count": len(hasil), "valid_family_count": sum(x["status"] == "valid" for x in hasil),
            "families": hasil}


def audit_hasil_penempatan_rangka(nama, induk, pos, ujung, bobot, vertices):
    """Validasi hasil penempatan rangka dan skinning sebelum dibuat menjadi rig.

    Pemeriksaan ini menguji integritas numerik/topologis, bukan kebenaran anatomi.
    """
    nama = list(nama)
    induk = np.asarray(induk)
    pos, ujung = np.asarray(pos, float), np.asarray(ujung, float)
    bobot, vertices = np.asarray(bobot, float), np.asarray(vertices, float)
    masalah = []
    n = len(nama)
    if len(set(nama)) != n:
        masalah.append("nama_bone_duplikat")
    if pos.shape != (n, 3) or ujung.shape != (n, 3):
        masalah.append("bentuk_koordinat_bone_tidak_valid")
    if induk.shape != (n,) or not np.issubdtype(induk.dtype, np.integer):
        masalah.append("bentuk_induk_tidak_valid")
    elif n and (induk[0] != -1 or np.any(induk[1:] < 0) or np.any(induk[1:] >= n)):
        masalah.append("indeks_induk_di_luar_rentang")
    if pos.shape == (n, 3) and ujung.shape == (n, 3):
        if not np.isfinite(pos).all() or not np.isfinite(ujung).all():
            masalah.append("koordinat_bone_tidak_finite")
        else:
            skala = max(float(np.linalg.norm(np.ptp(vertices, axis=0))) if vertices.ndim == 2 and len(vertices) else 1.0, 1e-9)
            panjang = np.linalg.norm(ujung - pos, axis=1)
            if np.any(panjang <= skala * 1e-9):
                masalah.append("segmen_bone_nol")
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or not np.isfinite(vertices).all():
        masalah.append("vertices_tidak_valid")
    if bobot.ndim != 2 or bobot.shape[0] != (len(vertices) if vertices.ndim == 2 else -1) or bobot.shape[1] != n:
        masalah.append("bentuk_bobot_skinning_tidak_valid")
    elif not np.isfinite(bobot).all() or np.any(bobot < -1e-8):
        masalah.append("bobot_skinning_tidak_valid")
    elif not np.allclose(bobot.sum(axis=1), 1.0, atol=1e-4):
        masalah.append("jumlah_bobot_skinning_tidak_satu")
    # Cegah siklus pada parent hierarchy.
    if induk.shape == (n,) and np.issubdtype(induk.dtype, np.integer) and n:
        for i in range(n):
            seen, j = set(), i
            while j != -1:
                if j in seen:
                    masalah.append("siklus_hierarki_bone")
                    break
                seen.add(j)
                if j < 0 or j >= n:
                    break
                j = int(induk[j])
            if "siklus_hierarki_bone" in masalah:
                break
    return {"status": "valid" if not masalah else "review_required",
            "bone_count": n, "vertex_count": int(len(vertices)) if vertices.ndim else 0,
            "issues": sorted(set(masalah)),
            "note": "Audit integritas rig dan bobot skinning; bukan verifikasi anatomi biologis."}


# ---------------------------------------------------------------- templat mekanik
def _kendaraan(o):
    return [lingkaran("rodaA", 0.2, 0.8, 0.11), lingkaran("rodaB", 0.8, 0.8, 0.11)]


def _gigi(o):
    return [lingkaran("gigi1", 0.3, 0.55, 0.27), lingkaran("gigi2", 0.72, 0.4, 0.2),
            lingkaran("gigi3", 0.75, 0.8, 0.14)]


MEKANIK = {
    "statis": lambda o: [],
    "engsel": lambda o: [kotak("daun", 0.1, 0.06, 0.9, 0.96, poros=(0.1, 0.5), jenis="ayun")],
    "geser": lambda o: [kotak("laci", 0.1, 0.35, 0.9, 0.65)],
    "tuas": lambda o: [kotak("tuas", 0.35, 0.0, 0.65, 0.68, poros=(0.5, 0.68), jenis="putar")],
    "katup": lambda o: [lingkaran("putaran", 0.5, 0.2, 0.2)],
    "lipat": lambda o: [kotak("lipatan1", 0.0, 0.0, 1.0, 0.34, poros=(0.5, 0.34), jenis="lipat"),
                        kotak("lipatan2", 0.0, 0.66, 1.0, 1.0, poros=(0.5, 0.66), jenis="lipat")],
    "pegas": lambda o: [],
    "roda": lambda o: [lingkaran("roda", 0.5, 0.5, 0.42)],
    "kunci": lambda o: [kotak("palang", 0.25, 0.4, 0.8, 0.6)],
    "gigi": _gigi,
    "engkol": lambda o: [lingkaran("engkol", 0.25, 0.55, 0.22), kotak("piston", 0.68, 0.42, 0.96, 0.68)],
    "piston": lambda o: [kotak(f"piston{i + 1}", 0.08 + 0.22 * i, 0.06, 0.26 + 0.22 * i, 0.46) for i in range(4)],
    "kipas": lambda o: [lingkaran("rotor", 0.5, 0.4, 0.34)],
    "pompa": lambda o: [kotak("batang", 0.4, 0.02, 0.6, 0.38), lingkaran("katrol", 0.78, 0.7, 0.14)],
    "konveyor": lambda o: [lingkaran("rolA", 0.1, 0.62, 0.09), lingkaran("rolB", 0.9, 0.62, 0.09)],
    "kendaraan": _kendaraan,
    "mesin": lambda o: [kotak("unit1", 0.08, 0.1, 0.34, 0.45), lingkaran("unit2", 0.55, 0.35, 0.14),
                        kotak("unit3", 0.7, 0.5, 0.94, 0.8)],
    "jam": lambda o: [],
}


# ---------------------------------------------------------------- penempatan otomatis
def _peta(alpha):
    asli = alpha > 127
    ys, xs = np.nonzero(asli)
    asli = asli[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    sk = 360 / max(asli.shape)
    W, H = max(12, round(asli.shape[1] * sk)), max(12, round(asli.shape[0] * sk))
    mask = cv2.resize(asli.astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_AREA) > 90
    mask = np.pad(mask, 2)
    # satukan pecahan kecil (kaki tipis yang putus) ke badan
    label, n = ndimage.label(mask, np.ones((3, 3)))
    if n > 1:
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0
        label, n = ndimage.label(mask, np.ones((3, 3)))
        mask = label == 1 + np.argmax(np.bincount(label.ravel())[1:])
    return mask[2:-2, 2:-2]


def _tonjolan(mask, jarak_geo, g, radius):
    """Ujung-ujung siluet: titik tepi yang lokal paling jauh dari pusat badan."""
    peta = np.full(mask.shape, -1.0)
    peta[g.yx[:, 0], g.yx[:, 1]] = np.where(np.isfinite(jarak_geo), jarak_geo, -1)
    maks = ndimage.maximum_filter(peta, size=radius)
    ys, xs = np.nonzero((peta == maks) & (peta > radius * 0.6))
    urut = np.argsort(-peta[ys, xs])
    hasil = []
    for i in urut:
        p = np.array([xs[i], ys[i]], float)
        if all(np.hypot(*(p - q)) > radius * 0.6 for q in hasil):
            hasil.append(p)
    return hasil[:40]


def tata_rantai(keluarga, alpha, opsi):
    """Daftar rantai dengan titik yang sudah ditempelkan ke siluet.

    Template diperiksa lagi pada titik pemakaian, bukan hanya saat audit terpisah.
    Dengan demikian perubahan opsi/definisi template yang cacat ditolak sebelum
    proses pencarian jalur pada siluet dimulai.
    """
    if keluarga not in RANTAI:
        raise ValueError(f"Keluarga template tidak dikenal: {keluarga}")
    audit = audit_struktur_template(keluarga, opsi or {})
    ringkas = audit["families"][0]
    if ringkas["status"] != "valid":
        daftar_masalah = ", ".join(ringkas["issues"][:12])
        raise ValueError(f"Template rangka {keluarga} tidak valid: {daftar_masalah}")
    buat, pusat = RANTAI[keluarga]
    daftar = buat(opsi or {})
    mask = _peta(alpha)
    H, W = mask.shape
    skala = np.array([W - 1, H - 1], float)
    g = _Graf(mask)
    dt = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    medial = _Graf(mask, 1.0 / (dt ** 1.5 + 0.5))
    yy, xx = np.nonzero(mask)

    def dalam(p):
        """Titik di dalam siluet yang terdekat."""
        x, y = np.clip(np.asarray(p) * skala, 0, skala)
        if mask[int(y), int(x)]:
            return np.array([x, y])
        i = np.argmin((xx - x) ** 2 + (yy - y) ** 2)
        return np.array([xx[i], yy[i]], float)

    c = dalam(pusat)
    geo = dijkstra(g.A, directed=False, indices=g.dekat(*c))
    ujung = _tonjolan(mask, geo, g, max(5, int(0.09 * max(W, H))))

    # pasangkan ujung rantai dengan tonjolan siluet (penugasan optimal)
    dicari = [k for k, r in enumerate(daftar) if r["cari"]]
    cocok = {}
    if dicari and ujung:
        biaya = np.array([[np.linalg.norm(u / skala - daftar[k]["titik"][-1]) for u in ujung] for k in dicari])
        batas = 0.24
        biaya_penuh = np.c_[np.where(biaya < batas, biaya, 10), np.full((len(dicari),) * 2, batas)]
        for i, j in zip(*linear_sum_assignment(biaya_penuh)):
            if j < len(ujung) and biaya[i, j] < batas:
                cocok[dicari[i]] = ujung[j]

    def jalur(a, b, pecahan):
        ia, ib = medial.dekat(*a), medial.dekat(*b)
        _, pra = dijkstra(medial.A, directed=False, indices=ia, return_predecessors=True)
        rute = [ib]
        while pra[rute[-1]] >= 0:
            rute.append(pra[rute[-1]])
        p = medial.yx[rute[::-1]][:, ::-1].astype(float)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        return [np.array([np.interp(f * s[-1], s, p[:, 0]), np.interp(f * s[-1], s, p[:, 1])]) for f in pecahan]

    for k, r in enumerate(daftar):
        asli = [np.array(t) for t in r["titik"]]
        awal = dalam(asli[0])
        panjang = np.r_[0, np.cumsum([np.linalg.norm(b - a) for a, b in zip(asli, asli[1:])])]
        pecahan = panjang[1:-1] / max(panjang[-1], 1e-6)
        akhir = cocok.get(k)
        if akhir is None:
            akhir = dalam(asli[-1])
            lurus = not r["cari"]
        else:
            lurus = False
        if lurus:
            tengah = [dalam(t) for t in asli[1:-1]]
        else:
            tengah = jalur(awal, akhir, pecahan)
            if sum(np.linalg.norm(b - a) for a, b in zip([awal, *tengah], [*tengah, akhir])) \
                    > 2.2 * max(np.linalg.norm(akhir - awal), 8):
                tengah = [dalam(t) for t in asli[1:-1]]      # jalurnya memutar jauh
        r["titik"] = [tuple(np.clip(p / skala, 0, 1).round(4).tolist()) for p in [awal, *tengah, akhir]]
    return daftar, tuple((c / skala).round(4).tolist())


def tata_mekanik(keluarga, alpha, abu, opsi):
    """Bagian mekanik; roda/gigi/rotor dicari dengan transformasi Hough."""
    daftar = MEKANIK[keluarga](opsi)
    bulat = [b for b in daftar if b["bentuk"] == "lingkaran"]
    asli = alpha > 127
    ys, xs = np.nonzero(asli)
    y0, x0 = ys.min(), xs.min()
    H, W = ys.max() - y0 + 1, xs.max() - x0 + 1
    if not bulat or abu is None:
        return daftar
    sk = 500 / max(W, H)
    g = cv2.resize(abu[y0:y0 + H, x0:x0 + W], None, fx=sk, fy=sk, interpolation=cv2.INTER_AREA)
    m = cv2.resize(asli[y0:y0 + H, x0:x0 + W].astype(np.uint8), g.shape[::-1]) > 0
    g = np.where(m, g, 255).astype(np.uint8)
    g = cv2.medianBlur(g, 5)
    h, w = g.shape
    hasil = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2, minDist=0.12 * max(w, h), param1=90, param2=32,
                             minRadius=int(0.05 * max(w, h)), maxRadius=int(0.48 * max(w, h)))
    if hasil is None:
        return daftar
    temu = [c for c in hasil[0] if m[min(int(c[1]), h - 1), min(int(c[0]), w - 1)]]
    if not temu:
        return daftar
    biaya = np.array([[np.hypot(c[0] / w - b["a"][0], c[1] / h - b["a"][1])
                       + abs(c[2] / w - (b["b"][0] - b["a"][0])) for c in temu] for b in bulat])
    for i, j in zip(*linear_sum_assignment(biaya)):
        if biaya[i, j] < 0.45:
            cx, cy, r = temu[j]
            if keluarga == "gigi":
                r = r * 1.14                  # sertakan gerigi
            b = bulat[i]
            b["a"] = (round(float(cx / w), 4), round(float(cy / h), 4))
            b["b"] = (round(float((cx + r) / w), 4), b["a"][1])
            b["poros"] = b["a"]
    return daftar


# ---------------------------------------------------------------- bentuk untuk editor
def titik_editor(keluarga, alpha, abu, opsi):
    """Semua titik yang bisa digeser pengguna, beserta garis/lingkaran/kotaknya."""
    titik, bentuk = {}, []
    if keluarga in RANTAI:
        daftar, pusat = tata_rantai(keluarga, alpha, opsi)
        titik["akar"] = pusat
        for r in daftar:
            n = len(r["titik"]) - 1
            nama = [f"{r['nama']}{i}" for i in range(n)] + [f"{r['nama']}_ujung"]
            titik.update(zip(nama, r["titik"]))
            bentuk.append(["garis", r["induk"], nama[0]])
            bentuk += [["garis", a, b] for a, b in zip(nama, nama[1:])]
    else:
        for b in tata_mekanik(keluarga, alpha, abu, opsi):
            n = b["nama"]
            titik[f"{n}_a"], titik[f"{n}_b"], titik[f"{n}_poros"] = b["a"], b["b"], b["poros"]
            bentuk.append([b["bentuk"], f"{n}_a", f"{n}_b"])
    return dict(titik={k: [float(v[0]), float(v[1])] for k, v in titik.items()}, bentuk=bentuk)
