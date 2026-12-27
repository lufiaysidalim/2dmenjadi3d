"""Bentuk karakter berkaki empat (acuan SA-005, 007, 011-013, 016, 019-022, 024, 025, 030).

Satuan: tinggi punggung kira-kira 1. Semua angka diambil dari perbandingan pada gambar acuan.
Daftar badan/leher: (z, y, setengah lebar, setengah tinggi atas, bawah) dari belakang ke depan.
Kepala: (y, z) pusat dan h = setengah lebarnya; ukuran wajah dan telinga mengikuti h.
"""
import numpy as np

from figur import (Figur, X, Y, Z, acak, badan, batang, bola, campur, corak, jalur_loreng, kerucut, loft,
                   nada, pipih, rgb, satuan, sepanjang)

GERAK = ["Idle", "Graze", "Walk", "Run"]


def ambil(w, *nama):
    return rgb(next((w[n] for n in nama if n in w), w["badan"]))


def perut_terang(atas, bawah, batas=-0.5):
    def f(P, N):
        c = atas(P, N) if callable(atas) else np.tile(rgb(atas), (len(P), 1))
        c = np.array(c, float)
        c[N[:, 1] < batas] = rgb(bawah)
        return c
    return f


# ---------------------------------------------------------------- kepala
# (z, y, rx, atas, bawah) dalam satuan h dari pusat kepala
KEPALA = {
    "kucing": dict(
        tengkorak=[(-.95, 0, .52, .55, .5), (-.45, .03, .96, .86, .76), (.15, -.04, 1.04, .82, .8),
                   (.64, -.04, .74, .6, .6)],
        moncong=[(.45, -.3, .56, .34, .36), (.88, -.32, .48, .28, .32), (1.08, -.36, .3, .2, .22)],
        hidung=(-.17, 1.1, .17, .1), mata=((.43, .2, .88), .1)),
    "anjing": dict(
        tengkorak=[(-.9, 0, .55, .55, .5), (-.4, .06, .95, .78, .72), (.15, .02, .9, .68, .7),
                   (.6, -.06, .55, .42, .52)],
        moncong=[(.45, -.22, .5, .3, .36), (1.1, -.3, .34, .22, .26), (1.66, -.34, .22, .17, .2)],
        hidung=(-.2, 1.68, .19, .13), mata=((.52, .26, .82), .1)),
    "hyena": dict(
        tengkorak=[(-.9, 0, .58, .57, .52), (-.4, .06, .98, .8, .74), (.15, .02, .92, .7, .72),
                   (.62, -.06, .62, .46, .56)],
        moncong=[(.45, -.22, .56, .35, .4), (.95, -.3, .44, .29, .32), (1.34, -.34, .3, .23, .24)],
        hidung=(-.18, 1.36, .24, .16), mata=((.52, .27, .82), .1)),
    "beruang": dict(
        tengkorak=[(-.9, 0, .65, .62, .6), (-.4, .02, 1.02, .86, .82), (.2, 0, .94, .76, .8),
                   (.62, -.1, .6, .46, .58)],
        moncong=[(.45, -.28, .5, .34, .36), (1.0, -.34, .39, .27, .3), (1.27, -.36, .28, .2, .22)],
        hidung=(-.22, 1.3, .21, .14), mata=((.42, .25, .87), .085)),
    "sapi": dict(
        tengkorak=[(-.8, .1, .62, .55, .55), (-.3, .14, .9, .7, .7), (.3, .02, .76, .56, .62),
                   (.8, -.28, .52, .4, .46)],
        moncong=[(.62, -.34, .52, .38, .38), (1.12, -.66, .56, .36, .38), (1.45, -.84, .48, .3, .32)],
        hidung=None, mata=((.8, .26, .55), .12)),
    "rusa": dict(
        tengkorak=[(-.8, .05, .55, .55, .5), (-.3, .1, .86, .74, .66), (.3, 0, .68, .55, .56),
                   (.8, -.2, .44, .34, .42)],
        moncong=[(.6, -.3, .43, .3, .34), (1.2, -.5, .31, .23, .26), (1.66, -.66, .22, .17, .18)],
        hidung=(-.56, 1.7, .2, .13), mata=((.8, .22, .55), .12)),
    "kelinci": dict(
        tengkorak=[(-.95, 0, .5, .56, .5), (-.45, .06, .92, .92, .78), (.15, 0, .94, .82, .8),
                   (.65, -.16, .64, .54, .6)],
        moncong=[(.48, -.36, .58, .36, .36), (.92, -.38, .42, .29, .29), (1.1, -.4, .22, .18, .18)],
        hidung=(-.24, 1.12, .14, .09), mata=((.74, .17, .64), .17)),
    "tikus": dict(
        tengkorak=[(-.9, 0, .55, .55, .5), (-.4, .03, .92, .84, .72), (.2, -.02, .76, .66, .62),
                   (.75, -.18, .46, .4, .42)],
        moncong=[(.6, -.28, .43, .32, .3), (1.15, -.4, .26, .21, .2), (1.5, -.47, .13, .11, .1)],
        hidung=(-.45, 1.54, .13, .1), mata=((.7, .15, .7), .14)),
    "trenggiling": dict(
        tengkorak=[(-.9, 0, .55, .55, .5), (-.3, .02, .84, .72, .66), (.3, -.1, .62, .5, .52)],
        moncong=[(.2, -.18, .54, .36, .38), (1.1, -.44, .29, .23, .23), (1.9, -.64, .15, .12, .12)],
        hidung=(-.62, 1.93, .14, .11), mata=((.85, .1, .5), .13)),
}


def _kepala(f, s, w, c, wajah=None, warna=None, mata=None, kilau="#f2eee6", mulut=True, bagi=1, garis=None):
    """Tengkorak, moncong, hidung, mulut, dan mata. Kembalikan (pusat, h, nomor bagian awal)."""
    y, z, h = s["kepala"]
    pusat = np.array([0.0, y, z])
    k = KEPALA[s["tipe"]]
    awal = len(f.v)
    ubah = lambda baris: [(a * h + z, b * h + y, rx * h, at * h, bw * h) for a, b, rx, at, bw in baris]
    dasar = warna if warna is not None else ambil(w, "kepala", "badan")
    bawah = ambil(w, "moncong", "perut", "kepala", "badan")
    kulit = wajah or perut_terang(dasar, bawah, -0.3)
    f.tambah(badan(ubah(k["tengkorak"]), n=12, kotak=.9), kulit, "leher:1", bagi, garis)
    moncong = ambil(w, "moncong", "perut", "kepala", "badan")
    f.tambah(badan(ubah(k["moncong"]), n=10, kotak=.9), s.get("warna_moncong", moncong), "leher:1", bagi)
    gelap = ambil(w, "hidung") if "hidung" in w else nada(w["badan"], .32)
    if k["hidung"]:
        hy, hz, hl, ht = k["hidung"]
        a = pusat + h * np.array([0, hy, hz])
        f.tambah(loft([(0, a[1] + .02 * h, a[2] - .14 * h, hl * h, ht * h * .7, ht * h * .3),
                       (0, a[1] - .01 * h, a[2] + .02 * h, hl * h * .8, ht * h * .6, ht * h * .9),
                       (0, a[1] - .02 * h, a[2] + .07 * h, hl * h * .4, ht * h * .3, ht * h * .5)], n=8), gelap,
                 "leher:1")
    else:                                                       # sapi: dua lubang hidung di moncong lebar
        ujung = k["moncong"][-1]
        for t in (-1, 1):
            p = pusat + h * np.array([t * .24, ujung[1] + .02, ujung[0] - .02])
            f.tambah(bola(p, .1 * h, .08 * h, .07 * h, n=8, lapis=4), gelap, "leher:1")
    if mulut:
        m = k["moncong"]
        for t in (-1, 1):
            titik = [pusat + h * np.array([0, m[-1][1] - m[-1][4] * .42, m[-1][0] + .02])]
            for a, b, rx, at, bw in m[::-1]:
                titik.append(pusat + h * np.array([t * rx * .96, b - bw * .5, a - .03]))
            f.tambah(batang(titik, .024 * h, n=4), nada(gelap, .9), "leher:1")
    arah, r = k["mata"]
    f.mata(pusat, arah, s.get("mata_r", r) * h, "leher:1", mata or w.get("mata", "#141110"), kilau, mulai=awal)
    return pusat, h, awal


def _telinga(f, pusat, h, titik, lebar, tebal, luar, dalam, hadap=(.25, 0, 1), masuk=.62):
    """Sepasang daun telinga dengan lekuk dalam."""
    for s in (-1, 1):
        p = pusat + h * np.array([(s * x, y, z) for x, y, z in titik])
        muka = satuan((s * hadap[0], hadap[1], hadap[2]))
        lbr = h * np.asarray(lebar, float)
        f.tambah(pipih(p, lbr, tebal * h, muka, n=8), luar, "leher:1")
        t = np.linspace(.14, len(p) - 1 - .2, 4)
        di = np.stack([np.interp(t, np.arange(len(p)), p[:, i]) for i in range(3)], 1) + muka * tebal * h * .7
        f.tambah(pipih(di, np.interp(t, np.arange(len(p)), lbr) * masuk, tebal * h * .5, muka, n=8), dalam, "leher:1")


# ---------------------------------------------------------------- kaki
def _ruas(f, a, b, ra, rb, warna, sendi, bagi=1, garis=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.array([.05, .2, .72, .95])
    r = np.array([ra * .8, ra, rb * 1.02, rb * .82])
    f.tambah(batang(a + np.outer(t, b - a), r, n=8), warna, sendi, bagi, garis)


def _cakar(f, x, z, w_, L, h, warna, sendi, kuku=None, bagi=1):
    """Telapak bercakar dengan tiga jari."""
    f.tambah(loft([(x, h * .5, z - .45 * L, w_ * .68, h * .4, h * .5), (x, h * .58, z - .15 * L, w_, h * .5, h * .58),
                   (x, h * .44, z + .2 * L, w_ * 1.02, h * .42, h * .44)], n=8), warna, sendi, bagi)
    for dx in (-.62, 0, .62):
        px = x + dx * w_
        f.tambah(loft([(px, h * .28, z + .12 * L, w_ * .35, h * .3, h * .28),
                       (px, h * .28, z + .4 * L, w_ * .34, h * .28, h * .28),
                       (px, h * .2, z + .54 * L, w_ * .22, h * .14, h * .2)], n=6), warna, sendi)
        if kuku is not None:
            f.tambah(kerucut((px, h * .2, z + .5 * L), (px, 0.004, z + .74 * L), w_ * .14, 5), kuku, sendi)


def _kuku(f, x, z, r, warna, sendi):
    """Kuku belah (sapi, rusa)."""
    for s in (-1, 1):
        f.tambah(batang([(x + s * r * .46, r * 1.25, z - r * .15), (x + s * r * .55, 0, z + r * .2)],
                        [r * .5, r * .72], n=6), warna, sendi)


def _jari(f, x, z, r, L, warna, sendi, y=None):
    """Telapak berjari panjang (tikus)."""
    y = r * .9 if y is None else y
    f.tambah(bola((x, y, z), r, r * .7, r, n=8, lapis=5), warna, sendi)
    for dx in (-.95, -.35, .35, .95):
        f.tambah(batang([(x + dx * r * .5, y * .8, z + r * .4), (x + dx * L * .42, r * .34, z + L * .62),
                         (x + dx * L * .62, r * .16, z + L * (1.0 - .18 * abs(dx)))],
                        [r * .34, r * .25, r * .07], n=5), warna, sendi)


def _kaki(f, s, w, corak_kaki=None, garis=None):
    """Empat kaki: bola sendi, ruas meruncing, paha belakang lebar, dan telapak."""
    warna = corak_kaki if corak_kaki is not None else ambil(w, "kaki", "badan")
    sendi = ambil(w, "sendi") if "sendi" in w else nada(w["badan"], .86)
    telapak = ambil(w, "telapak", "kaki", "badan")
    bagi = 4 if corak_kaki is not None else 1
    for nama, depan in (("depan", True), ("blk", False)):
        k = s["depan" if depan else "blk"]
        for huruf, sisi in (("A", 1), ("B", -1)):
            x = sisi * k["x"]
            titik = [np.array([x, y, z]) for y, z in k["titik"]]
            titik[0][0] = x * k.get("masuk", .92)
            rantai = f"kaki_{nama}{huruf}"
            f.tulang(rantai, "kaki", titik, induk="punggung:1" if depan else "akar", sisi=sisi,
                     urut=0 if depan else 1, lutut=1 if depan else -1)
            j0, j1, j2 = (f"{rantai}:{i}" for i in range(3))
            ra, rm, rb = k["r"]
            P0, P1, P2, P3 = titik
            if depan:
                bahu = k["bahu"]
                p = P0 + [sisi * bahu * .35, 0, 0]
                f.tambah(bola(p, bahu * .85, bahu, bahu, n=12, lapis=8), s.get("warna_bahu", sendi), j0)
                _ruas(f, P0 + [0, -bahu * .25, 0], P1, ra, rm, warna, j0, bagi, garis)
            else:
                lebar, tebal = k["paha"]
                atas = P0 + [0, lebar * .55, 0]
                tengah = P0 * .45 + P1 * .55
                f.tambah(pipih([atas, P0 + [0, lebar * .05, 0], tengah, P1 * .9 + P0 * .1],
                               [lebar * .55, lebar, lebar * .7, lebar * .36],
                               [tebal * .6, tebal, tebal * .85, tebal * .6], (sisi, 0, 0), n=10),
                         s.get("warna_paha", warna), j0, bagi, garis)
            f.tambah(bola(P1, rm * .98, n=10, lapis=6), sendi, j1)
            _ruas(f, P1, P2, rm * 1.08, rb, warna, j1, bagi, garis)
            f.tambah(bola(P2, rb * .95, n=10, lapis=6), sendi, j2)
            tw, tl, th = k["tapak"]
            jenis = s.get("telapak", "cakar")
            if jenis == "kuku":
                _ruas(f, P2, (x, th * 1.3, P3[2]), rb * 1.0, rb * .95, warna, j2)
                f.tambah(bola((x, th * 1.45, P3[2]), rb * 1.05, n=8, lapis=5), sendi, j2)
                _kuku(f, x, P3[2], tw, telapak, j2)
            elif jenis == "jari":
                _ruas(f, P2, (x, th, P3[2]), rb * .95, rb * .75, warna, j2)
                _jari(f, x, P3[2], tw, tl, telapak, j2)
            else:
                _ruas(f, P2, (x, th * .75, P3[2]), rb * 1.0, rb * 1.12, warna, j2, bagi, garis)
                _cakar(f, x, P3[2], tw, tl, th, telapak, j2, s.get("kuku"))


# ---------------------------------------------------------------- badan, leher, ekor
def _rangka_badan(f, s):
    b = np.asarray(s["badan"], float)
    zd, zb = s["depan"]["titik"][0][1], s["blk"]["titik"][0][1]
    yt = float(np.median(b[:, 1]))
    f.tulang("punggung", "tulang", [(0, yt, zb * .4), (0, yt, (zb + zd) / 2), (0, yt, zd)])
    l = s["leher"]
    y, z, _ = s["kepala"]
    f.tulang("leher", "leher", [(0, l[0][1], l[0][0]), (0, l[1][1], l[1][0]), (0, y, z)], induk="punggung:1")
    return ("z", [(zb, "akar"), ((zb + zd) / 2, "punggung:0"), (zd, "punggung:1")])


def _badan(f, s, w, warna, bagi=1, n=14, leher=None, garis=None):
    bobot = _rangka_badan(f, s)
    f.tambah(badan(s["badan"], n=n), warna, bobot, bagi, garis)
    f.tambah(badan(s["leher"], n=12), leher if leher is not None else warna, ("halus", "leher"), bagi,
             garis if leher is None else None)
    a, b = np.array(s["leher"][0]), np.array(s["leher"][1])                 # cincin pemisah leher
    cincin = [a + (b - a) * t for t in (.22, .42)]
    f.tambah(badan([(c[0], c[1], c[2] * 1.07, c[3] * 1.07, c[4] * 1.07) for c in cincin], n=12),
             nada(w["badan"], .72), ("halus", "leher"))


def _ekor(f, titik, jari, warna, n=8, bagi=1, k=1, peran="ekor", garis=None):
    titik = np.array([(0.0, t[0], t[1]) if len(t) == 2 else t for t in titik], float)
    awal = np.r_[0, np.cumsum(np.linalg.norm(np.diff(titik, axis=0), axis=1))]
    t = np.linspace(0, awal[-1], 4)
    sendi = np.stack([np.interp(t, awal, titik[:, i]) for i in range(3)], 1)
    f.tulang("ekor", peran, sendi)
    f.tambah(batang(titik, jari, n=n, k=k), warna, ("halus", "ekor"), bagi, garis)
    return titik


def _figur(s):
    y = float(np.median(np.asarray(s["badan"])[:, 1]))
    return Figur((0, y, s["blk"]["titik"][0][1]))


# ---------------------------------------------------------------- kucing besar
HARIMAU = dict(
    badan=[(-.95, .84, .1, .1, .1), (-.83, .82, .26, .22, .22), (-.55, .79, .31, .24, .27),
           (-.12, .76, .28, .22, .27), (.26, .78, .34, .27, .34), (.54, .8, .35, .28, .32), (.74, .8, .18, .18, .2)],
    leher=[(.5, .86, .26, .22, .24), (.74, .99, .23, .21, .23), (.95, 1.06, .2, .19, .2)],
    kepala=(1.11, 1.08, .31), tipe="kucing",
    depan=dict(x=.27, titik=[(.72, .5), (.43, .46), (.16, .55), (0, .6)], r=(.13, .105, .092), bahu=.17,
               tapak=(.13, .27, .11)),
    blk=dict(x=.24, titik=[(.76, -.68), (.45, -.52), (.2, -.8), (0, -.72)], r=(.13, .1, .085), paha=(.24, .13),
             tapak=(.12, .26, .1)),
)


def harimau(w):
    s = dict(HARIMAU)
    f = _figur(s)
    gelap, perut, dasar = rgb("#3b2a20"), rgb(w["perut"]), rgb(w["badan"])
    y, z, h = s["kepala"]

    def garis(P):                                             # loreng badan: pita yang meruncing ke perut
        fase = (P[:, 2] + .05 * np.sin(P[:, 1] * 7) + .02 * np.abs(P[:, 0]) / .3) / .175
        lebar = .38 * np.clip((P[:, 1] - .62 + .06 * np.sin(P[:, 2] * 11)) / .28, 0, 1)
        return jalur_loreng(fase, lebar)

    def bawah_putih(c, P, N):
        c[(N[:, 1] < -.5) | ((P[:, 1] < .6 + .05 * np.sin(P[:, 2] * 9)) & (N[:, 1] < -.1))] = perut
        c[(P[:, 2] > .55) & (N[:, 2] > .5) & (P[:, 1] < .86)] = perut

    def garis_kaki(P):
        fase = (P[:, 1] + .03 * np.sin(P[:, 2] * 14)) / .15
        lebar = .26 * ((P[:, 1] > .2) & (P[:, 1] < .66))
        return jalur_loreng(fase, lebar)

    kulit = corak(dasar, gelap, garis, bawah_putih)
    _badan(f, s, w, kulit, bagi=5, garis=garis)

    def garis_wajah(P):
        dx, dy, dz = P[:, 0] / h, (P[:, 1] - y) / h, (P[:, 2] - z) / h
        dahi = jalur_loreng(dy / .28 + np.abs(dx) * .8, .3 * ((dy > .3) & (np.abs(dx) < .52) & (dz > .1)))
        samping = jalur_loreng((dy - .3 * np.abs(dx)) / .3, .3 * np.clip((np.abs(dx) - .55) * 3, 0, 1) * (dy < .42))
        atas = jalur_loreng((dz + .5 * np.abs(dx)) / .36, .32 * ((dy > .5) & (dz <= .1)))
        return np.minimum(np.minimum(dahi, samping), atas)

    def putih_wajah(c, P, N):
        dx, dy, dz = P[:, 0] / h, (P[:, 1] - y) / h, (P[:, 2] - z) / h
        sisa = np.asarray(garis_wajah(P)) >= 0
        c[sisa & (((dy < -.18) & (dz > -.3)) | ((np.abs(dx) > .62) & (dy < .18) & (dz > -.35)))] = perut

    s["warna_moncong"] = perut
    _kaki(f, s, w, corak(ambil(w, "kaki"), gelap, garis_kaki), garis_kaki)
    pusat, h, awal = _kepala(f, s, w, None, wajah=corak(dasar, gelap, garis_wajah, putih_wajah), bagi=5,
                             garis=garis_wajah, kilau=None)
    for t in (-1, 1):                                       # alis putih dan jumbai pipi
        p = f.tembus(pusat, (t * .42, .46, .86), awal)
        f.tambah(pipih([p + [-t * .05, -.012, 0], p, p + [t * .07, .03, -.02]], [.014, .036, .014], .018,
                       (0, 0, 1), n=6), perut, "leher:1")
        for dy, pj in ((-.12, 1.28), (-.34, 1.34), (-.55, 1.18)):
            f.tambah(kerucut(pusat + h * np.array([t * .78, dy, .05]),
                             pusat + h * np.array([t * pj, dy - .2, -.1]), .2 * h, 5), perut, "leher:1")
    _telinga(f, pusat, h, [(.6, .58, -.2), (.76, 1.0, -.24), (.84, 1.26, -.25)], [.34, .3, .12], .1,
             rgb(w["telinga"]), rgb(w["telinga_dalam"]))
    jalur = [(.88, -.9), (.7, -1.15), (.47, -1.32), (.36, -1.52), (.42, -1.7), (.54, -1.76)]
    belok = [0, 0, 0, -.05, -.13, -.21]
    jalur = [(x_, a, b) for x_, (a, b) in zip(belok, jalur)]
    pts = jalur
    total = float(np.linalg.norm(np.diff(np.array(pts), axis=0), axis=1).sum())

    def garis_ekor(P):
        t = sepanjang(P, pts)
        return np.where(t > total - .13, -.1, jalur_loreng(t / .2, .42))

    _ekor(f, jalur, [.085, .072, .064, .06, .058, .045], corak(dasar, gelap, garis_ekor), bagi=4, k=2,
          garis=garis_ekor)
    return f, "kaki4", GERAK


SINGA = dict(HARIMAU, kepala=(1.17, 1.07, .285), leher=[(.5, .88, .27, .23, .25), (.74, 1.02, .24, .22, .24),
                                                       (.93, 1.12, .2, .2, .2)])


def _surai(f, pusat, h, warna, dalam):
    """Surai: lapisan jumbai segitiga mengelilingi kepala sampai dada; wajah dibiarkan terbuka."""
    inti = pusat + h * np.array([0, -.3, -.55])
    f.tambah(bola(inti, 1.34 * h, 1.58 * h, .98 * h, n=14, lapis=8), dalam, "leher:1")
    jari = np.array([1.5, 1.75, 1.18]) * h
    n = 170
    emas = np.pi * (3 - 5 ** .5)
    r_ = acak(n * 3, 11).reshape(n, 3)
    terang = nada(warna, 1.22)
    for i in range(n):
        yy = 1 - 2 * (i + .5) / n
        rr = (1 - yy * yy) ** .5
        d = np.array([np.cos(emas * i) * rr, yy, np.sin(emas * i) * rr])
        if d[2] > .42 and abs(d[0]) < .7 and -.62 < d[1] < .72:          # bukaan wajah
            continue
        pangkal = inti + d * jari * .72
        arah = satuan(d + np.array([0, -.75, -.45 - .2 * r_[i, 0]]))
        pj = h * (.62 + .34 * r_[i, 1])
        lebar = h * (.3 + .1 * r_[i, 2])
        tepi = d[2] > .1
        c = terang if tepi and d[1] > -.3 else (warna if r_[i, 2] < .55 else dalam)
        ujung = inti + d * jari * .9 + arah * pj * .6
        f.tambah(pipih([pangkal, (pangkal + ujung) / 2 + d * h * .09, ujung], [lebar * .75, lebar, .012 * h],
                       [.14 * h, .12 * h, .008 * h], d, n=6), c, "leher:1")


def singa(w):
    s = dict(SINGA)
    f = _figur(s)
    kulit = perut_terang(rgb(w["badan"]), rgb(w["perut"]), -.55)
    _badan(f, s, w, kulit)
    _kaki(f, s, w)
    s["warna_moncong"] = ambil(w, "moncong")
    pusat, h, awal = _kepala(f, s, w, None, kilau=None)
    _telinga(f, pusat, h, [(.66, .62, -.18), (.85, 1.02, -.2), (.95, 1.26, -.22)], [.34, .3, .12], .12,
             rgb(w["telinga"]), nada(w["telinga"], 1.35))
    _surai(f, pusat, h, rgb(w["surai"]), nada(w["surai"], .82))
    jalur = [(.88, -.9), (.66, -1.1), (.42, -1.18), (.26, -1.3), (.24, -1.46)]
    _ekor(f, jalur, [.07, .048, .038, .034, .036], rgb(w["badan"]), k=1)
    ujung = np.array([0, .24, -1.46])
    for dx, dy in ((0, 0), (.05, .02), (-.05, .02), (0, -.05)):
        f.tambah(kerucut(ujung + [0, 0, .06], ujung + [dx * 1.6, dy * 1.4 - .03, -.2], .075, 6),
                 nada(w["surai"], .62), "ekor:2")
    return f, "kaki4", GERAK


# ---------------------------------------------------------------- serigala dan hyena
SERIGALA = dict(
    badan=[(-.82, .9, .07, .08, .08), (-.68, .88, .2, .2, .19), (-.36, .85, .2, .18, .18), (0, .83, .21, .19, .23),
           (.3, .85, .28, .25, .32), (.55, .9, .25, .24, .26), (.7, .93, .12, .14, .14)],
    leher=[(.46, .93, .22, .21, .24), (.67, 1.13, .19, .19, .21), (.83, 1.3, .15, .16, .17)],
    kepala=(1.4, .96, .235), tipe="anjing",
    depan=dict(x=.21, titik=[(.78, .47), (.47, .43), (.18, .5), (0, .54)], r=(.095, .072, .06), bahu=.13,
               tapak=(.085, .21, .085)),
    blk=dict(x=.18, titik=[(.84, -.6), (.53, -.45), (.25, -.73), (0, -.66)], r=(.095, .07, .056), paha=(.2, .09),
             tapak=(.08, .2, .08)),
)


def serigala(w):
    s = dict(SERIGALA)
    f = _figur(s)
    dasar, perut = rgb(w["badan"]), rgb(w["perut"])

    def kulit(P, N):
        c = np.tile(dasar, (len(P), 1))
        c[(N[:, 1] < -.45) | ((P[:, 2] > .45) & (N[:, 2] > .35) & (np.abs(P[:, 0]) < .14) & (P[:, 1] < 1.2))] = perut
        return c

    s["warna_bahu"] = nada(dasar, .92)
    _badan(f, s, w, kulit, bagi=2)
    _kaki(f, s, w)
    y, z, h = s["kepala"]

    def wajah(P, N):
        c = np.tile(dasar, (len(P), 1))
        dx, dy, dz = P[:, 0] / h, (P[:, 1] - y) / h, (P[:, 2] - z) / h
        c[(dy < -.08) & (dz > -.4)] = perut
        c[(dy > .25) & (np.abs(dx) < .28) & (dz > -.1)] = nada(dasar, .9)
        return c

    s["warna_moncong"] = perut
    pusat, h, awal = _kepala(f, s, w, None, wajah=wajah, bagi=2, kilau=None)
    f.tambah(badan([(z + .4 * h, y - .02 * h, .34 * h, .16 * h, .1 * h), (z + 1.62 * h, y - .2 * h, .13 * h, .08 * h,
                    .05 * h)], n=8), nada(dasar, .95), "leher:1")           # batang hidung abu di atas moncong
    for t in (-1, 1):
        for dy, pj, dz in ((.02, 1.42, -.35), (-.25, 1.45, -.2), (-.5, 1.22, -.1)):
            f.tambah(kerucut(pusat + h * np.array([t * .7, dy, -.1]),
                             pusat + h * np.array([t * pj, dy - .3, dz]), .24 * h, 5),
                     perut if dy < 0 else dasar, "leher:1")
    _telinga(f, pusat, h, [(.55, .52, -.3), (.74, 1.12, -.38), (.86, 1.72, -.42)], [.4, .28, .03], .1,
             rgb(w["telinga"]), rgb(w["telinga_dalam"]))
    ekor = rgb(w["ekor"])
    _ekor(f, [(.93, -.78), (.82, -1.0), (.64, -1.17), (.46, -1.27), (.33, -1.32)], [.06, .125, .145, .1, .012],
          ekor, n=9)
    for y_, z_, sisi in ((.7, -1.1, 1), (.7, -1.1, -1), (.54, -1.22, 1), (.54, -1.22, -1)):
        f.tambah(kerucut((sisi * .07, y_ + .05, z_), (sisi * .13, y_ - .13, z_ - .1), .06, 5), ekor, "ekor:1")
    return f, "kaki4", GERAK


HYENA = dict(
    badan=[(-.74, .76, .08, .08, .08), (-.62, .75, .2, .19, .18), (-.28, .78, .21, .2, .22), (.14, .86, .28, .26, .31),
           (.44, .93, .28, .28, .3), (.64, .97, .15, .18, .2)],
    leher=[(.44, .98, .22, .22, .24), (.66, 1.14, .18, .18, .2), (.82, 1.26, .15, .15, .16)],
    kepala=(1.32, .97, .265), tipe="hyena",
    depan=dict(x=.22, titik=[(.8, .45), (.48, .42), (.19, .5), (0, .54)], r=(.1, .074, .06), bahu=.14,
               tapak=(.09, .2, .09)),
    blk=dict(x=.18, titik=[(.72, -.56), (.47, -.42), (.22, -.68), (0, -.6)], r=(.09, .068, .056), paha=(.19, .09),
             tapak=(.08, .19, .08)),
)


def _bintik(pusat, jari):
    """Totol belah ketupat di kedua sisi: medan negatif di dalam totol."""
    pusat, jari = np.asarray(pusat), np.asarray(jari)

    def garis(P):
        hasil = np.full(len(P), 1.0)
        for q, r in zip(pusat, jari):
            d = np.abs(P - q)
            hasil = np.minimum(hasil, np.maximum((d[:, 1] + d[:, 2]) / r - 1, d[:, 0] / (r * 1.6) - 1))
        return hasil
    return garis


def _titik_bintik(z0, z1, y0, y1, x, n, r, biji):
    """Letak bintik pada kedua sisi dan punggung, berjarak teratur dengan sedikit geseran."""
    a = acak(n * 4, biji).reshape(n, 4)
    pusat, jari = [], []
    kol = max(1, int(round((n / 2) ** .5 * 1.3)))
    for i in range(n):
        sisi = 1 if i % 2 else -1
        j = i // 2
        u = ((j % kol) + .2 + .6 * a[i, 0]) / kol
        v = ((j // kol) + .2 + .6 * a[i, 1]) / max(1, (n // 2 - 1) // kol + 1)
        zz = z0 + (z1 - z0) * u
        yy = y0 + (y1 - y0) * v
        pusat.append((sisi * x * (1 - .55 * v ** 2), yy, zz))
        jari.append(r * (.75 + .5 * a[i, 2]))
    return np.array(pusat), jari


def hyena(w):
    s = dict(HYENA)
    f = _figur(s)
    dasar, perut, gelap = rgb(w["badan"]), rgb(w["perut"]), rgb("#5a4233")
    pusat_b, jari_b = _titik_bintik(-.68, .58, .66, 1.2, .27, 58, .052, 3)
    totol = _bintik(pusat_b, jari_b)

    def perutnya(c, P, N):
        c[N[:, 1] < -.45] = perut

    kulit = corak(dasar, gelap, totol, perutnya)
    s["warna_bahu"] = nada(dasar, .9)
    s["warna_paha"] = kulit
    _badan(f, s, w, kulit, bagi=5, garis=totol)
    _kaki(f, s, w)
    y, z, h = s["kepala"]
    moncong = rgb(w["moncong"])

    def wajah(P, N):
        c = np.tile(dasar, (len(P), 1))
        c[((P[:, 2] - z) > .3 * h) & ((P[:, 1] - y) < .05 * h)] = nada(moncong, 1.25)
        return c

    s["warna_moncong"] = moncong
    pusat, h, awal = _kepala(f, s, w, None, wajah=wajah, bagi=2, kilau=None)
    _telinga(f, pusat, h, [(.58, .52, -.3), (.88, .98, -.34), (.98, 1.38, -.36)], [.36, .46, .27], .11,
             dasar, rgb(w["telinga"]))
    leher = np.array([(0, l[1] + l[3], l[0]) for l in s["leher"]])
    for i, t in enumerate(np.linspace(0, 1, 9)):                                  # bulu tengkuk
        p = leher[2] * (1 - t) + np.array([0, 1.21, .36]) * t
        f.tambah(kerucut(p + [0, -.05, 0], p + [0, .075, -.11], .045, 4), rgb(w["ekor"]),
                 "leher:1" if i < 4 else "leher:0")
    _ekor(f, [(.86, -.7), (.7, -.86), (.54, -.95), (.4, -.98)], [.055, .085, .075, .012], rgb(w["badan"]))
    for dx in (-.04, 0, .04):
        f.tambah(kerucut((dx, .58, -.93), (dx * 2.2, .36, -1.02), .05, 5), rgb(w["ekor"]), "ekor:2")
    return f, "kaki4", GERAK


# ---------------------------------------------------------------- beruang
BERUANG = dict(
    badan=[(-.84, .72, .14, .14, .14), (-.7, .72, .37, .32, .32), (-.32, .72, .39, .32, .35), (.08, .78, .42, .37, .39),
           (.42, .85, .45, .41, .41), (.66, .82, .31, .29, .31)],
    leher=[(.5, .86, .31, .28, .3), (.72, .84, .27, .24, .27), (.9, .84, .23, .22, .23)],
    kepala=(.91, 1.03, .305), tipe="beruang",
    depan=dict(x=.36, titik=[(.7, .46), (.41, .43), (.15, .52), (0, .56)], r=(.17, .145, .125), bahu=.21,
               tapak=(.155, .31, .12)),
    blk=dict(x=.3, titik=[(.69, -.6), (.42, -.45), (.17, -.69), (0, -.61)], r=(.16, .14, .115), paha=(.28, .18),
             tapak=(.145, .3, .11)),
    kuku=rgb("#3a2c22"),
)


def beruang(w):
    s = dict(BERUANG)
    f = _figur(s)
    dasar = rgb(w["badan"])
    s["warna_bahu"] = rgb(w["sendi"])
    _badan(f, s, w, perut_terang(dasar, rgb(w["perut"]), -.55))
    _kaki(f, s, w)
    s["warna_moncong"] = rgb(w["moncong"])
    pusat, h, awal = _kepala(f, s, w, None, wajah=lambda P, N: np.tile(dasar, (len(P), 1)), kilau=None)
    _telinga(f, pusat, h, [(.64, .6, -.2), (.8, .96, -.22), (.88, 1.18, -.22)], [.34, .33, .16], .12,
             dasar, rgb(w["telinga"]))
    _ekor(f, [(.82, -.8), (.74, -.93), (.66, -.97)], [.1, .085, .02], rgb(w["ekor"]))
    return f, "kaki4", GERAK


# ---------------------------------------------------------------- sapi dan rusa
SAPI = dict(
    badan=[(-.98, .96, .14, .14, .14), (-.86, .94, .33, .25, .3), (-.48, .89, .38, .27, .39), (-.02, .86, .39, .27, .43),
           (.4, .9, .37, .29, .37), (.66, .96, .24, .22, .26)],
    leher=[(.46, 1.0, .25, .22, .28), (.72, 1.11, .19, .19, .22), (.9, 1.19, .16, .17, .18)],
    kepala=(1.29, 1.01, .255), tipe="sapi", telapak="kuku",
    depan=dict(x=.25, titik=[(.72, .48), (.44, .48), (.17, .49), (0, .5)], r=(.105, .078, .062), bahu=.14,
               tapak=(.082, .15, .075)),
    blk=dict(x=.25, titik=[(.82, -.72), (.51, -.61), (.27, -.82), (0, -.76)], r=(.1, .075, .06), paha=(.24, .11),
             tapak=(.082, .15, .075)),
)


def _bercak(gumpal):
    """Belang sapi: gumpalan besar bertepi tidak rata. gumpal: (pusat, jari-jari per sumbu)."""
    def garis(P):
        g = P + .016 * np.stack([np.sin(P[:, 1] * 13 + P[:, 2] * 5), np.sin(P[:, 2] * 11 + P[:, 0] * 7),
                                np.sin(P[:, 1] * 9 + P[:, 0] * 8)], 1)
        return np.min([np.sqrt((((g - p) / r) ** 2).sum(1)) - 1 for p, r in gumpal], axis=0)
    return garis


def sapi(w):
    s = dict(SAPI)
    f = _figur(s)
    dasar, gelap, tanduk = rgb(w["badan"]), rgb("#363632"), rgb("#d9cbab")
    belang = _bercak([((.34, 1.0, .42), (.3, .4, .26)), ((-.36, .9, .36), (.26, .4, .32)),
                                   ((.3, 1.02, -.3), (.34, .34, .26)), ((-.34, 1.08, -.34), (.34, .3, .24)),
                                   ((.02, 1.18, .08), (.2, .2, .16)), ((.3, .86, -.82), (.28, .34, .2)),
                                   ((-.26, .96, -.88), (.3, .32, .2))])
    kulit = corak(dasar, gelap, belang)
    s["warna_bahu"] = rgb(w["sendi"])
    s["warna_paha"] = rgb(w["kaki"])
    y, z, h = s["kepala"]

    def garis_wajah(P):                                        # garis putih di tengah wajah
        dx, dy, dz = P[:, 0] / h, (P[:, 1] - y) / h, (P[:, 2] - z) / h
        lebar = .32 - .08 * dy + .12 * np.clip(dz - .4, 0, 1)
        return np.where(dz < -.55, -1.0, lebar - np.abs(dx))

    _badan(f, s, w, kulit, bagi=5, leher=campur(gelap, dasar, lambda P, N: (N[:, 1] < -.6) | (P[:, 2] < .6)),
           garis=belang)
    _kaki(f, s, w)
    s["warna_moncong"] = rgb(w["moncong"])
    pusat, h, awal = _kepala(f, s, w, None, wajah=corak(gelap, dasar, lambda P: -garis_wajah(P)), bagi=4,
                             garis=garis_wajah, kilau=None, mulut=False)
    for t in (-1, 1):
        f.tambah(batang([pusat + h * np.array(p) for p in ((t * .5, .62, -.2), (t * 1.0, .92, -.18),
                        (t * 1.18, 1.34, -.05), (t * 1.05, 1.72, .12))], np.array([.2, .15, .09, .02]) * h, n=8, k=2),
                 tanduk, "leher:1")
    _telinga(f, pusat, h, [(.72, .3, -.35), (1.22, .36, -.42), (1.62, .32, -.46), (1.9, .24, -.48)],
             [.16, .34, .28, .04], .1, rgb(w["telinga"]), nada(w["telinga"], 1.5), hadap=(0, .1, 1))
    _ekor(f, [(1.08, -.94), (.95, -1.04), (.72, -1.07), (.52, -1.07)], [.06, .035, .03, .028], rgb(w["ekor"]))
    for dx, dz in ((0, 0), (.035, 0), (-.035, 0), (0, -.03)):
        f.tambah(kerucut((dx * .4, .56, -1.07), (dx * 2, .3, -1.08 + dz), .06, 5), gelap, "ekor:2")
    f.tambah(bola((0, .5, -.34), .17, .1, .2, n=10, lapis=5), rgb("#d9bcb4"), "akar")          # ambing
    return f, "kaki4", GERAK


RUSA = dict(
    badan=[(-.62, .99, .08, .09, .09), (-.5, .98, .22, .2, .2), (-.2, .96, .22, .19, .22), (.1, .95, .23, .2, .26),
           (.35, .98, .27, .22, .3), (.52, 1.01, .13, .13, .16)],
    leher=[(.34, 1.03, .17, .17, .21), (.5, 1.27, .125, .12, .145), (.6, 1.52, .1, .105, .105)],
    kepala=(1.66, .68, .205), tipe="rusa", telapak="kuku",
    depan=dict(x=.17, titik=[(.9, .37), (.62, .35), (.31, .38), (0, .4)], r=(.092, .064, .05), bahu=.14,
               tapak=(.068, .13, .07)),
    blk=dict(x=.15, titik=[(.93, -.45), (.63, -.33), (.35, -.55), (0, -.49)], r=(.096, .063, .048), paha=(.22, .11),
             tapak=(.068, .13, .07)),
)

TANDUK = [([(.34, .7, -.2), (.85, 1.45, -.45), (1.45, 2.15, -.45), (1.72, 2.85, -.15), (1.55, 3.45, .2)],
           [.15, .13, .11, .085, .025]),
          ([(.62, 1.14, -.34), (.66, 1.6, .05), (.62, 2.05, .25)], [.09, .06, .015]),
          ([(1.2, 1.86, -.45), (1.05, 2.4, -.5), (1.0, 2.95, -.4)], [.085, .055, .015]),
          ([(1.66, 2.62, -.26), (2.15, 2.85, -.2), (2.4, 3.3, -.1)], [.07, .045, .012])]


def _tanduk_rusa(f, pusat, h, warna):
    for t in (-1, 1):
        for titik, r in TANDUK:
            f.tambah(batang([pusat + h * np.array([t * x, y, z]) for x, y, z in titik], np.array(r) * h, n=6),
                     warna, "leher:1")


def rusa(w):
    s = dict(RUSA)
    f = _figur(s)
    dasar, perut = rgb(w["badan"]), rgb(w["perut"])

    def kulit(P, N):
        c = np.tile(dasar, (len(P), 1))
        c[(N[:, 1] < -.5) | ((N[:, 2] > .55) & (P[:, 2] > .3) & (P[:, 1] < 1.35)) |
          ((N[:, 2] < -.75) & (P[:, 2] < -.45))] = perut
        return c

    s["warna_bahu"] = rgb(w["sendi"])
    _badan(f, s, w, kulit, bagi=2)
    _kaki(f, s, w)
    y, z, h = s["kepala"]

    def wajah(P, N):
        c = np.tile(dasar, (len(P), 1))
        c[((P[:, 1] - y) < -.35 * h) & ((P[:, 2] - z) > 0)] = perut
        return c

    s["warna_moncong"] = wajah
    pusat, h, awal = _kepala(f, s, w, None, wajah=wajah, bagi=2, kilau=None, mulut=False)
    _tanduk_rusa(f, pusat, h, nada(dasar, 1.3))
    _telinga(f, pusat, h, [(.66, .38, -.3), (1.25, .65, -.45), (1.72, .84, -.52), (2.02, .98, -.55)],
             [.18, .4, .3, .03], .09, dasar, perut, hadap=(0, .1, 1))
    ekor = campur(dasar, perut, lambda P, N: N[:, 2] > -.1)
    _ekor(f, [(1.05, -.58), (1.12, -.68), (1.25, -.74)], [.075, .065, .012], ekor)
    return f, "kaki4", GERAK


# ---------------------------------------------------------------- kelinci dan tikus
KELINCI = dict(
    badan=[(-.57, .5, .13, .13, .13), (-.44, .5, .34, .33, .31), (-.16, .53, .34, .31, .31), (.08, .58, .28, .26, .32),
           (.27, .63, .22, .22, .27), (.4, .67, .12, .13, .15)],
    leher=[(.22, .68, .16, .15, .19), (.33, .82, .13, .13, .14), (.43, .94, .12, .12, .13)],
    kepala=(1.06, .5, .28), tipe="kelinci",
    depan=dict(x=.19, titik=[(.6, .28), (.37, .27), (.12, .34), (0, .39)], r=(.095, .072, .06), bahu=.13,
               tapak=(.075, .19, .08), masuk=.85),
    blk=dict(x=.25, titik=[(.47, -.32), (.34, -.03), (.11, -.36), (0, -.2)], r=(.125, .092, .078), paha=(.29, .17),
             tapak=(.095, .38, .09), masuk=.8),
)


def _dasar_kelinci(f, s, w, kulit, kaki_warna=None, mata=None, kilau="#f2eee6", potong=False):
    dasar, perut = rgb(w["badan"]), rgb(w["perut"])
    s["warna_bahu"] = rgb(w["sendi"])
    _badan(f, s, w, kulit, bagi=2)
    _kaki(f, s, w)
    y, z, h = s["kepala"]

    def wajah(P, N):
        c = np.tile(dasar, (len(P), 1))
        c[((P[:, 1] - y) < -.3 * h) & ((P[:, 2] - z) > .2 * h)] = perut
        return c

    s["warna_moncong"] = perut
    pusat, h, awal = _kepala(f, s, w, None, wajah=wajah, bagi=2, mata=mata, kilau=kilau)
    _telinga(f, pusat, h, [(.32, .62, -.2), (.5, 1.4, -.34), (.66, 2.2, -.42), (.76, 2.85, -.46), (.8, 3.15, -.48)],
             [.2, .38, .38, .24, .03], .11, rgb(w["telinga"]), rgb(w["telinga_dalam"]), masuk=.68)
    return pusat, h


def kelinci(w):
    s = dict(KELINCI)
    f = _figur(s)
    dasar, perut = rgb(w["badan"]), rgb(w["perut"])

    def kulit(P, N):
        c = np.tile(dasar, (len(P), 1))
        c[(N[:, 1] < -.5) | ((N[:, 2] > .4) & (P[:, 2] > .14) & (np.abs(P[:, 0]) < .15))] = perut
        return c

    _dasar_kelinci(f, s, w, kulit)
    f.tulang("ekor", "ekor", [(0, .6, -.52), (0, .63, -.64)])
    f.tambah(bola((0, .62, -.6), .14, .145, .12, n=8, lapis=5), rgb(w["ekor"]), "ekor:0")
    return f, "kaki4", GERAK


def _iga(f, z0, z1, n, y, rx, ry, warna, sendi, tebal=.022):
    """Tulang iga melengkung di kedua sisi badan."""
    for z in np.linspace(z0, z1, n):
        for t in (-1, 1):
            titik = [(t * rx * np.cos(a), y + ry * np.sin(a), z - .05 * np.cos(a))
                     for a in np.radians([72, 40, 8, -24, -52])]
            f.tambah(batang(titik, [tebal * .8, tebal, tebal, tebal * .9, tebal * .5], n=5), warna, sendi)


def zombie_kelinci(w):
    s = dict(KELINCI)
    f = _figur(s)
    dasar, perut, tulang = rgb(w["badan"]), rgb(w["perut"]), rgb("#d5cbb1")
    rongga = nada(dasar, .5)

    def kulit(P, N):
        c = np.tile(dasar, (len(P), 1))
        c[(N[:, 1] < -.5) | ((N[:, 2] > .4) & (P[:, 2] > .14) & (np.abs(P[:, 0]) < .15))] = perut
        c[(np.abs(N[:, 0]) > .6) & (P[:, 2] > -.22) & (P[:, 2] < .12) & (np.abs(P[:, 1] - .54) < .19)] = rongga
        return c

    _dasar_kelinci(f, s, w, kulit, mata=w["mata"], kilau=None)
    _iga(f, -.19, .08, 5, .545, .345, .28, tulang, ("z", [(-.3, "akar"), (.1, "punggung:0")]))
    for t in (-1, 1):                                                          # tulang paha yang tersingkap
        f.tambah(batang([(t * .425, .55, -.34), (t * .44, .44, -.2), (t * .42, .37, -.08)], [.045, .028, .04], n=6),
                 tulang, f"kaki_blk{'A' if t > 0 else 'B'}:0")
    f.tulang("ekor", "ekor", [(0, .6, -.52), (0, .63, -.66)])
    for d in ((0, .02, -.14), (.09, .08, -.08), (-.09, .08, -.08), (0, .12, -.06), (.07, -.06, -.1)):
        f.tambah(kerucut((0, .61, -.54), np.array([0, .61, -.54]) + d, .07, 5), rgb(w["ekor"]), "ekor:0")
    return f, "kaki4", GERAK


TIKUS = dict(
    badan=[(-.56, .42, .1, .11, .1), (-.43, .45, .245, .28, .25), (-.12, .46, .255, .29, .27), (.18, .45, .205, .23, .23),
           (.36, .46, .13, .14, .14)],
    leher=[(.24, .47, .19, .18, .19), (.36, .53, .16, .16, .16), (.47, .58, .14, .14, .14)],
    kepala=(.66, .57, .255), tipe="tikus", telapak="jari",
    depan=dict(x=.21, titik=[(.4, .26), (.22, .22), (.08, .33), (0, .38)], r=(.07, .055, .046), bahu=.1,
               tapak=(.05, .17, .05), masuk=.85),
    blk=dict(x=.23, titik=[(.43, -.32), (.3, -.1), (.09, -.34), (0, -.24)], r=(.085, .062, .05), paha=(.2, .12),
             tapak=(.055, .2, .05), masuk=.8),
)
EKOR_TIKUS = [(0, .38, -.52), (0, .16, -.74), (0, .05, -1.0), (-.07, .04, -1.26), (-.2, .045, -1.42),
              (-.36, .06, -1.47)]


def _dasar_tikus(f, s, w, kulit, kilau="#f6dcde"):
    dasar = rgb(w["badan"])
    s["warna_bahu"] = rgb(w["sendi"])
    _badan(f, s, w, kulit, bagi=3)
    _kaki(f, s, w)
    s["warna_moncong"] = dasar
    pusat, h, awal = _kepala(f, s, w, None, wajah=lambda P, N: np.tile(dasar, (len(P), 1)), mata=w["mata"],
                             kilau=kilau)
    _telinga(f, pusat, h, [(.55, .5, -.2), (.88, .98, -.28), (1.06, 1.42, -.3), (1.14, 1.68, -.3)],
             [.3, .64, .55, .16], .1, rgb(w["telinga"]), rgb(w["telinga_dalam"]), hadap=(.3, 0, 1), masuk=.72)
    _ekor(f, EKOR_TIKUS, [.062, .048, .038, .03, .022, .006], rgb(w["ekor"]), n=7, k=2)
    return pusat, h


def tikus(w):
    s = dict(TIKUS)
    f = _figur(s)
    _dasar_tikus(f, s, w, rgb(w["badan"]))
    return f, "kaki4", GERAK


def zombie_tikus(w):
    s = dict(TIKUS)
    f = _figur(s)
    dasar = rgb(w["badan"])
    pusat, jari = _titik_bintik(-.45, .28, .3, .72, .27, 14, .085, 9)
    kulit = campur(dasar, rgb("#8d8882"), lambda P, N: np.any(
        [(np.abs(P - q) @ [.7, 1.0, 1.0] < r) for q, r in zip(pusat, jari)], axis=0))
    _dasar_tikus(f, s, w, kulit, kilau=None)
    return f, "kaki4", GERAK


# ---------------------------------------------------------------- trenggiling
TRENGGILING = dict(
    badan=[(-.62, .5, .13, .13, .13), (-.46, .54, .28, .27, .2), (-.12, .6, .33, .3, .23), (.22, .56, .28, .26, .21),
           (.44, .5, .15, .15, .14)],
    leher=[(.34, .49, .16, .15, .15), (.5, .47, .12, .12, .12), (.64, .46, .11, .11, .11)],
    kepala=(.47, .68, .155), tipe="trenggiling",
    depan=dict(x=.25, titik=[(.42, .3), (.23, .29), (.09, .36), (0, .41)], r=(.098, .085, .072), bahu=.12,
               tapak=(.085, .17, .08)),
    blk=dict(x=.25, titik=[(.46, -.34), (.27, -.24), (.1, -.42), (0, -.36)], r=(.1, .085, .072), paha=(.2, .12),
             tapak=(.09, .18, .08)),
    kuku=rgb("#d9c9b4"),
)


def _sisik(f, baris, sudut0, sudut1, langkah, panjang, warna, sendi, biji=5, lebar=.86):
    """Sisik bertumpuk: keping runcing menghadap ke belakang pada permukaan badan/ekor."""
    a = np.asarray(baris, float)
    z0, z1 = a[0, 0], a[-1, 0]
    ac = acak(4000, biji)
    n, i = 0, 0
    z = z1
    while z > z0 - 1e-6:
        y, rx, atas = (np.interp(z, a[:, 0], a[:, j]) for j in (1, 2, 3))
        keliling = np.radians(sudut1 - sudut0) * (rx + atas) / 2
        m = max(3, int(round(keliling / (panjang * lebar))))
        for k in range(m + (i % 2)):
            t = np.radians(sudut0 + (sudut1 - sudut0) * (k + .5 - .5 * (i % 2)) / m)
            d = np.array([np.cos(t), np.sin(t), 0])
            p = np.array([rx * d[0] * .98, y + atas * d[1] * .98, z])
            nr = satuan((d[0] / max(rx, .03), d[1] / max(atas, .03), 0))
            ujung = p + np.array([0, 0, -panjang]) + nr * panjang * .17
            w_ = panjang * lebar * .62
            c = nada(warna, .88 + .2 * ac[n % 4000])
            f.tambah(pipih([p + [0, 0, panjang * .2], p + nr * panjang * .13 - [0, 0, panjang * .36], ujung],
                           [w_ * .62, w_, .006], [panjang * .08, panjang * .1, .004], nr, n=6), c, sendi)
            n += 1
        z -= panjang * langkah
        i += 1


def trenggiling(w):
    s = dict(TRENGGILING)
    f = _figur(s)
    dasar, perut, sisik = rgb(w["badan"]), rgb(w["perut"]), rgb(w["tempurung"])
    s["warna_bahu"] = rgb(w["sendi"])
    s["warna_paha"] = dasar
    _badan(f, s, w, perut_terang(dasar, perut, -.4), leher=rgb(w["kepala"]))
    _kaki(f, s, w)
    bobot = ("z", [(-.34, "akar"), (-.02, "punggung:0"), (.3, "punggung:1")])
    _sisik(f, s["badan"], -4, 184, .64, .2, sisik, bobot)
    _sisik(f, [(.36, .5, .16, .16, .15), (.62, .48, .12, .12, .12)], 20, 160, .64, .12, sisik, "leher:0", biji=8)
    s["warna_moncong"] = rgb(w["kepala"])
    pusat, h, awal = _kepala(f, s, w, None, wajah=lambda P, N: np.tile(rgb(w["kepala"]), (len(P), 1)), mulut=False)
    _telinga(f, pusat, h, [(.7, .35, -.35), (.95, .62, -.45), (1.05, .8, -.5)], [.22, .24, .06], .1,
             rgb(w["kepala"]), dasar, hadap=(.6, 0, 1))
    ekor = [(.5, -.55), (.36, -.84), (.22, -1.13), (.14, -1.42), (.17, -1.66), (.22, -1.76)]
    jari = [.21, .165, .12, .08, .04, .012]
    _ekor(f, ekor, jari, dasar, n=10)
    baris = [(z, y, r, r, r) for (y, z), r in zip(ekor, jari)][::-1]
    for i in range(3):                                                    # sisik ekor, tiga bagian sendi
        z0, z1 = -.55 - 1.15 * (i + 1) / 3, -.55 - 1.15 * i / 3
        a = np.asarray(baris)
        potong = [[z] + [float(np.interp(z, a[:, 0], a[:, j])) for j in range(1, 5)] for z in (z0, (z0 + z1) / 2, z1)]
        _sisik(f, potong, -20, 200, .64, .17 - .038 * i, sisik, f"ekor:{i}", biji=13 + i)
    return f, "kaki4", GERAK


# ---------------------------------------------------------------- zombie rusa
def zombie_rusa(w):
    s = dict(RUSA)
    f = _figur(s)
    dasar, tulang = rgb(w["badan"]), rgb("#d6cdb6")
    s["warna_bahu"] = rgb(w["sendi"])
    badan_penuh = np.asarray(s["badan"], float)
    bobot = _rangka_badan(f, s)
    # pinggul dan dada utuh, bagian tengah terbuka memperlihatkan rangka
    f.tambah(badan(badan_penuh[:2].tolist() + [(-.34, .97, .14, .15, .17)], n=12), dasar, bobot)
    f.tambah(badan([(.22, .97, .17, .17, .23)] + badan_penuh[4:].tolist(), n=12), dasar, bobot)
    f.tambah(badan([(-.36, .95, .1, .09, .13), (-.05, .93, .09, .07, .12), (.26, .95, .11, .1, .16)], n=8),
             rgb("#6d4b48"), bobot)
    f.tambah(badan(s["leher"], n=12), dasar, ("halus", "leher"))
    for z in np.linspace(-.4, .28, 14):
        f.tambah(bola((0, 1.145, z), .032, .036, .022, n=6, lapis=4), tulang, bobot)
    f.tambah(batang([(0, 1.13, -.42), (0, 1.13, .3)], .022, n=6), tulang, bobot)
    _iga(f, -.3, .2, 7, .945, .2, .19, tulang, bobot, .019)
    for t in (-1, 1):                                                         # tulang belikat dan pinggul
        f.tambah(pipih([(t * .15, 1.17, .3), (t * .235, 1.02, .34), (t * .21, .9, .38)], [.085, .06, .035], .02,
                       (t, 0, 0), n=6), tulang, "punggung:1")
        f.tambah(pipih([(t * .08, 1.16, -.5), (t * .2, 1.07, -.42), (t * .19, .93, -.36)], [.05, .09, .04], .022,
                       (t, .4, 0), n=6), tulang, "akar")
    _kaki(f, s, w)
    y, z, h = s["kepala"]
    s["warna_moncong"] = dasar
    pusat, h, awal = _kepala(f, s, w, None, wajah=lambda P, N: np.tile(dasar, (len(P), 1)), mata=w["mata"],
                             kilau=None, mulut=False)
    _tanduk_rusa(f, pusat, h, rgb("#ab9a86"))
    _telinga(f, pusat, h, [(.66, .38, -.3), (1.25, .65, -.45), (1.72, .84, -.52), (2.02, .98, -.55)],
             [.18, .4, .3, .03], .09, dasar, rgb(w["perut"]), hadap=(0, .1, 1))
    _ekor(f, [(1.05, -.58), (1.1, -.68), (1.2, -.74)], [.07, .055, .012], rgb(w["ekor"]))
    return f, "kaki4", GERAK


BENTUK = {"SA-005": kelinci, "SA-007": tikus, "SA-011": trenggiling, "SA-012": sapi, "SA-013": rusa,
          "SA-016": hyena, "SA-019": serigala, "SA-020": harimau, "SA-021": singa, "SA-022": beruang,
          "SA-024": zombie_kelinci, "SA-025": zombie_tikus, "SA-030": zombie_rusa}
