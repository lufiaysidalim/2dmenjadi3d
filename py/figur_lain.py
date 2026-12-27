"""Bentuk karakter burung, reptil, katak, ular, ikan, bekicot, orang utan, dan kelelawar."""
import numpy as np

from figur import (Figur, acak, badan, batang, bola, campur, corak, jalur_loreng, kerucut, lembar, loft, nada,
                   pipih, rgb, satuan, sepanjang)

X, Y, Z = np.eye(3)
SISI = (("A", 1), ("B", -1))


def _mata_bulat(f, pusat, arah, r, sendi, warna, mulai, kilau="#f2eee6"):
    f.mata(pusat, arah, r, sendi, warna, kilau, mulai=mulai)


# ---------------------------------------------------------------- burung
def _jari_burung(f, x, z, pj, r, warna, sendi, selaput=False, cakar=None):
    """Tiga jari ke depan dan satu ke belakang."""
    ujung = []
    for a in (-34, 0, 34):
        t = np.radians(a)
        u = np.array([x + pj * np.sin(t), r * .6, z + pj * np.cos(t)])
        f.tambah(batang([(x, r * 1.3, z), (np.array([x, r, z]) + u) / 2 + [0, r * .5, 0], u],
                        [r * 1.05, r * .85, r * .45], n=6), warna, sendi)
        ujung.append(u)
        if cakar is not None:
            f.tambah(kerucut(u, u + [pj * .2 * np.sin(t), -r * .55, pj * .2 * np.cos(t)], r * .5, 4), cakar, sendi)
    f.tambah(batang([(x, r * 1.3, z), (x, r * .6, z - pj * .5)], [r, r * .45], n=6), warna, sendi)
    if selaput:
        a = [(x, r * .9, z)] + [u + [0, -r * .1, -pj * .04] for u in ujung]
        for p, q in zip(a[1:-1], a[2:]):
            f.tambah(lembar([(x, r * .9, z), p], [(x, r * .9, z) + np.array([0, 0, .001]), q], r * .5, Y), warna, sendi)


def _bulu(f, titik, lebar, tebal, warna, sendi, hadap):
    f.tambah(pipih(titik, lebar, tebal, hadap, n=6), warna, sendi)


def _burung(f, w, s):
    dasar = rgb(w["badan"])
    sendi = rgb(w["sendi"])
    kaki = rgb(w["kaki"])
    yb = s["badan"][2][1]
    f.tulang("punggung", "tulang", [(0, yb, -.1), (0, yb, .2)])
    f.tulang("leher", "leher", [s["leher"][0][:3], s["leher"][1][:3], s["kepala"][0]], induk="punggung:0")
    f.tambah(badan(s["badan"], n=12), s.get("kulit", dasar), ("z", [(-.35, "akar"), (.15, "punggung:0")]),
             s.get("bagi", 1), s.get("garis"))
    f.tambah(loft([(0, y, z, r, r, r) for _, y, z, r in s["leher"]], n=10), rgb(w.get("leher", w["badan"])),
             ("halus", "leher"))
    pusat, h = np.array(s["kepala"][0], float), s["kepala"][1]
    awal = len(f.v)
    kepala = rgb(w.get("kepala", w["badan"]))
    f.tambah(badan([(pusat[2] + a * h, pusat[1] + b * h, rx * h, at * h, bw * h) for a, b, rx, at, bw in
                    ((-1.0, -.02, .5, .52, .5), (-.55, .02, .9, .9, .82), (.1, .02, .96, .92, .84),
                     (.65, -.04, .72, .66, .66), (.98, -.1, .4, .34, .42))], n=12, kotak=.92), kepala, "leher:1")
    _mata_bulat(f, pusat, (.82, .16, .5), s["mata"] * h, "leher:1", w.get("mata", "#141110"), awal)
    s["paruh"](f, pusat, h, rgb(w["paruh"]))

    # sayap terlipat di sisi badan
    sayap = rgb(w["sayap"]) * s.get("terang_sayap", 1.0)
    bx, by, bz = s["bahu"]
    for huruf, t in SISI:
        f.tulang(f"sayap{huruf}", "sayap", [(t * bx, by, bz), (t * (bx + .03), by - .09, bz - .22),
                                           (t * bx * .86, by - .13, bz - .46)], induk="punggung:0", sisi=t)
        f.tambah(bola((t * (bx + .012), by + .012, bz), .078, .085, .085, n=12, lapis=7), sendi, f"sayap{huruf}:0")
        hadap = (t, .12, 0)
        L = s["bulu"]
        dasar_sayap = [(t * (bx - .005), by + .05, bz + .07), (t * (bx + .05), by - .035, bz - .03),
                       (t * (bx + .055), by - .11, bz - .18 * L), (t * (bx + .01), by - .17, bz - .3 * L)]
        _bulu(f, dasar_sayap, [.08, .17, .14, .05], [.035, .055, .04, .015], sayap, f"sayap{huruf}:0", hadap)
        for i, (dy, ujung_y, ujung_z, lb) in enumerate(((.0, -.13, -.56, .052), (-.055, -.2, -.53, .05),
                                                        (-.11, -.25, -.46, .047), (-.16, -.29, -.36, .042))):
            a = np.array([t * (bx + .05), by + dy - .01, bz - .08 * L])
            b = np.array([t * (bx + .065 - .01 * i), by + (dy + ujung_y) / 2 - .02, bz + (ujung_z - .08) / 2 * L])
            c = np.array([t * (bx - .025 - .008 * i), by + ujung_y, bz + ujung_z * L])
            _bulu(f, [a, b, c], [lb * .9, lb * 1.15, .008], [.024, .022, .006], nada(sayap, .97 - .05 * i),
                  f"sayap{huruf}:1", hadap)
        if "palang" in s:                                                     # dua garis gelap (dara)
            for dz in (-.1, -.2):
                _bulu(f, [(t * (bx + .098), by - .0, bz + dz * L + .05), (t * (bx + .112), by - .09, bz + dz * L - .01),
                          (t * (bx + .085), by - .17, bz + dz * L - .08)], [.02, .024, .012], .012, s["palang"],
                      f"sayap{huruf}:0", hadap)

    # ekor berbentuk kipas
    e0, e1 = np.array(s["ekor"], float)
    f.tulang("ekor", "ekor", [e0, (e0 + e1) / 2, e1])
    for dx, lb, gelap in ((0, .065, 1.0), (.055, .05, .93), (-.055, .05, .93), (.1, .038, .87), (-.1, .038, .87)):
        _bulu(f, [e0 + [dx * .4, .02, .06], (e0 + e1) / 2 + [dx * .8, .012, 0], e1 + [dx * 1.35, 0, abs(dx) * .5]],
              [lb * .8, lb, lb * .42], [.026, .02, .007], nada(w.get("ekor", w["sayap"]), gelap), ("halus", "ekor"),
              (0, 1, -.3))

    # dua kaki
    px, py, pz = s["paha"]
    for huruf, t in SISI:
        lutut = np.array([t * px * 1.04, py * .66, pz - .035])
        mata_kaki = np.array([t * px * 1.08, .035, pz + .01])
        f.tulang(f"kaki{huruf}", "kaki", [(t * px, py, pz), lutut, mata_kaki], sisi=t, lutut=-1)
        rk = s["r_kaki"]
        f.tambah(bola((t * px, py, pz), s["r_paha"], s["r_paha"], s["r_paha"], n=12, lapis=7),
                 s.get("warna_paha", sendi), f"kaki{huruf}:0")
        f.tambah(batang([(t * px, py - s["r_paha"] * .6, pz), lutut + [0, .02, 0]], [rk * 1.7, rk * 1.1], n=8),
                 s.get("warna_betis", kaki), f"kaki{huruf}:0")
        f.tambah(bola(lutut, rk * 1.5, n=10, lapis=6), s.get("warna_lutut", kaki), f"kaki{huruf}:1")
        f.tambah(batang([lutut - [0, .02, 0], mata_kaki], [rk, rk * .9], n=8), kaki, f"kaki{huruf}:1")
        _jari_burung(f, mata_kaki[0], mata_kaki[2], s["jari"], rk * .95, rgb(w["telapak"]), f"kaki{huruf}:1",
                     s.get("selaput", False), s.get("cakar"))
    return f, "burung_darat", ["Walk", "Run", "Peck", "Flap"]


def _paruh_bebek(f, p, h, c):
    f.tambah(loft([(0, p[1] - .2 * h, p[2] + .66 * h, .5 * h, .24 * h, .22 * h),
                   (0, p[1] - .34 * h, p[2] + 1.15 * h, .42 * h, .14 * h, .14 * h),
                   (0, p[1] - .4 * h, p[2] + 1.62 * h, .38 * h, .1 * h, .08 * h),
                   (0, p[1] - .42 * h, p[2] + 1.76 * h, .24 * h, .07 * h, .05 * h)], n=10), c, "leher:1")
    f.tambah(loft([(0, p[1] - .46 * h, p[2] + .62 * h, .4 * h, .1 * h, .2 * h),
                   (0, p[1] - .52 * h, p[2] + 1.5 * h, .3 * h, .05 * h, .09 * h)], n=10), nada(c, .86), "leher:1")
    for t in (-1, 1):
        f.tambah(bola((t * .17 * h, p[1] - .19 * h, p[2] + 1.1 * h), .05 * h, .03 * h, .1 * h, n=6, lapis=4),
                 nada(c, .6), "leher:1")


def _paruh_dara(f, p, h, c):
    f.tambah(loft([(0, p[1] - .14 * h, p[2] + .85 * h, .3 * h, .24 * h, .22 * h),
                   (0, p[1] - .24 * h, p[2] + 1.3 * h, .17 * h, .14 * h, .12 * h),
                   (0, p[1] - .4 * h, p[2] + 1.72 * h, .04 * h, .03 * h, .03 * h)], n=8), nada(c, .72), "leher:1")
    f.tambah(bola((0, p[1] + .02 * h, p[2] + 1.02 * h), .24 * h, .16 * h, .22 * h, n=8, lapis=5), c, "leher:1")


def _paruh_gagak(f, p, h, c):
    f.tambah(loft([(0, p[1] - .02 * h, p[2] + .72 * h, .42 * h, .42 * h, .3 * h),
                   (0, p[1] - .04 * h, p[2] + 1.35 * h, .28 * h, .34 * h, .18 * h),
                   (0, p[1] - .18 * h, p[2] + 1.95 * h, .14 * h, .2 * h, .09 * h),
                   (0, p[1] - .44 * h, p[2] + 2.3 * h, .03 * h, .05 * h, .02 * h)], n=8), c, "leher:1")
    f.tambah(loft([(0, p[1] - .36 * h, p[2] + .68 * h, .32 * h, .08 * h, .2 * h),
                   (0, p[1] - .4 * h, p[2] + 1.85 * h, .08 * h, .03 * h, .05 * h)], n=8), nada(c, .75), "leher:1")


def bebek(w):
    f = Figur((0, .45, 0))
    s = dict(badan=[(-.4, .46, .07, .07, .06), (-.3, .44, .21, .17, .15), (-.09, .45, .3, .25, .22),
                    (.13, .46, .3, .27, .23), (.29, .5, .23, .23, .21), (.39, .55, .1, .11, .11)],
             leher=[(0, .6, .17, .15), (0, .76, .21, .105), (0, .89, .22, .1)], kepala=((0, 1.01, .25), .17),
             mata=.13, paruh=_paruh_bebek, bahu=(.29, .57, .09), bulu=1.0, ekor=[(0, .5, -.36), (0, .62, -.55)],
             paha=(.14, .26, .0), r_paha=.082, r_kaki=.028, jari=.17, selaput=True, warna_betis=rgb(w["kaki"]))
    return _burung(f, w, s)


def dara(w):
    f = Figur((0, .5, 0))
    s = dict(badan=[(-.4, .4, .07, .06, .05), (-.27, .43, .17, .14, .13), (-.07, .49, .24, .22, .2),
                    (.12, .57, .26, .24, .23), (.26, .62, .2, .18, .2), (.34, .66, .09, .09, .1)],
             leher=[(0, .68, .16, .15), (0, .82, .22, .105), (0, .92, .25, .09)], kepala=((0, 1.0, .28), .128),
             mata=.17, paruh=_paruh_dara, bahu=(.25, .66, .12), bulu=1.12, ekor=[(0, .42, -.38), (0, .34, -.68)],
             paha=(.11, .28, .02), r_paha=.062, r_kaki=.022, jari=.14, palang=nada(w["ekor"], .9),
             cakar=rgb("#6c6a70"))
    ungu, abu = rgb(w["leher"]), rgb(w["badan"])
    s["kulit"] = campur(abu, ungu * .5 + abu * .5, lambda P, N: (P[:, 2] > .15) & (P[:, 1] > .56))
    return _burung(f, w, s)


def gagak(w):
    f = Figur((0, .55, 0))
    s = dict(badan=[(-.38, .43, .07, .06, .05), (-.27, .46, .16, .13, .12), (-.07, .53, .23, .21, .2),
                    (.12, .62, .25, .23, .22), (.25, .68, .19, .17, .18), (.32, .72, .09, .08, .09)],
             leher=[(0, .74, .15, .12), (0, .87, .2, .085), (0, .96, .22, .08)], kepala=((0, 1.07, .26), .172),
             mata=.11, paruh=_paruh_gagak, bahu=(.245, .72, .11), bulu=1.18, ekor=[(0, .45, -.37), (0, .23, -.72)],
             terang_sayap=1.3, paha=(.12, .35, .0), r_paha=.068, r_kaki=.021, jari=.16, cakar=rgb("#171717"),
             warna_paha=rgb(w["sendi"]), warna_lutut=rgb(w["sendi"]))
    return _burung(f, w, s)


# ---------------------------------------------------------------- kadal dan buaya
def _jari_reptil(f, x, z, sisi, depan_, pj, r, warna, sendi, kuku=None):
    f.tambah(bola((x, r * 1.0, z), r * 1.15, r * .8, r * 1.15, n=8, lapis=5), warna, sendi)
    dasar_arah = 38 if depan_ else 62
    for a in (-58, -26, 6, 38, 70):
        t = np.radians(dasar_arah * 1.0 + a * 1.0 - 6)
        d = np.array([sisi * np.sin(t), 0, np.cos(t)])
        u = np.array([x, r * .3, z]) + d * pj
        f.tambah(batang([(x, r * .95, z), np.array([x, r * .8, z]) + d * pj * .55, u], [r * .5, r * .36, r * .1], n=5),
                 warna, sendi)
        if kuku is not None:
            f.tambah(kerucut(u, u + d * pj * .26 + [0, -r * .3, 0], r * .2, 4), kuku, sendi)


def _kaki_melata(f, w, s, warna, kuku=None):
    sendi = rgb(w["sendi"])
    for nama, depan_ in (("depan", True), ("blk", False)):
        k = s["depan" if depan_ else "blk"]
        for huruf, t in SISI:
            P = [np.array([t * x, y, z]) for x, y, z in k["titik"]]
            rantai = f"kaki_{nama}{huruf}"
            f.tulang(rantai, "kaki", [P[0], P[1], P[2]], induk="punggung:0" if depan_ else "akar", sisi=t,
                     urut=0 if depan_ else 1)
            ra, rb = k["r"]
            f.tambah(bola(P[0], ra * 1.15, n=12, lapis=7), sendi, f"{rantai}:0")
            f.tambah(batang([P[0] + (P[1] - P[0]) * a for a in (.08, .28, .75, .93)],
                            [ra * .85, ra, rb * 1.05, rb * .85], n=8), warna, f"{rantai}:0")
            f.tambah(bola(P[1], rb * 1.05, n=10, lapis=6), sendi, f"{rantai}:1")
            f.tambah(batang([P[1] + (P[2] - P[1]) * a for a in (.08, .28, .75, .93)],
                            [rb * .85, rb, rb * .8, rb * .65], n=8), warna, f"{rantai}:1")
            f.tambah(bola(P[2], rb * .75, n=8, lapis=5), sendi, f"{rantai}:1")
            _jari_reptil(f, P[3][0], P[3][2], t, depan_, k["jari"], rb * .72, rgb(w["telapak"]), f"{rantai}:1", kuku)
            f.tambah(batang([P[2], (P[3][0], rb * .8, P[3][2])], [rb * .66, rb * .62], n=6), warna, f"{rantai}:1")


def _rangka_melata(f, s, ekor):
    y = s["badan"][2][1]
    f.tulang("punggung", "tulang", [(0, y, 0), (0, y, s["depan"]["titik"][0][2])])
    f.tulang("leher", "leher", s["leher"], induk="punggung:0")
    t = np.array(ekor, float)
    awal = np.r_[0, np.cumsum(np.linalg.norm(np.diff(t, axis=0), axis=1))]
    u = np.linspace(0, awal[-1], 4)
    f.tulang("ekor", "ekor", np.stack([np.interp(u, awal, t[:, i]) for i in range(3)], 1))
    return ("z", [(s["blk"]["titik"][0][2], "akar"), (0, "punggung:0")])


KADAL_EKOR = [(0, .3, -.48), (0, .24, -.82), (.05, .15, -1.13), (.16, .09, -1.4), (.33, .08, -1.6), (.5, .1, -1.72)]


def kadal(w):
    f = Figur((0, .32, -.3))
    dasar, perut = rgb(w["badan"]), rgb(w["perut"])
    s = dict(badan=[(-.52, .3, .11, .09, .08), (-.36, .32, .21, .15, .12), (-.02, .34, .25, .18, .14),
                    (.3, .34, .2, .135, .12), (.48, .37, .12, .09, .09)],
             leher=[(0, .39, .44), (0, .48, .58), (0, .54, .84)],
             depan=dict(titik=[(.19, .3, .3), (.45, .31, .25), (.52, .09, .39), (.55, 0, .45)], r=(.075, .058), jari=.17),
             blk=dict(titik=[(.19, .3, -.32), (.48, .34, -.24), (.55, .09, -.4), (.6, 0, -.36)], r=(.085, .062), jari=.19))
    bobot = _rangka_melata(f, s, KADAL_EKOR)

    def kulit(P, N):
        c = np.tile(dasar, (len(P), 1))
        c[(np.abs(P[:, 0]) < .07) & (N[:, 1] > .6)] = nada(dasar, 1.14)
        c[(N[:, 1] < -.35) | ((P[:, 2] > .46) & (P[:, 1] < .49))] = perut
        return c

    f.tambah(badan(s["badan"], n=12), kulit, bobot, 2)
    f.tambah(badan([(.42, .37, .135, .1, .1), (.55, .46, .11, .095, .095), (.7, .515, .105, .09, .09)], n=10), kulit,
             ("halus", "leher"), 2)
    awal = len(f.v)
    kepala = [(.64, .54, .1, .08, .085), (.75, .55, .165, .105, .095), (.91, .54, .145, .09, .085),
              (1.07, .515, .08, .055, .055), (1.14, .505, .03, .022, .028)]
    f.tambah(badan(kepala, n=12), kulit, "leher:1")
    f.mata((0, .535, .82), (.85, .3, .3), .034, "leher:1", w.get("mata", "#141110"), mulai=awal)
    for t in (-1, 1):
        f.tambah(batang([(t * .022, .502, 1.135), (t * .085, .498, 1.05), (t * .147, .505, .9), (t * .155, .515, .76)],
                        .007, n=4), nada(dasar, .5), "leher:1")
    _kaki_melata(f, w, s, rgb(w["kaki"]))
    f.tambah(batang(KADAL_EKOR, [.125, .09, .065, .044, .025, .004], n=10, k=2), kulit, ("halus", "ekor"), 2)
    return f, "kadal", ["Walk", "Run", "Climb"]


BUAYA_EKOR = [(0, .28, -.52), (0, .24, -.9), (0, .17, -1.3), (0, .12, -1.66), (.03, .1, -1.98)]


def buaya(w):
    f = Figur((0, .3, -.35))
    dasar, perut = rgb(w["badan"]), rgb(w["perut"])
    s = dict(badan=[(-.58, .28, .17, .12, .11), (-.4, .29, .28, .19, .15), (0, .31, .33, .23, .17),
                    (.34, .31, .27, .16, .15), (.52, .31, .2, .12, .12)],
             leher=[(0, .31, .46), (0, .32, .62), (0, .32, .9)],
             depan=dict(titik=[(.25, .28, .3), (.5, .28, .22), (.55, .09, .36), (.58, 0, .43)], r=(.09, .066), jari=.16),
             blk=dict(titik=[(.26, .29, -.36), (.54, .33, -.27), (.58, .09, -.44), (.63, 0, -.4)], r=(.105, .074), jari=.18))
    bobot = _rangka_melata(f, s, BUAYA_EKOR)

    def kulit(P, N):
        c = np.tile(dasar, (len(P), 1))
        c[(N[:, 1] < -.3) | ((P[:, 2] > .45) & (P[:, 1] < .29) & (np.abs(N[:, 1]) < .7))] = perut
        return c

    f.tambah(badan(s["badan"], n=14), kulit, bobot, 2)
    f.tambah(badan([(.46, .31, .21, .125, .125), (.64, .32, .185, .11, .11)], n=12), kulit, ("halus", "leher"), 2)
    awal = len(f.v)
    kepala = [(.58, .32, .17, .11, .11), (.74, .33, .21, .13, .11), (.92, .29, .16, .09, .09),
              (1.2, .27, .115, .065, .065), (1.4, .275, .125, .07, .06), (1.5, .265, .065, .035, .035)]
    f.tambah(badan(kepala, n=12), kulit, "leher:1", 2)
    for t in (-1, 1):
        f.tambah(bola((t * .115, .445, .78), .062, .055, .075, n=10, lapis=6), dasar, "leher:1")
        f.tambah(bola((t * .155, .462, .805), .028, n=8, lapis=6), w.get("mata", "#141110"), "leher:1")
        f.tambah(bola((t * .05, .338, 1.42), .025, .018, .03, n=6, lapis=4), nada(dasar, .7), "leher:1")
        for z_, x_, y_ in ((.86, .185, .245), (.98, .148, .225), (1.1, .128, .218), (1.22, .116, .218),
                           (1.34, .124, .225), (1.44, .11, .228)):
            f.tambah(kerucut((t * x_, y_, z_), (t * x_ * 1.02, y_ - .03, z_ + .006), .013, 4), "#e6e0c8", "leher:1")
        f.tambah(batang([(t * .06, .255, 1.49), (t * .125, .25, 1.38), (t * .112, .235, 1.18), (t * .16, .245, .92),
                         (t * .2, .28, .7)], .008, n=4), nada(dasar, .5), "leher:1")
    _kaki_melata(f, w, s, rgb(w["kaki"]), rgb("#2f3328"))
    f.tambah(batang(BUAYA_EKOR, [.2, .14, .092, .052, .008], n=10, k=2), kulit, ("halus", "ekor"), 2)
    # deretan duri di punggung dan ekor
    duri = nada(dasar, .88)
    bd = np.asarray(s["badan"])
    for z in np.arange(.44, -.56, -.105):
        y, rx, atas = (np.interp(z, bd[:, 0], bd[:, j]) for j in (1, 2, 3))
        for x_, tinggi in ((0, .06), (.1, .06), (-.1, .06), (.19, .045), (-.19, .045)):
            p = np.array([x_, y + atas * max(0, 1 - (x_ / rx) ** 2) ** .5 - .012, z])
            f.tambah(pipih([p + [0, 0, .045], p + [0, tinggi * .75, -.01], p + [0, tinggi, -.05]], [.042, .026, .004],
                           .014, (1, 0, 0), n=4), duri, bobot)
    e = np.array(BUAYA_EKOR, float)
    r = [.2, .14, .092, .052, .008]
    for z in np.arange(-.56, -1.9, -.1):
        x, y = (np.interp(-z, -e[:, 2], e[:, j]) for j in (0, 1))
        rr = np.interp(-z, -e[:, 2], r)
        pisah = .075 * max(0, 1 - (-z - .5) / .75)
        for t in (-1, 1) if pisah > .012 else (0,):
            p = np.array([x + t * pisah, y + rr * .86 - .008, z])
            f.tambah(pipih([p + [0, 0, .045], p + [0, .052, -.01], p + [0, .075, -.055]], [.038, .022, .004], .012,
                           (1, 0, 0), n=4), duri, f"ekor:{int(min(2, (-z - .52) / .48))}")
    return f, "kadal", ["Walk", "Run", "Climb"]


# ---------------------------------------------------------------- kura-kura
def kura(w):
    f = Figur((0, .4, 0))
    kulit, perut = rgb(w["badan"]), rgb(w["perut"])
    hijau, coklat, garis_ = rgb("#8c8a58"), rgb(w["tempurung"]), rgb("#54512f")
    sendi = rgb(w["sendi"])
    f.tulang("leher", "leher", [(0, .4, .42), (0, .48, .62), (0, .52, .9)])
    f.tulang("ekor", "ekor", [(0, .36, -.52), (0, .26, -.72)])

    # keping tempurung: tiap muka kubah milik keping terdekat, batas antar keping jadi alur gelap
    pusat = []
    for z in (.36, .12, -.14, -.39):
        pusat.append((0, .88 - .5 * z * z, z))
    for z in (.27, -.01, -.29):
        pusat += [(.34, .74 - .35 * z * z, z), (-.34, .74 - .35 * z * z, z)]
    for z in (.42, .15, -.14, -.42):
        pusat += [(.49, .52, z), (-.49, .52, z)]
    pusat += [(0, .55, .58), (0, .55, -.6)]
    pusat = np.array(pusat)

    def jarak(P):
        return np.linalg.norm((P[:, None, :] - pusat[None]) * [1, 1, 1.12], axis=2)

    def alur(P):
        d = np.sort(jarak(P), axis=1)
        return d[:, 1] - d[:, 0] - .034

    def cangkang(P, N):
        d = jarak(P)
        k = np.argmin(d, axis=1)
        c = np.where((k % 3 == 0)[:, None], coklat, np.where((k % 3 == 1)[:, None], hijau, (hijau + coklat) / 2))
        r = d[np.arange(len(P)), k]
        c[r < .085] = c[r < .085] * 1.14
        c[alur(P) < 0] = garis_
        return c

    kubah = [(-.6, .45, .13, .09, .03), (-.5, .45, .37, .25, .05), (-.3, .45, .5, .39, .06), (0, .45, .55, .45, .06),
             (.27, .46, .49, .4, .06), (.45, .47, .36, .26, .05), (.55, .48, .13, .09, .03)]
    f.tambah(badan(kubah, n=16, kotak=.95), cangkang, "akar", 4, alur)
    tepi = [(z, y - .025, rx * 1.07, .035, .05) for z, y, rx, _, _ in kubah]
    f.tambah(badan(tepi, n=16, kotak=.95), corak(coklat, garis_, lambda P: np.mod(
        np.arctan2(P[:, 0], P[:, 2]) / (np.pi / 9), 1.0) - .1), "akar", 2)
    f.tambah(badan([(-.5, .36, .14, .06, .06), (-.3, .34, .36, .08, .1), (.1, .34, .4, .08, .11), (.42, .37, .28, .07, .08),
                    (.52, .4, .1, .05, .05)], n=12), perut, "akar")

    f.tambah(loft([(0, .39, .38, .14, .12, .12), (0, .46, .6, .105, .095, .095), (0, .52, .76, .095, .09, .09)], n=10),
             kulit, ("halus", "leher"))
    awal = len(f.v)
    f.tambah(badan([(.68, .52, .08, .08, .07), (.77, .545, .15, .125, .11), (.9, .54, .14, .11, .1),
                    (1.0, .525, .085, .07, .07), (1.035, .515, .035, .03, .03)], n=12), kulit, "leher:1")
    f.mata((0, .54, .84), (.82, .3, .45), .03, "leher:1", w.get("mata", "#141110"), mulai=awal)
    for t in (-1, 1):
        f.tambah(batang([(t * .022, .5, 1.035), (t * .08, .488, .99), (t * .132, .5, .89), (t * .14, .515, .8)], .007,
                        n=4), nada(kulit, .5), "leher:1")

    for nama, depan_ in (("depan", True), ("blk", False)):
        for huruf, t in SISI:
            z = 1 if depan_ else -1
            P = [np.array([t * x, y, z * v]) for x, y, v in
                 (((.36, .38, .3), (.52, .25, .36), (.54, .04, .44)) if depan_ else
                  ((.36, .37, .34), (.5, .24, .38), (.52, .04, .42)))]
            rantai = f"kaki_{nama}{huruf}"
            f.tulang(rantai, "kaki", P, sisi=t, urut=0 if depan_ else 1)
            f.tambah(bola(P[0], .11, n=12, lapis=7), sendi, f"{rantai}:0")
            f.tambah(batang([P[0] + (P[1] - P[0]) * a for a in (.1, .35, .8, .95)], [.085, .105, .09, .075], n=8),
                     rgb(w["kaki"]), f"{rantai}:0")
            f.tambah(bola(P[1], .082, n=10, lapis=6), sendi, f"{rantai}:1")
            f.tambah(batang([P[1] + (P[2] - P[1]) * a for a in (.12, .3, .7, 1.0)], [.075, .085, .09, .102], n=8),
                     rgb(w["kaki"]), f"{rantai}:1")
            f.tambah(loft([(P[2][0], .05, P[2][2] - .09, .08, .04, .05), (P[2][0], .06, P[2][2] + .02, .115, .06, .06),
                           (P[2][0], .045, P[2][2] + .1, .09, .035, .045)], n=8), rgb(w["telapak"]), f"{rantai}:1")
            for dx in (-.072, -.024, .024, .072):
                p = np.array([P[2][0] + dx, .035, P[2][2] + .09])
                f.tambah(kerucut(p, p + [dx * .3, -.033, .08], .024, 4), nada(perut, 1.15), f"{rantai}:1")
    f.tambah(batang([(0, .37, -.52), (0, .31, -.64), (0, .23, -.74)], [.075, .048, .006], n=8), rgb(w["ekor"]), "ekor:0")
    return f, "kura", ["Walk", "Retract"]


# ---------------------------------------------------------------- katak
def katak(w):
    f = Figur((0, .4, -.2))
    dasar, perut, totol = rgb(w["badan"]), rgb(w["perut"]), rgb("#55633f")
    sendi, kaki = rgb(w["sendi"]), rgb(w["kaki"])
    f.tulang("leher", "leher", [(0, .55, .15), (0, .68, .42), (0, .7, .68)])
    a = acak(200, 4)
    titik = [(0, .9, -.06), (.2, .9, .12), (-.19, .86, -.16), (.14, .66, -.4), (-.25, .66, -.32), (.34, .72, -.14),
             (-.35, .78, .08), (.02, .9, .2), (-.06, .7, -.38), (.35, .78, .18), (.25, .76, -.26), (-.13, .93, .12)]
    jari = [.105, .08, .095, .085, .065, .07, .085, .055, .055, .06, .055, .05]

    def bintik(P):
        hasil = np.full(len(P), 1.0)
        for p, r in zip(titik, jari):
            hasil = np.minimum(hasil, np.linalg.norm(P - p, axis=1) / r - 1)
        return hasil

    def mulut_y(P):
        return .665 + .035 * np.clip((.6 - P[:, 2]) / .3, 0, 1)

    def kulit(P, N):
        c = np.tile(dasar, (len(P), 1))
        c[np.asarray(bintik(P)) < 0] = totol
        c[((P[:, 2] > .2) & (P[:, 1] < mulut_y(P) - .015)) | (N[:, 1] < -.45)] = perut
        return c

    badan_ = [(-.55, .3, .1, .08, .08), (-.43, .37, .26, .22, .18), (-.17, .52, .39, .35, .29), (.13, .64, .42, .33, .31),
              (.36, .71, .37, .24, .26), (.55, .72, .27, .15, .18), (.66, .7, .13, .08, .09)]
    awal = len(f.v)
    f.tambah(badan(badan_, n=14), kulit, ("z", [(.15, "akar"), (.55, "leher:1")]), 4, bintik)
    for t in (-1, 1):
        o = np.array([t * .23, .92, .34])
        f.tambah(bola(o, .135, .125, .13, n=12, lapis=8), dasar, "leher:1")
        d = satuan((t * .72, .22, .65))
        f.tambah(bola(o + d * .082, .072, .07, .072, n=10, lapis=7), nada(dasar, 1.18), "leher:1")
        f.tambah(bola(o + d * .12, .052, .046, .05, n=10, lapis=7), "#17150f", "leher:1")
        f.tambah(bola((t * .1, .77, .66), .014, n=6, lapis=4), nada(dasar, .55), "leher:1")
        f.tambah(bola((t * .37, .75, .26), .062, .072, .062, n=10, lapis=5), nada(dasar, .9), "leher:1")
    garis = []
    for z, naik in ((.66, .0), (.6, .0), (.5, .0), (.36, .02), (.24, .03)):
        p = f.tembus((0, .665 + naik, z), (1, 0, 0), awal)
        garis.append(p + [.008, 0, 0])
    for t in (-1, 1):
        jalur = [(0, .665, f.tembus((0, .665, .3), (0, 0, 1), awal)[2] + .006)] + [(t * p[0], p[1], p[2]) for p in garis]
        f.tambah(batang(jalur, .011, n=4), nada(totol, .7), "leher:1")

    def _jari_katak(x, z, sisi_, pj, r, sendi_, selaput):
        f.tambah(bola((x, r * 1.1, z), r * 1.2, r * .85, r * 1.2, n=8, lapis=5), kaki, sendi_)
        ujung = []
        for a_ in (-38, -4, 30, 64):
            tt = np.radians(a_)
            u = np.array([x + sisi_ * pj * np.sin(tt), r * .55, z + pj * np.cos(tt)])
            f.tambah(batang([(x, r, z), u], [r * .56, r * .33], n=6), kaki, sendi_)
            f.tambah(bola(u, r * .52, r * .42, r * .52, n=8, lapis=5), kaki, sendi_)
            ujung.append(u)
        if selaput:
            for p, q in zip(ujung[:-1], ujung[1:]):
                f.tambah(lembar([(x, r * .7, z), p * .82 + [x * .18, 0, z * .18]],
                                [(x, r * .7, z + .001), q * .82 + [x * .18, 0, z * .18]], r * .35, Y),
                         nada(kaki, .92), sendi_)

    for huruf, t in SISI:
        P = [np.array([t * x, y, z]) for x, y, z in ((.35, .52, .28), (.49, .29, .29), (.47, .07, .47))]
        r_ = f"kaki_depan{huruf}"
        f.tulang(r_, "kaki", P, sisi=t, urut=0)
        f.tambah(bola(P[0], .1, n=12, lapis=7), sendi, f"{r_}:0")
        f.tambah(batang([P[0] + (P[1] - P[0]) * s_ for s_ in (.1, .35, .9)], [.07, .08, .055], n=8), kaki, f"{r_}:0")
        f.tambah(bola(P[1], .064, n=10, lapis=6), sendi, f"{r_}:1")
        f.tambah(batang([P[1] + (P[2] - P[1]) * s_ for s_ in (.12, .4, .92)], [.058, .072, .042], n=8), kaki, f"{r_}:1")
        _jari_katak(t * .48, .52, t, .17, .038, f"{r_}:1", False)

        P = [np.array([t * x, y, z]) for x, y, z in ((.29, .34, -.38), (.66, .48, -.08), (.54, .14, -.48),
                                                     (.68, .045, -.24))]
        r_ = f"kaki_blk{huruf}"
        f.tulang(r_, "kaki", P, sisi=t, urut=1)
        f.tambah(bola(P[0], .13, n=12, lapis=7), sendi, f"{r_}:0")
        paha = corak(kaki, totol, lambda Q, p0=(P[0] + P[1]) / 2: np.linalg.norm(Q - p0 - [0, .1, 0], axis=1) - .1)
        f.tambah(batang([P[0] + (P[1] - P[0]) * s_ for s_ in (.08, .4, .72, .95)], [.11, .15, .12, .085], n=10), paha,
                 f"{r_}:0", 3)
        f.tambah(bola(P[1], .095, n=12, lapis=7), sendi, f"{r_}:1")
        f.tambah(batang([P[1] + (P[2] - P[1]) * s_ for s_ in (.1, .4, .92)], [.085, .1, .065], n=8), kaki, f"{r_}:1")
        f.tambah(bola(P[2], .08, n=10, lapis=6), sendi, f"{r_}:2")
        f.tambah(batang([P[2], (P[2] + P[3]) / 2, P[3]], [.064, .06, .048], n=8), kaki, f"{r_}:2")
        _jari_katak(P[3][0], P[3][2], t, .23, .044, f"{r_}:2", True)
    return f, "katak", ["Idle", "Hop", "Jump", "Swim"]


# ---------------------------------------------------------------- ular
def ular(w):
    f = Figur((0, .12, 0))
    dasar, perut, belang = rgb(w["badan"]), rgb(w["perut"]), rgb("#514034")
    # gulungan bertumpuk: dari ekor di luar-bawah ke dalam-atas, lalu leher tegak
    a = np.linspace(0, 1, 110)
    sudut = np.radians(35) + a * 3.0 * 2 * np.pi
    jari = np.interp(a, [0, .22, .34, .55, .67, .88, 1], [.62, .61, .49, .46, .34, .3, .22])
    tinggi = np.interp(a, [0, .26, .38, .6, .7, 1], [.125, .135, .25, .265, .37, .4])
    gulung = np.stack([-jari * np.cos(sudut), tinggi, -jari * np.sin(sudut)], 1)
    tebal = np.interp(a, [0, .05, .18, .32, 1], [.014, .055, .11, .132, .135])
    ekor_luar = [gulung[0] + [-.42, -.09, -.34], gulung[0] + [-.2, -.06, -.2]]
    gulung = np.vstack([ekor_luar, gulung])
    tebal = np.r_[.006, .025, tebal]
    ujung = gulung[-1]
    leher = np.array([ujung, ujung * [.45, 1, .45] + [0, .09, -.02], (0, .66, -.11), (0, .86, -.03), (0, 1.06, .07),
                      (0, 1.26, .08), (0, 1.44, .03), (0, 1.58, .05), (0, 1.66, .16), (0, 1.67, .27)])
    r_leher = np.array([.145, .145, .14, .132, .122, .11, .1, .094, .09, .085])
    f.tulang("depan", "leher", [(0, .52, -.13), (0, .82, -.05), (0, 1.06, .07), (0, 1.26, .08), (0, 1.44, .03),
                                (0, 1.58, .06), (0, 1.68, .3)])
    f.tulang("belakang", "ekor", [gulung[9], gulung[5], gulung[2], gulung[0]])

    def belah(P, sumbu, atas, periode):
        s_ = sepanjang(P, sumbu)
        t = np.abs(np.mod(s_ / periode, 1.0) - .5) * 2
        return t * 1.15 + (1 - atas) * 1.5 - .92

    def atas_gulung(P):                                       # seberapa menghadap atas/luar
        pusat = sumbu_terdekat(P, gulung)
        d = P - pusat
        return np.clip(d[:, 1] / np.maximum(np.linalg.norm(d, axis=1), 1e-9), 0, 1)

    def sumbu_terdekat(P, t):
        hasil, jarak = np.zeros_like(P), np.full(len(P), np.inf)
        for i in range(len(t) - 1):
            d = t[i + 1] - t[i]
            u = np.clip((P - t[i]) @ d / max(d @ d, 1e-12), 0, 1)
            q = t[i] + np.outer(u, d)
            r = np.linalg.norm(P - q, axis=1)
            jarak_baru = r < jarak
            jarak[jarak_baru], hasil[jarak_baru] = r[jarak_baru], q[jarak_baru]
        return hasil

    def garis_gulung(P):
        return belah(P, gulung, atas_gulung(P), .25)

    def kulit_gulung(P, N):
        c = np.tile(dasar, (len(P), 1))
        c[garis_gulung(P) < 0] = belang
        c[N[:, 1] < -.45] = perut
        return c

    def kulit_leher(P, N):
        c = np.tile(dasar, (len(P), 1))
        c[belah(P, leher, np.clip(-N[:, 2], 0, 1), .22) < 0] = belang
        muda = N @ satuan((0, -.2, 1)) > .5
        ruas = np.mod(sepanjang(P, leher) / .075, 1.0) < .5
        c[muda] = perut
        c[muda & ruas] = perut * .92
        return c

    f.tambah(batang(gulung, tebal, n=12), kulit_gulung, "akar", 3, garis_gulung)
    f.tambah(batang(leher, r_leher, n=14, k=2), kulit_leher, ("halus", "depan"), 2)
    awal = len(f.v)
    f.tambah(badan([(.2, 1.665, .068, .06, .06), (.31, 1.680, .122, .08, .07), (.45, 1.670, .11, .066, .06),
                    (.56, 1.650, .066, .042, .04), (.59, 1.645, .026, .018, .018)], n=12),
             campur(dasar, perut, lambda P, N: (N[:, 1] < -.3) | (P[:, 1] < 1.638)), "depan:5", 2)
    f.mata((0, 1.675, .38), (.84, .3, .42), .024, "depan:5", w.get("mata", "#141110"), mulai=awal)
    for t in (-1, 1):
        f.tambah(batang([(t * .016, 1.638, .592), (t * .062, 1.630, .55), (t * .103, 1.635, .45), (t * .116, 1.645, .34)],
                        .006, n=4), belang, "depan:5")
        f.tambah(pipih([(t * .11, 1.695, .42), (t * .122, 1.690, .33), (t * .11, 1.660, .23)], [.012, .026, .02], .008,
                       (t, .2, 0), n=6), belang, "depan:5")
    return f, "belut", ["Sway", "Strike", "Idle"]


# ---------------------------------------------------------------- ikan dan hiu
def _sirip(f, atas, bawah, tebal, hadap, warna, sendi, jari=0):
    """Selaput sirip; jari > 0: tambah tulang sirip."""
    a, b = np.asarray(atas, float), np.asarray(bawah, float)
    f.tambah(lembar(a, b, tebal, hadap), warna, sendi)
    for i in range(1, jari + 1):
        t = i / (jari + 1)
        garis = a * (1 - t) + b * t
        f.tambah(batang(garis, np.linspace(tebal * .95, tebal * .3, len(garis)), n=5), nada(warna, .9), sendi)


def ikan(w):
    f = Figur((0, .62, 0))
    dasar, perut, sirip = rgb(w["badan"]), rgb(w["perut"]), rgb(w["sayap"])
    f.tulang("kepala", "leher", [(0, .62, .08), (0, .61, .32), (0, .59, .58)])
    f.tulang("badan", "ekor", [(0, .62, 0), (0, .63, -.14), (0, .63, -.28), (0, .63, -.42), (0, .66, -.8)])
    f.tulang("sirip_atas", "sirip", [(0, .87, .05), (0, 1.1, -.12)], sisi=1)
    f.tulang("sirip_bawah", "sirip", [(0, .39, -.05), (0, .2, -.2)], sisi=-1)
    kulit = campur(dasar, perut, lambda P, N: N[:, 1] < -.35)
    badan_ = [(-.44, .63, .045, .075, .07), (-.3, .63, .12, .17, .16), (-.08, .62, .215, .27, .25),
              (.17, .62, .235, .28, .25), (.36, .61, .19, .22, .19), (.5, .59, .11, .12, .11), (.57, .575, .05, .05, .05)]
    awal = len(f.v)
    f.tambah(badan(badan_[:3] + [(.13, .62, .233, .278, .25)], n=14), kulit, ("halus", "badan"), 1)
    f.tambah(badan([(.13, .62, .233, .278, .25)] + badan_[3:], n=14), kulit, "kepala:0")
    f.tambah(badan([(.115, .622, .244, .29, .26), (.15, .622, .246, .292, .262)], n=14), nada(dasar, .76), "kepala:0")
    f.mata((0, .62, .34), (.9, .12, .35), .036, "kepala:1", w.get("mata", "#141110"), mulai=awal)
    f.tambah(batang([(-.05, .555, .535), (0, .563, .582), (.05, .555, .535)], .016, n=6), nada(dasar, .7), "kepala:1")
    f.tambah(batang([(-.04, .528, .52), (0, .515, .562), (.04, .528, .52)], .014, n=6), nada(dasar, .7), "kepala:1")
    # sirip punggung bergerigi dan ekor ganda: bilah runcing yang menyebar
    def bilah(pangkal, ujung, lebar, warna, sendi, hadap=X):
        p, u = np.array(pangkal, float), np.array(ujung, float)
        f.tambah(pipih([p, p + (u - p) * .62, p + (u - p) * .9, u], [lebar * .7, lebar * 1.3, lebar, lebar * .3],
                       [.016, .013, .009, .004], hadap, n=8), warna, sendi)

    for i, (p, u, lb) in enumerate((((.84, .17), (1.1, .06), .05), ((.86, .09), (1.14, -.05), .058),
                                    ((.855, .0), (1.08, -.14), .058), ((.83, -.09), (.99, -.23), .052),
                                    ((.8, -.17), (.88, -.3), .04))):
        bilah((0, p[0], p[1]), (0, u[0], u[1]), lb, nada(sirip, 1.0 if i % 2 == 0 else .9), "sirip_atas:0")
    for naik in (1, -1):
        for i, (dy, z_, lb) in enumerate(((.37, -.8, .062), (.27, -.86, .07), (.16, -.84, .068), (.06, -.76, .06))):
            bilah((0, .63 + naik * .02, -.38), (0, .63 + naik * dy, z_), lb,
                  nada(sirip, (1.0 if i % 2 == 0 else .9) * (1.0 if naik > 0 else .96)), "badan:3")
    for t in (-1, 1):
        nama = "kanan" if t > 0 else "kiri"
        pangkal = np.array([t * .235, .54, .16])
        f.tulang(f"sirip_{nama}", "sirip", [pangkal, pangkal + [t * .18, -.14, -.16]], induk="kepala:0", sisi=t)
        f.tambah(bola(pangkal, .052, n=10, lapis=7), rgb(w["sendi"]), f"sirip_{nama}:0")
        _sirip(f, [pangkal, pangkal + [t * .14, -.04, -.05], pangkal + [t * .3, -.13, -.17]],
               [pangkal + [-t * .01, -.035, -.01], pangkal + [t * .04, -.17, -.09], pangkal + [t * .16, -.27, -.25]],
               .022, (0, 1, .4), sirip, f"sirip_{nama}:0", jari=3)
        _sirip(f, [(t * .07, .41, -.02), (t * .12, .3, -.13), (t * .17, .19, -.27)],
               [(t * .05, .41, -.11), (t * .06, .31, -.25), (t * .1, .23, -.36)], .02, X, sirip, "sirip_bawah:0", jari=2)
    return f, "ikan", ["Swim", "Turn", "Idle"]


def hiu(w):
    f = Figur((0, .55, 0))
    dasar, perut, sirip = rgb(w["badan"]), rgb(w["perut"]), rgb(w["sayap"])
    f.tulang("kepala", "leher", [(0, .55, .1), (0, .55, .45), (0, .53, 1.0)])
    f.tulang("badan", "ekor", [(0, .55, 0), (0, .55, -.25), (0, .56, -.5), (0, .57, -.75), (0, .7, -1.12)])

    def garis(P):
        z = P[:, 2]
        return P[:, 1] - (.49 + .035 * np.sin(z * 9) - .03 * np.clip((-z - .4) / .4, 0, 1))

    kulit = corak(dasar, perut, garis)
    badan_ = [(-.86, .585, .025, .04, .035), (-.66, .57, .075, .095, .085), (-.4, .555, .15, .165, .15),
              (-.05, .55, .235, .24, .21), (.3, .55, .245, .23, .21), (.6, .54, .2, .17, .17),
              (.84, .53, .13, .1, .11), (1.0, .53, .05, .04, .045)]
    awal = len(f.v)
    f.tambah(badan(badan_[:5], n=14), kulit, ("halus", "badan"), 4, garis)
    f.tambah(badan(badan_[4:], n=14), kulit, "kepala:0", 4, garis)
    f.mata((0, .55, .72), (.92, .14, .3), .028, "kepala:1", w.get("mata", "#141414"), mulai=awal)
    gelap = nada(dasar, .5)
    f.tambah(batang([(-.15, .44, .66), (-.1, .4, .8), (0, .415, .88), (.1, .4, .8), (.15, .44, .66)], .012, n=5), gelap,
             "kepala:1")
    for t in (-1, 1):
        for z in (.32, .25, .18):
            titik = [f.tembus((0, y, z - (y - .55) * .2), (t, 0, 0), awal) + [t * .004, 0, 0] for y in (.62, .55, .49)]
            f.tambah(batang(titik, .008, n=4), gelap, "kepala:0")
    # sirip punggung besar, sirip kecil, ekor bulan sabit
    f.tambah(pipih([(0, .73, .08), (0, .92, -.07), (0, 1.08, -.22)], [.17, .085, .008], [.035, .022, .005], X, n=6),
             sirip, "kepala:0")
    f.tambah(pipih([(0, .66, -.55), (0, .75, -.64)], [.055, .006], [.018, .004], X, n=6), sirip, "badan:2")
    f.tambah(pipih([(0, .47, -.56), (0, .39, -.66)], [.048, .006], [.016, .004], X, n=6), sirip, "badan:2")
    f.tambah(pipih([(0, .57, -.8), (0, .75, -.97), (0, .93, -1.11), (0, 1.02, -1.16)], [.1, .09, .048, .006],
                   [.034, .024, .014, .004], X, n=6), sirip, "badan:3")
    f.tambah(pipih([(0, .58, -.82), (0, .4, -.95), (0, .24, -1.0)], [.085, .052, .006], [.028, .018, .004], X, n=6),
             sirip, "badan:3")
    for t in (-1, 1):
        nama = "kanan" if t > 0 else "kiri"
        pangkal = np.array([t * .22, .45, .25])
        f.tulang(f"sirip_{nama}", "sirip", [pangkal, pangkal + [t * .45, -.16, -.22]], induk="kepala:0", sisi=t)
        f.tambah(bola(pangkal + [t * .02, 0, 0], .06, n=10, lapis=7), rgb(w["sendi"]), f"sirip_{nama}:0")
        f.tambah(pipih([pangkal, pangkal + [t * .25, -.09, -.1], pangkal + [t * .54, -.2, -.33]], [.11, .085, .008],
                       [.03, .02, .004], (0, 1, .2), n=6), sirip, f"sirip_{nama}:0")
        f.tambah(pipih([(t * .11, .41, -.28), (t * .24, .35, -.42)], [.055, .006], [.014, .004], Y, n=6), sirip,
                 "badan:1")
    return f, "ikan", ["Swim", "Turn", "Idle"]


# ---------------------------------------------------------------- bekicot
def bekicot(w):
    f = Figur((0, .3, 0))
    kulit, rumah = rgb(w["badan"]), rgb(w["tempurung"])
    f.tulang("leher", "leher", [(0, .2, .36), (0, .34, .54), (0, .52, .66)])
    f.tulang("belakang", "ekor", [(0, .1, -.1), (0, .08, -.45), (0, .05, -.82)])
    for t in (-1, 1):
        f.tulang(f"antena{'A' if t > 0 else 'B'}", "antena", [(t * .07, .6, .66), (t * .14, .78, .68),
                                                             (t * .2, .96, .7)], induk="leher:1", sisi=t)
    # kaki perut lebar dengan tepi bergelombang
    kaki = [(-.9, .035, .03, .025, .035), (-.66, .065, .17, .06, .065), (-.45, .085, .3, .085, .085),
            (-.15, .095, .27, .1, .095), (.14, .1, .33, .11, .1), (.42, .1, .24, .12, .1), (.6, .1, .2, .1, .1),
            (.68, .09, .09, .06, .08)]
    f.tambah(badan(kaki, n=12, kotak=.75), kulit, ("halus", "belakang"))
    f.tambah(loft([(0, .12, .2, .2, .14, .1), (0, .24, .45, .16, .14, .14), (0, .4, .57, .125, .12, .12),
                   (0, .52, .63, .12, .12, .11)], n=12), kulit, ("halus", "leher"))
    awal = len(f.v)
    f.tambah(badan([(.52, .53, .08, .08, .08), (.6, .56, .14, .12, .11), (.72, .545, .125, .1, .1),
                    (.8, .52, .07, .055, .06)], n=12), kulit, "leher:1")
    for t in (-1, 1):
        n_ = f"antena{'A' if t > 0 else 'B'}"
        f.tambah(batang([(t * .065, .62, .66), (t * .14, .79, .68), (t * .195, .93, .7)], [.04, .03, .027], n=7), kulit,
                 ("halus", n_))
        f.tambah(bola((t * .205, .96, .7), .052, n=10, lapis=7), kulit, f"{n_}:1")
        f.tambah(bola((t * .228, .967, .737), .028, n=8, lapis=6), "#17150f", f"{n_}:1")
        f.tambah(batang([(t * .07, .5, .74), (t * .14, .48, .86)], [.03, .018], n=7), kulit, "leher:1")
        f.tambah(bola((t * .14, .48, .86), .026, n=8, lapis=5), kulit, "leher:1")
    f.tambah(batang([(-.05, .49, .795), (0, .48, .81), (.05, .49, .795)], .007, n=4), nada(kulit, .6), "leher:1")
    # cangkang: badan bundar dengan lingkaran spiral bertingkat di sisi
    pusat = np.array([0, .56, -.2])

    def cakram(x0, x1, r0, r1, cy, cz, warna):
        a = np.linspace(0, 2 * np.pi, 17)[:-1] + np.pi / 16
        ring = lambda x, r: np.stack([np.full(16, -x), cy + r * np.sin(a), cz + r * np.cos(a)], 1)
        from figur import _tabung
        f.tambah(_tabung(np.stack([ring(x0, r0), ring((x0 + x1) / 2, (r0 + r1) / 2 * 1.04), ring(x1, r1)])), warna, "akar")

    f.tambah(bola(pusat, .26, .41, .41, n=18, lapis=11), rumah, "akar")
    for i, (x0, x1, r, cy, cz) in enumerate(((.17, .29, .3, .545, -.215), (.27, .36, .21, .53, -.23),
                                            (.34, .41, .135, .515, -.245), (.39, .45, .075, .505, -.255),
                                            (.43, .48, .034, .5, -.262))):
        cakram(x0, x1, r, r * .72, cy, cz, nada(rumah, .9 if i % 2 == 0 else 1.06))
        cakram(x0 - .012, x0 + .006, r * 1.06, r * 1.06, cy, cz, nada(rumah, .72))
    cakram(-.29, -.17, .2, .3, .545, -.215, nada(rumah, .95))
    f.tambah(batang([(0, .21, -.34), (.02, .2, -.12), (.02, .23, .07), (0, .34, .15), (0, .5, .19)],
                    [.04, .075, .085, .07, .035], n=8, k=2), nada(rumah, .88), "akar")          # bibir mulut cangkang
    return f, "ulat", ["Crawl", "Curl"]


# ---------------------------------------------------------------- orang utan
def _jumbai(f, pangkal, arah, pj, r, warna, sendi):
    p = np.asarray(pangkal, float)
    d = satuan(arah)
    f.tambah(pipih([p, p + d * pj * .5, p + d * pj], [r, r * .66, .004], [r * .55, r * .36, .003],
                   satuan((p[0], 0, p[2] + 1e-3)), n=5), warna, sendi)


def orang_utan(w):
    f = Figur((0, .66, 0))
    dasar, dada, muka = rgb(w["badan"]), rgb(w["perut"]), rgb(w["muka"])
    sendi, tapak = rgb(w["sendi"]), rgb(w["telapak"])
    f.tulang("punggung", "tulang", [(0, .72, 0), (0, .95, .02), (0, 1.14, 0)])
    f.tulang("leher", "leher", [(0, 1.24, .0), (0, 1.36, .05), (0, 1.52, .1)], induk="punggung:1")

    def seksi(baris):
        return [(0, y, z, rx, d, d) for y, z, rx, d in baris]

    f.tambah(loft(seksi([(.58, -.01, .1, .1), (.64, -.01, .2, .15), (.75, -.01, .17, .14)]), n=12), dasar, "akar")
    f.tambah(loft(seksi([(.72, .02, .175, .15), (.82, .045, .255, .215), (.95, .035, .255, .205), (1.05, .02, .23, .17)]),
                  n=14), dada, "punggung:0")
    f.tambah(loft(seksi([(.96, .0, .245, .175), (1.08, .01, .32, .2), (1.21, -.01, .335, .185), (1.3, -.03, .235, .145),
                         (1.37, -.03, .11, .095)]), n=14), campur(dasar, dada, lambda P, N: (N[:, 2] > .55) & (P[:, 1] < 1.24)),
             "punggung:1")
    for x in np.linspace(-.2, .2, 9):                                        # bulu di tepi dada
        _jumbai(f, (x, 1.05 - .05 * abs(x) * 3, .165 - .25 * x * x), (x * .5, -1, .12), .12, .035, dasar, "punggung:1")

    for huruf, t in SISI:
        P = [np.array([t * x, y, z]) for x, y, z in ((.37, 1.19, -.01), (.49, .9, -.02), (.535, .54, .045),
                                                     (.545, .39, .065))]
        r_ = f"kaki_depan{huruf}"
        f.tulang(r_, "kaki", P, induk="punggung:1", sisi=t, urut=0)
        f.tambah(bola(P[0], .122, n=12, lapis=7), sendi, f"{r_}:0")
        f.tambah(batang([P[0] + (P[1] - P[0]) * a for a in (.14, .34, .75, .93)], [.095, .128, .097, .07], n=8), dasar,
                 f"{r_}:0")
        f.tambah(bola(P[1], .07, n=10, lapis=6), sendi, f"{r_}:1")
        f.tambah(batang([P[1] + (P[2] - P[1]) * a for a in (.08, .3, .7, .94)], [.072, .115, .095, .056], n=8), dasar,
                 f"{r_}:1")
        f.tambah(bola(P[2], .05, n=8, lapis=5), sendi, f"{r_}:2")
        f.tambah(loft([(P[2][0], .51, .05, .05, .04, .04), (P[3][0], .42, .068, .08, .04, .04),
                       (P[3][0], .365, .076, .074, .033, .033)], n=8), tapak, f"{r_}:2")
        for i, dz in enumerate((-.012, .0, .012, .024)):
            x = P[3][0] + t * (-.045 + .03 * i)
            f.tambah(batang([(x, .375, .07 + dz), (x + t * .006, .31, .09 + dz), (x + t * .004, .26, .08 + dz)],
                            [.019, .016, .01], n=6), tapak, f"{r_}:2")
        f.tambah(batang([(P[3][0] - t * .055, .46, .065), (P[3][0] - t * .095, .41, .115), (P[3][0] - t * .09, .365, .135)],
                        [.028, .02, .013], n=6), tapak, f"{r_}:2")
        for a, b, ruas_ in ((0, 1, "0"), (1, 2, "1")):
            for i, u in enumerate(np.linspace(.3, .85, 4)):
                p = P[a] + (P[b] - P[a]) * u
                _jumbai(f, p + [t * .07, .02, -.02 - .01 * (i % 2)], (t * .45, -1, -.15), .12, .045, dasar, f"{r_}:{ruas_}")
                _jumbai(f, p + [0, .02, -.07], (t * .1, -1, -.5), .11, .04, dasar, f"{r_}:{ruas_}")

        K = [np.array([t * x, y, z]) for x, y, z in ((.145, .62, -.01), (.2, .39, .03), (.215, .11, -.01),
                                                     (.23, .05, .06))]
        r_ = f"kaki_blk{huruf}"
        f.tulang(r_, "kaki", K, sisi=t, urut=1, lutut=-1)
        f.tambah(bola(K[0], .095, n=12, lapis=7), sendi, f"{r_}:0")
        f.tambah(batang([K[0] + (K[1] - K[0]) * a for a in (.12, .34, .75, .95)], [.08, .105, .08, .062], n=8), dasar,
                 f"{r_}:0")
        f.tambah(bola(K[1], .068, n=10, lapis=6), sendi, f"{r_}:1")
        f.tambah(batang([K[1] + (K[2] - K[1]) * a for a in (.08, .3, .72, .92)], [.062, .088, .066, .048], n=8), dasar,
                 f"{r_}:1")
        f.tambah(bola(K[2], .052, n=8, lapis=5), sendi, f"{r_}:2")
        f.tambah(loft([(K[3][0], .05, -.07, .06, .045, .045), (K[3][0], .065, .03, .08, .055, .06),
                       (K[3][0], .045, .12, .088, .035, .045)], n=8), tapak, f"{r_}:2")
        for i in range(4):
            x = K[3][0] + t * (-.052 + .035 * i)
            f.tambah(batang([(x, .045, .11), (x + t * .012 * (i - 1.5), .025, .225 - .012 * i)], [.021, .014], n=6), tapak,
                     f"{r_}:2")
        f.tambah(batang([(K[3][0] - t * .06, .045, .04), (K[3][0] - t * .13, .025, .11)], [.03, .018], n=6), tapak,
                 f"{r_}:2")

    # kepala: rambut lebat, wajah bundar, moncong
    o = np.array([0, 1.49, .08])
    awal = len(f.v)
    f.tambah(bola(o, .165, .17, .15, n=14, lapis=9), dasar, "leher:1")
    f.tambah(bola(o + [0, -.012, .082], .122, .135, .09, n=14, lapis=9), muka, "leher:1")
    f.tambah(bola(o + [0, -.088, .125], .098, .062, .075, n=12, lapis=7), muka, "leher:1")
    for t in (-1, 1):
        f.tambah(bola(o + [t * .048, .022, .155], .042, .036, .025, n=10, lapis=5), nada(muka, 1.1), "leher:1")
        f.tambah(bola(o + [t * .048, .022, .18], .019, n=8, lapis=6), "#1c130f", "leher:1")
        f.tambah(bola(o + [t * .014, -.052, .198], .009, n=6, lapis=4), nada(muka, .45), "leher:1")
        f.tambah(bola(o + [t * .162, -.005, .02], .025, .045, .038, n=8, lapis=5), rgb(w["telinga"]), "leher:1")
    f.tambah(batang([o + [-.062, -.103, .178], o + [0, -.098, .203], o + [.062, -.103, .178]], .007, n=4),
             nada(muka, .5), "leher:1")
    r_ = acak(400, 21)
    emas = np.pi * (3 - 5 ** .5)
    for i in range(110):
        yy = 1 - 2 * (i + .5) / 110
        rr = (1 - yy * yy) ** .5
        d = np.array([np.cos(emas * i) * rr, yy, np.sin(emas * i) * rr])
        if d[2] > .35 and d[1] < .55 and abs(d[0]) < .75:
            continue
        if d[1] < -.75:
            continue
        p = o + d * [.15, .155, .135]
        _jumbai(f, p, d * .25 + [0, -.7 if d[1] < .7 else .5, -.35], .085 + .04 * r_[i], .052,
                nada(dasar, .9 + .2 * r_[i + 120]), "leher:1")
    for t in (-1, 1):                                                        # jambang pipi
        for dy, dx in ((-.04, .13), (-.09, .11), (-.13, .075)):
            _jumbai(f, o + [t * dx, dy, .07], (t * .35, -1, .1), .1, .042, dasar, "leher:1")
    besar = np.array([0, 1.36, .06])
    for i in range(awal, len(f.v)):
        f.v[i] = besar + (f.v[i] - besar) * 1.17
    return f, "primata", ["Walk", "Climb", "Hang", "Idle"]


# ---------------------------------------------------------------- kelelawar
def kelelawar(w):
    f = Figur((0, .45, 0))
    dasar, kepala, selaput = rgb(w["badan"]), rgb(w["kepala"]), rgb(w["sayap"])
    sendi = rgb(w["sendi"])
    f.tulang("punggung", "tulang", [(0, .42, 0), (0, .55, 0), (0, .68, 0)])
    f.tulang("leher", "leher", [(0, .7, 0), (0, .76, .01), (0, .9, .02)], induk="punggung:1")

    def seksi(baris):
        return [(0, y, 0, rx, d, d) for y, rx, d in baris]

    f.tambah(loft(seksi([(.3, .06, .06), (.35, .135, .115), (.43, .135, .115), (.47, .085, .08)]), n=12), dasar, "akar")
    f.tambah(loft(seksi([(.45, .075, .065), (.5, .095, .08), (.55, .075, .065)]), n=10), nada(dasar, .9), "punggung:0")
    f.tambah(loft(seksi([(.53, .095, .085), (.59, .152, .122), (.66, .158, .118), (.71, .085, .072)]), n=12), dasar,
             "punggung:1")
    f.tambah(batang([(0, .69, 0), (0, .76, .005)], .055, n=8), sendi, ("halus", "leher"))

    o = np.array([0, .87, .03])
    awal = len(f.v)
    f.tambah(badan([(-.12, .875, .06, .06, .06), (-.07, .88, .13, .115, .1), (.02, .875, .145, .12, .11),
                    (.1, .86, .105, .085, .09), (.14, .85, .06, .045, .055)], n=12, kotak=.9), kepala, "leher:1")
    f.mata(o, (.55, .06, .84), .024, "leher:1", w.get("mata", "#141110"), mulai=awal)
    hidung = np.array([0, .84, .165])
    f.tambah(bola(hidung, .046, .032, .03, n=10, lapis=5), rgb(w["telinga_dalam"]) * .82, "leher:1")
    for t in (-1, 1):
        f.tambah(bola(hidung + [t * .018, .002, .026], .009, .012, .007, n=6, lapis=4), "#3a2520", "leher:1")
        f.tambah(batang([(0, .805, .152), (t * .045, .802, .14)], .006, n=4), nada(kepala, .5), "leher:1")
        titik = np.array([(t * .085, .945, .0), (t * .15, 1.06, -.01), (t * .185, 1.17, -.02), (t * .2, 1.25, -.025)])
        hadap = satuan((t * .3, 0, 1))
        f.tambah(pipih(titik, [.06, .088, .058, .006], [.02, .018, .012, .003], hadap, n=8), rgb(w["telinga"]), "leher:1")
        f.tambah(pipih(titik[:3] * .9 + titik[1:] * .1 + hadap * .018, [.032, .058, .025], [.008, .008, .004], hadap, n=8),
                 rgb(w["telinga_dalam"]), "leher:1")

    besar = np.array([0, .78, .02])
    for i in range(awal, len(f.v)):
        f.v[i] = besar + (f.v[i] - besar) * 1.2

    for huruf, t in SISI:
        P = [np.array([t * x, y, z]) for x, y, z in ((.17, .65, 0), (.3, .53, -.01), (.43, .45, .07))]
        r_ = f"sayap{huruf}"
        f.tulang(r_, "sayap", P, induk="punggung:1", sisi=t)
        f.tambah(bola(P[0], .058, n=12, lapis=7), sendi, f"{r_}:0")
        f.tambah(batang([P[0] + (P[1] - P[0]) * a for a in (.2, .42, .8, .94)], [.032, .045, .033, .026], n=8), dasar,
                 f"{r_}:0")
        f.tambah(bola(P[1], .036, n=10, lapis=6), sendi, f"{r_}:1")
        f.tambah(batang([P[1] + (P[2] - P[1]) * a for a in (.1, .35, .9)], [.026, .037, .022], n=8), dasar, f"{r_}:1")
        f.tambah(bola(P[2], .03, n=8, lapis=6), dasar, f"{r_}:1")
        for dx, dy in ((.05, .03), (.02, .045)):
            f.tambah(batang([P[2], P[2] + [t * dx, dy, .045]], [.013, .006], n=5), dasar, f"{r_}:1")
        ujung = [np.array([t * x, y, z]) for x, y, z in ((.68, .1, .03), (.55, .04, -.01), (.41, .09, -.05),
                                                         (.27, .2, -.06))]
        W = P[2]
        for u in ujung[:3]:
            tengah = (W + u) / 2 + [t * .025, .02, .012]
            f.tambah(batang([W, tengah, u], [.017, .012, .005], n=5), nada(dasar, 1.05), f"{r_}:1")
        deret = [W * .5 + ujung[0] * .5 + [t * .045, .03, .01]] + ujung
        lengkung = []
        for p, q in zip(deret[:-1], deret[1:]):
            lengkung += [p, (p + q) / 2 * .86 + W * .14]
        lengkung.append(deret[-1])
        atas = [P[0] + [0, -.02, -.02], P[1] + [0, -.01, -.015], W + [0, -.008, -.01]]
        # selaput: dari tepi bergerigi ke lengan
        tepi_bawah = lengkung[::-1]
        u_ = np.linspace(0, 1, len(tepi_bawah))
        jalur_atas = np.array([(t * .11, .42, -.05), P[0] + [0, -.04, -.02], P[1] + [0, -.012, -.015], W,
                               (W + deret[0]) / 2, deret[0]])
        panjang = np.r_[0, np.cumsum(np.linalg.norm(np.diff(jalur_atas, axis=0), axis=1))]
        rata = np.stack([np.interp(u_ * panjang[-1], panjang, jalur_atas[:, i]) for i in range(3)], 1)
        awal_bawah = np.array(tepi_bawah, float)
        awal_bawah[0] = (t * .12, .27, -.06)
        for i in range(len(rata) - 1):
            f.tambah(lembar(rata[i:i + 2], awal_bawah[i:i + 2], .008, Z), nada(selaput, 1.0 if i % 2 else .94),
                     f"{r_}:{0 if i < len(rata) // 2 else 1}")

        K = [np.array([t * x, y, z]) for x, y, z in ((.075, .33, 0), (.135, .2, .025), (.13, .055, -.005))]
        r_ = f"kaki{huruf}"
        f.tulang(r_, "kaki", K, sisi=t, urut=1, lutut=-1)
        f.tambah(bola(K[0], .048, n=10, lapis=6), sendi, f"{r_}:0")
        f.tambah(batang([K[0] + (K[1] - K[0]) * a for a in (.15, .4, .9)], [.038, .048, .03], n=8), dasar, f"{r_}:0")
        f.tambah(bola(K[1], .033, n=10, lapis=6), sendi, f"{r_}:1")
        f.tambah(batang([K[1] + (K[2] - K[1]) * a for a in (.1, .35, .92)], [.028, .038, .022], n=8), dasar, f"{r_}:1")
        f.tambah(bola((K[2][0], .038, .01), .034, .026, .042, n=8, lapis=5), dasar, f"{r_}:1")
        for dx in (-.038, 0, .038):
            f.tambah(batang([(K[2][0] + dx * .4, .032, .03), (K[2][0] + dx * 1.6, .012, .11)], [.014, .006], n=5), dasar,
                     f"{r_}:1")
    return f, "burung", ["Fly", "Flap", "Glide", "Idle"]


BENTUK = {"SA-001": ikan, "SA-002": katak, "SA-003": kadal, "SA-004": bekicot, "SA-006": bebek, "SA-008": kura,
          "SA-009": dara, "SA-010": gagak, "SA-014": kelelawar, "SA-015": ular, "SA-017": orang_utan,
          "SA-018": buaya, "SA-023": hiu}
