"""Properti permainan (hiasan) dari bentuk dasar: kursi, kasur, pistol, sniper, palu.

Setiap properti = daftar bagian (verteks, segitiga, warna, logam, kekasaran).
Satuan "s" = tinggi karakter, sehingga ukurannya selalu proporsional.
"""

import numpy as np

KAYU = ((0.36, 0.19, 0.08), 0.0, 0.7)
KAIN = ((0.10, 0.20, 0.45), 0.0, 0.95)
PUTIH = ((0.80, 0.80, 0.78), 0.0, 0.9)
HITAM = ((0.03, 0.03, 0.035), 0.4, 0.5)
BAJA = ((0.35, 0.37, 0.40), 0.9, 0.35)
TUA = ((0.12, 0.13, 0.15), 0.8, 0.45)
KACA = ((0.05, 0.25, 0.45), 0.6, 0.1)
ZAITUN = ((0.13, 0.15, 0.07), 0.2, 0.7)
KULIT = ((0.18, 0.08, 0.03), 0.0, 0.8)


def balok(pusat, ukuran, bahan, putar_x=0.0):
    """Balok dengan sisi datar (tiap sisi punya verteks sendiri)."""
    h = np.asarray(ukuran, float) / 2
    v, t = [], []
    for sumbu in range(3):
        for tanda in (-1, 1):
            u, w = (sumbu + 1) % 3, (sumbu + 2) % 3
            awal = len(v)
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = np.zeros(3)
                p[sumbu], p[u], p[w] = tanda, a, b
                v.append(p * h)
            urut = [0, 1, 2, 3] if tanda > 0 else [0, 3, 2, 1]
            t += [[awal + urut[0], awal + urut[1], awal + urut[2]],
                  [awal + urut[0], awal + urut[2], awal + urut[3]]]
    v = np.array(v)
    if putar_x:
        c, s = np.cos(putar_x), np.sin(putar_x)
        v = v @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]).T
    return (v + pusat, np.array(t), *bahan)


def tabung(p0, p1, r, bahan, n=20):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    z = (p1 - p0) / np.linalg.norm(p1 - p0)
    x = np.cross(z, [0, 1, 0] if abs(z[1]) < 0.9 else [1, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    lingkar = r * (np.cos(a)[:, None] * x + np.sin(a)[:, None] * y)
    v = np.vstack([p0 + lingkar, p1 + lingkar, p0 + lingkar, p1 + lingkar, p0, p1])
    t = []
    for i in range(n):
        j = (i + 1) % n
        t += [[i, j, n + j], [i, n + j, n + i],
              [4 * n, 2 * n + j, 2 * n + i], [4 * n + 1, 3 * n + i, 3 * n + j]]
    return (v, np.array(t), *bahan)


def kursi(s, tinggi_duduk, z, lebar, z_sandaran):
    """Kursi: permukaan dudukan di y = tinggi_duduk."""
    dalam = z + 0.11 * s - z_sandaran
    zt = z_sandaran + dalam / 2
    tebal = 0.035 * s
    bagian = [balok((0, tinggi_duduk - tebal / 2, zt), (lebar, tebal, dalam), KAYU),
              balok((0, tinggi_duduk + 0.006 * s, zt), (lebar * 0.9, 0.014 * s, dalam * 0.9), KAIN)]
    for x in (-1, 1):
        for zk in (z_sandaran + 0.025 * s, z_sandaran + dalam - 0.025 * s):
            bagian.append(balok((x * (lebar / 2 - 0.025 * s), (tinggi_duduk - tebal) / 2, zk),
                                (0.035 * s, tinggi_duduk - tebal, 0.035 * s), KAYU))
        bagian.append(balok((x * (lebar / 2 - 0.025 * s), tinggi_duduk + 0.21 * s, z_sandaran),
                            (0.035 * s, 0.42 * s, 0.035 * s), KAYU))
    for y in (0.2, 0.31, 0.4):
        bagian.append(balok((0, tinggi_duduk + y * s, z_sandaran), (lebar, 0.05 * s, 0.02 * s), KAYU))
    return bagian


def kasur(s, lo, hi, tebal):
    """Kasur di bawah badan; lo/hi = batas badan yang sedang berbaring."""
    cx, cz = (lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2
    lx, lz = max(hi[0] - lo[0], 0.3 * s) + 0.14 * s, hi[2] - lo[2] + 0.14 * s
    return [balok((cx, tebal * 0.25, cz), (lx + 0.04 * s, tebal * 0.5, lz + 0.04 * s), KAYU),
            balok((cx, tebal * 0.75, cz), (lx, tebal * 0.5, lz), PUTIH),
            balok((cx, tebal + 0.02 * s, lo[2] + 0.11 * s), (lx * 0.7, 0.04 * s, 0.16 * s), KAIN),
            balok((cx, (tebal + 0.1 * s) / 2, lo[2] - 0.1 * s), (lx + 0.05 * s, tebal + 0.1 * s, 0.04 * s), KAYU)]


def pistol(s):
    """Titik genggam di (0,0,0), laras mengarah ke +z."""
    return [balok((0, -0.012 * s, -0.004 * s), (0.022 * s, 0.065 * s, 0.03 * s), HITAM, 0.25),
            balok((0, 0.032 * s, 0.035 * s), (0.028 * s, 0.032 * s, 0.13 * s), TUA),
            balok((0, 0.005 * s, 0.03 * s), (0.008 * s, 0.006 * s, 0.045 * s), HITAM),
            tabung((0, 0.036 * s, 0.095 * s), (0, 0.036 * s, 0.115 * s), 0.008 * s, BAJA),
            balok((0, 0.052 * s, 0.09 * s), (0.006 * s, 0.008 * s, 0.008 * s), HITAM)]


def sniper(s):
    """Senapan runduk. Genggaman pelatuk di (0,0,0), laras ke +z."""
    y = 0.035 * s
    bagian = [
        balok((0, 0.0, -0.005 * s), (0.022 * s, 0.065 * s, 0.028 * s), HITAM, 0.3),
        balok((0, y, 0.04 * s), (0.03 * s, 0.05 * s, 0.2 * s), TUA),
        balok((0, y - 0.01 * s, -0.12 * s), (0.028 * s, 0.05 * s, 0.13 * s), ZAITUN, -0.08),
        balok((0, y - 0.02 * s, -0.19 * s), (0.032 * s, 0.09 * s, 0.022 * s), HITAM),
        balok((0, y - 0.005 * s, 0.2 * s), (0.034 * s, 0.038 * s, 0.14 * s), ZAITUN),
        balok((0, -0.002 * s, 0.075 * s), (0.02 * s, 0.05 * s, 0.035 * s), HITAM, -0.15),
        tabung((0, y + 0.005 * s, 0.14 * s), (0, y + 0.005 * s, 0.5 * s), 0.008 * s, BAJA),
        tabung((0, y + 0.005 * s, 0.5 * s), (0, y + 0.005 * s, 0.545 * s), 0.014 * s, HITAM),
        tabung((0, y + 0.055 * s, -0.01 * s), (0, y + 0.055 * s, 0.13 * s), 0.014 * s, HITAM),
        tabung((0, y + 0.055 * s, 0.12 * s), (0, y + 0.055 * s, 0.165 * s), 0.022 * s, HITAM),
        tabung((0, y + 0.055 * s, -0.04 * s), (0, y + 0.055 * s, -0.005 * s), 0.019 * s, HITAM),
        tabung((0, y + 0.055 * s, 0.166 * s), (0, y + 0.055 * s, 0.169 * s), 0.019 * s, KACA),
        balok((0, y + 0.032 * s, 0.015 * s), (0.012 * s, 0.022 * s, 0.014 * s), HITAM),
        balok((0, y + 0.032 * s, 0.095 * s), (0.012 * s, 0.022 * s, 0.014 * s), HITAM)]
    for x in (-1, 1):
        bagian.append(tabung((x * 0.014 * s, y - 0.02 * s, 0.26 * s),
                             (x * 0.022 * s, y - 0.03 * s, 0.37 * s), 0.005 * s, BAJA, 8))
    return bagian


def palu(s):
    """Palu godam: genggaman di (0,0,0), gagang ke +z, kepala palu di ujung."""
    ujung = 0.34 * s
    bagian = [tabung((0, 0, -0.07 * s), (0, 0, ujung), 0.012 * s, KAYU),
              tabung((0, 0, -0.06 * s), (0, 0, 0.05 * s), 0.0145 * s, KULIT),
              tabung((0, 0, -0.085 * s), (0, 0, -0.065 * s), 0.019 * s, BAJA),
              balok((0, 0, ujung + 0.04 * s), (0.095 * s, 0.17 * s, 0.095 * s), BAJA)]
    for y in (-1, 1):
        bagian.append(balok((0, y * 0.095 * s, ujung + 0.04 * s), (0.11 * s, 0.025 * s, 0.11 * s), TUA))
    return bagian
