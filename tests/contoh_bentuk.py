"""Siluet buatan untuk tiap keluarga bentuk, dipakai oleh uji otomatis."""

import cv2
import numpy as np


class K:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.a = np.zeros((h, w, 4), np.uint8)

    def p(self, u, v):
        return int(u * (self.w - 1)), int(v * (self.h - 1))

    def elips(self, u, v, ru, rv, warna):
        cv2.ellipse(self.a, self.p(u, v), self.p(ru, rv), 0, 0, 360, (*warna, 255), -1)

    def garis(self, titik, tebal, warna):
        p = np.array([self.p(*t) for t in titik])
        cv2.polylines(self.a, [p], False, (*warna, 255), max(2, int(tebal * min(self.w, self.h))))

    def kotak(self, u0, v0, u1, v1, warna):
        cv2.rectangle(self.a, self.p(u0, v0), self.p(u1, v1), (*warna, 255), -1)

    def poli(self, titik, warna):
        cv2.fillPoly(self.a, [np.array([self.p(*t) for t in titik])], (*warna, 255))


A, B, C, D = (170, 120, 80), (110, 80, 60), (70, 130, 160), (200, 190, 170)


def _kaki4():
    k = K(600, 420)
    k.elips(0.52, 0.45, 0.27, 0.17, A)
    k.garis([(0.32, 0.4), (0.18, 0.24)], 0.14, A)
    k.elips(0.12, 0.2, 0.1, 0.11, A)
    k.garis([(0.76, 0.4), (0.9, 0.48), (0.97, 0.62)], 0.05, B)
    for x, warna in ((0.3, A), (0.4, B), (0.66, A), (0.76, B)):
        k.garis([(x, 0.52), (x - 0.02, 0.74), (x - 0.02, 0.93)], 0.075, warna)
    return k


def _burung():
    k = K(600, 420)
    k.elips(0.5, 0.5, 0.1, 0.2, A)
    k.elips(0.5, 0.2, 0.07, 0.11, B)
    for s in (-1, 1):
        k.poli([(0.5 + s * x, y) for x, y in ((0.06, 0.38), (0.3, 0.28), (0.49, 0.4), (0.3, 0.52), (0.07, 0.55))], C)
        k.garis([(0.5 + s * 0.06, 0.66), (0.5 + s * 0.09, 0.95)], 0.04, D)
    k.poli([(0.46, 0.66), (0.54, 0.66), (0.57, 0.9), (0.43, 0.9)], B)
    return k


def _burung_darat():
    k = K(480, 480)
    k.elips(0.58, 0.52, 0.22, 0.16, A)
    k.garis([(0.42, 0.45), (0.28, 0.25), (0.22, 0.14)], 0.08, A)
    k.elips(0.2, 0.14, 0.09, 0.08, B)
    k.garis([(0.14, 0.14), (0.04, 0.16)], 0.035, D)
    k.poli([(0.75, 0.46), (0.98, 0.58), (0.74, 0.62)], C)
    for x in (0.52, 0.69):
        k.garis([(x, 0.62), (x - 0.04, 0.8), (x, 0.95), (x - 0.09, 0.97)], 0.04, D)
    return k


def _ikan():
    k = K(600, 330)
    k.elips(0.42, 0.5, 0.36, 0.28, C)
    k.poli([(0.72, 0.45), (0.98, 0.18), (0.9, 0.5), (0.98, 0.82), (0.72, 0.55)], B)
    k.poli([(0.4, 0.26), (0.58, 0.05), (0.62, 0.3)], B)
    k.poli([(0.42, 0.74), (0.58, 0.95), (0.6, 0.7)], B)
    k.elips(0.14, 0.43, 0.025, 0.04, D)
    return k


def _paus():
    k = K(640, 300)
    k.elips(0.4, 0.48, 0.34, 0.26, C)
    k.garis([(0.68, 0.48), (0.86, 0.52)], 0.2, C)
    k.poli([(0.84, 0.5), (0.99, 0.28), (0.95, 0.52), (0.99, 0.72)], C)
    k.poli([(0.3, 0.66), (0.46, 0.96), (0.48, 0.68)], B)
    return k


def _pari():
    k = K(500, 480)
    k.poli([(0.5, 0.04), (0.66, 0.24), (0.99, 0.42), (0.6, 0.52), (0.5, 0.6), (0.4, 0.52), (0.01, 0.42),
            (0.34, 0.24)], C)
    k.garis([(0.5, 0.55), (0.5, 0.98)], 0.035, B)
    return k


def _belut():
    k = K(640, 200)
    k.garis([(0.05, 0.5), (0.3, 0.55), (0.55, 0.47), (0.8, 0.52)], 0.2, B)
    k.garis([(0.78, 0.52), (0.97, 0.5)], 0.09, B)
    k.elips(0.07, 0.5, 0.06, 0.16, A)
    return k


def _kadal():
    k = K(440, 560)
    k.elips(0.5, 0.45, 0.14, 0.17, C)
    k.garis([(0.5, 0.33), (0.5, 0.15)], 0.13, C)
    k.elips(0.5, 0.09, 0.11, 0.08, A)
    k.garis([(0.5, 0.6), (0.5, 0.75), (0.53, 0.86), (0.57, 0.97)], 0.07, C)
    for s in (-1, 1):
        k.garis([(0.5 + s * 0.1, 0.34), (0.5 + s * 0.3, 0.34), (0.5 + s * 0.43, 0.22)], 0.065, B)
        k.garis([(0.5 + s * 0.1, 0.56), (0.5 + s * 0.3, 0.57), (0.5 + s * 0.43, 0.69)], 0.065, B)
    return k


def _kura():
    k = K(500, 500)
    k.elips(0.5, 0.52, 0.28, 0.33, B)
    k.elips(0.5, 0.11, 0.09, 0.09, A)
    k.garis([(0.5, 0.2), (0.5, 0.12)], 0.11, A)
    k.garis([(0.5, 0.82), (0.5, 0.97)], 0.05, A)
    for s in (-1, 1):
        k.garis([(0.5 + s * 0.22, 0.36), (0.5 + s * 0.44, 0.22)], 0.11, A)
        k.garis([(0.5 + s * 0.22, 0.68), (0.5 + s * 0.44, 0.84)], 0.11, A)
    return k


def _katak():
    k = K(480, 480)
    k.elips(0.5, 0.45, 0.18, 0.24, C)
    k.elips(0.5, 0.18, 0.14, 0.14, C)
    for s in (-1, 1):
        k.garis([(0.5 + s * 0.12, 0.4), (0.5 + s * 0.34, 0.45), (0.5 + s * 0.4, 0.28)], 0.07, B)
        k.garis([(0.5 + s * 0.12, 0.64), (0.5 + s * 0.44, 0.56), (0.5 + s * 0.25, 0.82), (0.5 + s * 0.45, 0.96)],
                0.08, B)
    return k


def _laba(pasang=4, ekor=False, capit=False):
    k = K(520, 520)
    k.elips(0.5, 0.4, 0.1, 0.1, B)
    k.elips(0.5, 0.64, 0.14, 0.17, A)
    k.garis([(0.5, 0.4), (0.5, 0.62)], 0.09, B)
    for i in range(pasang):
        y = 0.4 + 0.2 * i / max(pasang - 1, 1)
        yt = 0.12 + 0.82 * i / max(pasang - 1, 1)
        for s in (-1, 1):
            k.garis([(0.5 + s * 0.06, y), (0.5 + s * 0.29, y + (yt - y) * 0.3), (0.5 + s * 0.47, yt)], 0.035, B)
    if ekor:
        k.garis([(0.5, 0.75), (0.5, 0.9), (0.54, 0.98)], 0.06, A)
    if capit:
        for s in (-1, 1):
            k.garis([(0.5 + s * 0.06, 0.34), (0.5 + s * 0.2, 0.18), (0.5 + s * 0.15, 0.08)], 0.04, B)
            k.elips(0.5 + s * 0.15, 0.07, 0.05, 0.06, A)
    return k


def _serangga(antena=False, sayap=0, capit=False):
    k = K(480, 520)
    k.elips(0.5, 0.2, 0.09, 0.08, B)
    k.elips(0.5, 0.42, 0.11, 0.13, A)
    k.elips(0.5, 0.72, 0.14, 0.22, B)
    k.garis([(0.5, 0.25), (0.5, 0.55)], 0.07, A)
    for s in (-1, 1):
        for y, ym, yt in ((0.36, 0.26, 0.08), (0.45, 0.48, 0.52), (0.52, 0.68, 0.92)):
            k.garis([(0.5 + s * 0.08, y), (0.5 + s * 0.3, ym), (0.5 + s * 0.46, yt)], 0.032, B)
        if antena or capit:
            k.garis([(0.5 + s * 0.05, 0.15), (0.5 + s * 0.14, 0.06), (0.5 + s * 0.22, 0.02)], 0.022, B)
        if sayap:
            k.poli([(0.5 + s * 0.06, 0.38), (0.5 + s * 0.3, 0.5), (0.5 + s * 0.4, 0.7), (0.5 + s * 0.1, 0.52)], D)
    return k


def _kupu():
    k = K(600, 460)
    k.elips(0.5, 0.55, 0.04, 0.3, B)
    k.elips(0.5, 0.25, 0.04, 0.07, B)
    for s in (-1, 1):
        k.poli([(0.5 + s * x, y) for x, y in ((0.02, 0.36), (0.22, 0.14), (0.47, 0.1), (0.44, 0.4), (0.04, 0.5))], A)
        k.poli([(0.5 + s * x, y) for x, y in ((0.02, 0.52), (0.4, 0.52), (0.38, 0.84), (0.16, 0.86))], C)
        k.garis([(0.5 + s * 0.02, 0.22), (0.5 + s * 0.14, 0.04)], 0.018, B)
    return k


def _ulat():
    k = K(640, 220)
    for i in range(9):
        k.elips(0.07 + 0.108 * i, 0.5, 0.075, 0.27, C if i % 2 else (90, 160, 80))
    return k


def _kepiting():
    k = K(560, 460)
    k.elips(0.5, 0.56, 0.24, 0.2, A)
    for s in (-1, 1):
        for i in range(4):
            y = 0.48 + 0.08 * i
            k.garis([(0.5 + s * 0.2, y), (0.5 + s * 0.36, y - 0.02 + 0.05 * i), (0.5 + s * 0.47, y + 0.04 + 0.09 * i)],
                    0.042, B)
        k.garis([(0.5 + s * 0.18, 0.42), (0.5 + s * 0.36, 0.24), (0.5 + s * 0.27, 0.13)], 0.08, A)
        k.elips(0.5 + s * 0.25, 0.1, 0.07, 0.08, B)
    return k


def _lobster():
    k = K(500, 640)
    k.elips(0.5, 0.36, 0.13, 0.15, A)
    k.garis([(0.5, 0.45), (0.5, 0.92)], 0.15, A)
    k.elips(0.5, 0.94, 0.17, 0.05, B)
    for s in (-1, 1):
        for i in range(3):
            y = 0.38 + 0.08 * i
            k.garis([(0.5 + s * 0.1, y), (0.5 + s * 0.26, y + 0.02), (0.5 + s * 0.4, y + 0.08)], 0.035, B)
        k.garis([(0.5 + s * 0.1, 0.3), (0.5 + s * 0.28, 0.22), (0.5 + s * 0.25, 0.12)], 0.07, A)
        k.elips(0.5 + s * 0.25, 0.09, 0.07, 0.07, B)
        k.garis([(0.5 + s * 0.04, 0.24), (0.5 + s * 0.16, 0.1), (0.5 + s * 0.44, 0.02)], 0.018, B)
    return k


def _lipan():
    k = K(360, 640)
    k.garis([(0.5, 0.05), (0.5, 0.95)], 0.2, A)
    for i in range(8):
        y = 0.12 + 0.76 * i / 7
        for s in (-1, 1):
            k.garis([(0.5 + s * 0.08, y), (0.5 + s * 0.34, y), (0.5 + s * 0.47, y + 0.02)], 0.045, B)
    return k


def _gurita():
    k = K(560, 560)
    k.elips(0.5, 0.25, 0.2, 0.23, A)
    for i in range(6):
        f = i / 5
        x, y = 0.05 + 0.9 * f, 0.96 - 0.22 * abs(2 * f - 1)
        k.garis([(0.36 + 0.28 * f, 0.42), ((0.36 + 0.28 * f + x) / 2, 0.68), (x, y)], 0.055, A)
    return k


def _ubur():
    k = K(480, 600)
    k.poli([(0.02, 0.4), (0.12, 0.14), (0.5, 0.02), (0.88, 0.14), (0.98, 0.4), (0.5, 0.45)], (150, 110, 200))
    for i in range(5):
        x = 0.18 + 0.16 * i
        k.garis([(x * 0.6 + 0.2, 0.4), (x - 0.02, 0.7), (x, 0.98)], 0.04, (180, 140, 220))
    return k


def _anemon():
    k = K(520, 520)
    k.elips(0.5, 0.74, 0.2, 0.24, A)
    for i in range(7):
        f = i / 6
        x, y = 0.04 + 0.92 * f, 0.05 + 0.32 * (2 * f - 1) ** 2
        k.garis([(0.32 + 0.36 * f, 0.6), (x, y)], 0.055, (200, 90, 130))
    return k


def _bintang(n=5):
    k = K(520, 520)
    k.elips(0.5, 0.52, 0.14, 0.14, A)
    for i in range(n):
        a = 2 * np.pi * i / n
        k.garis([(0.5, 0.52), (0.5 + 0.45 * np.sin(a), 0.52 - 0.47 * np.cos(a))], 0.1 if n <= 5 else 0.04, A)
    return k


def _tanaman():
    k = K(480, 560)
    k.garis([(0.5, 0.96), (0.5, 0.4)], 0.08, B)
    k.elips(0.5, 0.24, 0.2, 0.2, (70, 140, 60))
    for s in (-1, 1):
        k.garis([(0.5, 0.55), (0.5 + s * 0.3, 0.4)], 0.045, B)
        k.elips(0.5 + s * 0.34, 0.36, 0.13, 0.11, (90, 160, 70))
    return k


def _lengan_robot():
    k = K(560, 480)
    k.kotak(0.62, 0.86, 0.84, 0.99, B)
    k.garis([(0.72, 0.86), (0.68, 0.45), (0.4, 0.18), (0.18, 0.38), (0.08, 0.55)], 0.08, (220, 160, 40))
    for p in ((0.68, 0.45), (0.4, 0.18), (0.18, 0.38)):
        k.elips(*p, 0.05, 0.06, B)
    return k


def _manusia():
    k = K(440, 640)
    k.elips(0.5, 0.09, 0.11, 0.08, D)
    k.garis([(0.5, 0.15), (0.5, 0.2)], 0.11, D)
    k.poli([(0.36, 0.19), (0.64, 0.19), (0.61, 0.52), (0.39, 0.52)], C)
    for s in (-1, 1):
        k.garis([(0.5 + s * 0.14, 0.22), (0.5 + s * 0.3, 0.38), (0.5 + s * 0.42, 0.52)], 0.085, A)
        k.garis([(0.5 + s * 0.08, 0.5), (0.5 + s * 0.13, 0.74), (0.5 + s * 0.17, 0.97)], 0.11, B)
    return k


def _mobil():
    k = K(640, 320)
    k.poli([(0.03, 0.75), (0.05, 0.48), (0.24, 0.42), (0.38, 0.12), (0.7, 0.12), (0.84, 0.44), (0.97, 0.5),
            (0.97, 0.75)], (190, 50, 50))
    k.poli([(0.4, 0.18), (0.66, 0.18), (0.76, 0.42), (0.32, 0.42)], C)
    for x in (0.22, 0.78):
        k.elips(x, 0.76, 0.11, 0.22, (30, 30, 34))
        k.elips(x, 0.76, 0.05, 0.1, D)
    return k


def _benda(keluarga):
    k = K(480, 480)
    if keluarga == "statis":
        k.elips(0.5, 0.6, 0.34, 0.38, C)
        k.kotak(0.4, 0.02, 0.6, 0.3, C)
    elif keluarga == "engsel":
        k.kotak(0.2, 0.02, 0.8, 0.98, B)
        k.kotak(0.26, 0.08, 0.74, 0.94, A)
        k.elips(0.68, 0.52, 0.035, 0.035, D)
    elif keluarga in ("geser", "kunci"):
        k.kotak(0.05, 0.15, 0.95, 0.85, B)
        k.kotak(0.12, 0.36, 0.88, 0.64, A)
        k.kotak(0.42, 0.47, 0.58, 0.53, D)
    elif keluarga == "tuas":
        k.kotak(0.2, 0.7, 0.8, 0.98, B)
        k.garis([(0.5, 0.75), (0.5, 0.1)], 0.08, D)
        k.elips(0.5, 0.1, 0.09, 0.09, (200, 40, 40))
    elif keluarga == "katup":
        k.kotak(0.05, 0.62, 0.95, 0.92, C)
        k.garis([(0.5, 0.62), (0.5, 0.25)], 0.08, B)
        cv2.circle(k.a, k.p(0.5, 0.22), 90, (200, 50, 40, 255), 22)
        k.garis([(0.32, 0.22), (0.68, 0.22)], 0.04, (200, 50, 40))
    elif keluarga == "lipat":
        for i, w in enumerate((A, B, A)):
            k.kotak(0.1, 0.02 + 0.32 * i, 0.9, 0.34 + 0.32 * i, w)
    elif keluarga == "pegas":
        k.garis([(0.3 if i % 2 else 0.7, 0.05 + 0.09 * i) for i in range(11)], 0.07, D)
    elif keluarga == "roda":
        k.elips(0.5, 0.5, 0.46, 0.46, (35, 35, 40))
        k.elips(0.5, 0.5, 0.3, 0.3, D)
        for a in range(6):
            k.garis([(0.5, 0.5), (0.5 + 0.3 * np.cos(a), 0.5 + 0.3 * np.sin(a))], 0.04, B)
    elif keluarga in ("gigi", "mesin"):
        k.kotak(0.04, 0.3, 0.96, 0.96, B)
        for (x, y, r) in ((0.3, 0.52, 0.24), (0.72, 0.4, 0.18), (0.72, 0.78, 0.13)):
            for i in range(14):
                a = i * 2 * np.pi / 14
                k.garis([(x, y), (x + r * 1.13 * np.cos(a), y + r * 1.13 * np.sin(a))], 0.035, D)
            k.elips(x, y, r, r, D)
            k.elips(x, y, r * 0.25, r * 0.25, B)
    elif keluarga == "engkol":
        k.kotak(0.04, 0.3, 0.98, 0.82, B)
        k.elips(0.25, 0.55, 0.22, 0.22, D)
        k.elips(0.36, 0.55, 0.04, 0.04, B)
        k.kotak(0.68, 0.42, 0.95, 0.68, A)
    elif keluarga == "piston":
        k.kotak(0.04, 0.4, 0.96, 0.96, B)
        for i in range(4):
            k.kotak(0.09 + 0.22 * i, 0.08, 0.25 + 0.22 * i, 0.5, D)
    elif keluarga == "kipas":
        k.kotak(0.4, 0.4, 0.6, 0.98, B)
        for i in range(4):
            a = i * np.pi / 2 + 0.4
            k.garis([(0.5, 0.4), (0.5 + 0.32 * np.cos(a), 0.4 + 0.32 * np.sin(a))], 0.11, C)
        k.elips(0.5, 0.4, 0.07, 0.07, D)
    elif keluarga == "pompa":
        k.kotak(0.2, 0.38, 0.72, 0.96, C)
        k.kotak(0.43, 0.04, 0.57, 0.4, D)
        k.elips(0.78, 0.7, 0.14, 0.14, B)
    elif keluarga == "konveyor":
        k = K(640, 260)
        k.kotak(0.1, 0.45, 0.9, 0.8, (50, 50, 55))
        k.elips(0.1, 0.62, 0.08, 0.2, D)
        k.elips(0.9, 0.62, 0.08, 0.2, D)
        k.kotak(0.25, 0.78, 0.3, 0.99, B)
        k.kotak(0.7, 0.78, 0.75, 0.99, B)
    elif keluarga == "jam":
        k.elips(0.5, 0.5, 0.48, 0.48, B)
        k.elips(0.5, 0.5, 0.4, 0.4, D)
        for i in range(12):
            a = i * np.pi / 6
            k.elips(0.5 + 0.33 * np.cos(a), 0.5 + 0.33 * np.sin(a), 0.02, 0.02, B)
    return k


def contoh(keluarga, opsi=None):
    """Gambar RGBA untuk satu keluarga, dengan sedikit bayangan agar ada tekstur."""
    opsi = opsi or {}
    khusus = {"kaki4": _kaki4, "burung": _burung, "burung_darat": _burung_darat, "ikan": _ikan, "paus": _paus,
              "pari": _pari, "belut": _belut, "kadal": _kadal, "kura": _kura, "katak": _katak, "kupu": _kupu,
              "ulat": _ulat, "kepiting": _kepiting, "lobster": _lobster, "lipan": _lipan, "gurita": _gurita,
              "ubur": _ubur, "anemon": _anemon, "tanaman": _tanaman, "lengan_robot": _lengan_robot,
              "humanoid": _manusia, "primata": _manusia, "kendaraan": _mobil}
    if keluarga == "laba":
        k = _laba(ekor=opsi.get("ekor", False), capit=opsi.get("capit", False))
    elif keluarga == "serangga":
        k = _serangga(opsi.get("antena", False), opsi.get("sayap", 0), opsi.get("capit", False))
    elif keluarga == "bintang":
        k = _bintang(opsi.get("lengan", 5))
    elif keluarga in khusus:
        k = khusus[keluarga]()
    else:
        k = _benda(keluarga)
    a = k.a
    y = np.linspace(1.12, 0.82, a.shape[0])[:, None, None]
    derau = cv2.GaussianBlur(np.random.default_rng(5).normal(0, 1, a.shape[:2]).astype(np.float32), (0, 0), 3) * 30
    a[..., :3] = np.clip(a[..., :3] * y + derau[..., None], 0, 255)
    return a
