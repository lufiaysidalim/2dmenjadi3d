"""Pose dan gerakan: diterapkan pada rangka, lalu disimpan sebagai animasi GLB.

Kerangka badan: x ke kanan gambar, y ke atas, z ke depan.
Pose ditulis sebagai ARAH tulang atau TARGET tangan/kaki (inverse kinematics),
sehingga tidak bergantung pada pose awal di foto.
"""

import numpy as np
from scipy.spatial.transform import Rotation

import properti
from rangka import INDUK, SENDI, UJUNG

PI = np.pi


def _n(a):
    a = np.asarray(a, float)
    return a / max(np.linalg.norm(a), 1e-9)


def _busur(a, b):
    """Rotasi terpendek yang membawa arah a ke arah b."""
    a, b = _n(a), _n(b)
    c = np.cross(a, b)
    s, d = np.linalg.norm(c), float(a @ b)
    if s < 1e-8:
        if d > 0:
            return np.eye(3)
        t = _n(np.cross(a, [0, 0, 1] if abs(a[2]) < 0.9 else [1, 0, 0]))
        return Rotation.from_rotvec(t * PI).as_matrix()
    return Rotation.from_rotvec(c / s * np.arctan2(s, d)).as_matrix()


def rx(a):
    return Rotation.from_euler("x", a).as_matrix()


def _halus(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


class Rangka:
    def __init__(self, P, v, sendi_idx, sendi_bobot):
        self.P = P                                    # posisi istirahat tiap titik
        lompat = max(1, len(v) // 3000)
        self.v = v[::lompat]
        self.ji = sendi_idx[::lompat]
        self.jw = sendi_bobot[::lompat]
        self.H = float(v[:, 1].max() - v[:, 1].min())
        self.v_penuh, self.ji_penuh, self.jw_penuh = v, sendi_idx, sendi_bobot
        L = lambda a, b: float(np.linalg.norm(P[b] - P[a]))
        self.L1 = (L("pahaA", "lututA") + L("pahaB", "lututB")) / 2
        self.L2 = (L("lututA", "kakiA") + L("lututB", "kakiB")) / 2
        self.U = (L("bahuA", "sikuA") + L("bahuB", "sikuB")) / 2
        self.F = (L("sikuA", "tanganA") + L("sikuB", "tanganB")) / 2
        # tinggi mata kaki di atas telapak, dihitung per kaki (foto bisa miring)
        kuat = sendi_idx[np.arange(len(v)), sendi_bobot.argmax(1)]
        self.ah_kaki = {}
        for s in "AB":
            telapak = v[kuat == SENDI.index("kaki" + s), 1]
            dasar = telapak.min() if len(telapak) else v[:, 1].min()
            self.ah_kaki[s] = float(max(P["kaki" + s][1] - dasar, 0.01 * self.H))
        self.ah = (self.ah_kaki["A"] + self.ah_kaki["B"]) / 2
        # tinggi pinggul saat berdiri tegak
        self.berdiri = self.ah + float(P["pinggul"][1] - P["pahaA"][1]) + 0.94 * (self.L1 + self.L2)

    # ------------------------------------------------------------ penyelesaian
    def selesaikan(self, spek):
        """spek -> (rotasi global, posisi sendi) dalam ruang dunia."""
        P = self.P
        arah = spek.get("arah", {})
        ik = spek.get("ik", {})
        diam = spek.get("diam", ())
        R, pos = {}, {}
        pos["pinggul"] = np.asarray(spek.get("pinggul", P["pinggul"]), float)

        def istirahat(j):
            return P[UJUNG[j]] - P[j]

        def atur(j):
            dasar = R[INDUK[j]] if j in INDUK else np.eye(3)
            if j in diam:
                R[j] = np.eye(3)
            elif j in arah:
                R[j] = _busur(dasar @ istirahat(j), arah[j]) @ dasar
            else:
                R[j] = dasar
            if j in INDUK:
                p = INDUK[j]
                pos[j] = pos[p] + R[p] @ (P[j] - P[p])

        for j in ("pinggul", "perut", "dada", "leher", "kepala"):
            atur(j)

        for s in "AB":
            for nama, a, b, c, induk in (("lengan", "bahu", "siku", "tangan", "dada"),
                                         ("tungkai", "paha", "lutut", "kaki", "pinggul")):
                a, b, c = a + s, b + s, c + s
                pos[a] = pos[induk] + R[induk] @ (P[a] - P[induk])
                if nama + s in ik:
                    target, kutub = ik[nama + s]
                    l1 = np.linalg.norm(P[b] - P[a])
                    l2 = np.linalg.norm(P[c] - P[b])
                    d = np.asarray(target, float) - pos[a]
                    jauh = np.clip(np.linalg.norm(d), abs(l1 - l2) * 1.05 + 1e-4, (l1 + l2) * 0.998)
                    u = _n(d)
                    k = _n(np.asarray(kutub, float) - u * (np.asarray(kutub, float) @ u))
                    cos = np.clip((l1 ** 2 + jauh ** 2 - l2 ** 2) / (2 * l1 * jauh), -1, 1)
                    tengah = pos[a] + l1 * (cos * u + np.sqrt(1 - cos ** 2) * k)
                    arah = dict(arah, **{a: tengah - pos[a], b: pos[a] + jauh * u - tengah})
                atur(a)
                atur(b)
                atur(c)

        # putar seluruh badan (tidur, terbang, salto, berdiri dengan tangan)
        akar = spek.get("putar", np.eye(3))
        pusat = pos["pinggul"].copy()
        G = {j: akar @ R[j] for j in R}
        pos = {j: akar @ (p - pusat) + pusat for j, p in pos.items()}
        return G, pos

    def kulit(self, G, pos, penuh=False):
        """Posisi verteks setelah pose (linear blend skinning)."""
        v, ji, jw = ((self.v_penuh, self.ji_penuh, self.jw_penuh) if penuh
                     else (self.v, self.ji, self.jw))
        hasil = np.zeros_like(v)
        for k, j in enumerate(SENDI):
            w = (jw * (ji == k)).sum(1)
            pakai = w > 0
            if pakai.any():
                hasil[pakai] += w[pakai, None] * ((v[pakai] - self.P[j]) @ G[j].T + pos[j])
        return hasil


# ---------------------------------------------------------------- daftar pose
def _daftar(r):
    P, H, L = r.P, r.H, r.L1 + r.L2
    U, F, ah = r.U, r.F, r.ah
    px, pz = P["pinggul"][0], P["pinggul"][2]
    pl = lambda y, dx=0.0, dz=0.0: np.array([px + dx, y, pz + dz])
    bahu = lambda s: P["bahu" + s]
    sisi = (("A", -1), ("B", 1))

    def kaki(spek, z=(0, 0), y=(0, 0), lebar=1.0, kutub_x=0.15):
        ik = spek.setdefault("ik", {})
        for (s, t), dz, dy in zip(sisi, z, y):
            x = px + (P["kaki" + s][0] - px) * lebar
            ik["tungkai" + s] = ((x, r.ah_kaki[s] + dy, pz + dz), (t * kutub_x, 0.1, 1))
        spek.setdefault("diam", ("kakiA", "kakiB"))
        return spek

    def santai(spek, kecuali=""):
        a = spek.setdefault("arah", {})
        for s, t in sisi:
            if s not in kecuali:
                a["bahu" + s] = (t * 0.32, -1, 0.02)
                a["siku" + s] = (t * 0.18, -1, 0.18)
        return spek

    def napas(t, spek):
        a = spek.setdefault("arah", {})
        a.setdefault("perut", (0, 1, 0.015 * np.sin(2 * PI * t)))
        return spek

    def rentang(t):
        a = {}
        for s, k in sisi:
            a["bahu" + s] = a["siku" + s] = a["tangan" + s] = (k, 0, 0)
        return napas(t, kaki({"pinggul": pl(r.berdiri), "arah": a}))

    tinggi_duduk = ah + r.L2 * 0.93

    def duduk(t):
        y = tinggi_duduk + 0.055 * H
        spek = {"pinggul": pl(y), "arah": {"dada": (0, 1, 0.03), "leher": (0, 1, 0.12)},
                "ik": {}, "diam": ("kakiA", "kakiB")}
        for s, k in sisi:
            x = px + (P["paha" + s][0] - px) * 1.6
            spek["ik"]["tungkai" + s] = ((x, r.ah_kaki[s], pz + r.L1 * 0.95), (k * 0.2, 0.6, 1))
            spek["ik"]["lengan" + s] = ((x + k * 0.02 * H, y + 0.04 * H, pz + r.L1 * 0.6),
                                        (k, -0.2, -0.7))
        return napas(t, spek)

    def jongkok(t):
        y = ah + r.L2 * 0.5 + 0.04 * H
        spek = {"pinggul": pl(y, dz=-r.L1 * 0.35),
                "arah": {"perut": (0, 0.72, 0.7), "dada": (0, 0.78, 0.62),
                         "leher": (0, 0.95, 0.3), "kepala": (0, 1, 0.05)}}
        kaki(spek, lebar=1.1, kutub_x=0.5)
        for s, k in sisi:
            spek["ik"]["lengan" + s] = ((px + k * 0.1 * H, y * 0.75, pz + 0.22 * H), (k, 0, -0.5))
        return napas(t, spek)

    def jalan(t, lari=False):
        f = 2 * PI * t
        maju = (0.55 if lari else 0.3) * L
        angkat = (0.3 if lari else 0.1) * L
        z = (maju * np.sin(f), maju * np.sin(f + PI))
        y = (angkat * max(0, np.cos(f)), angkat * max(0, np.cos(f + PI)))
        naik = (0.05 * H * abs(np.cos(f)) - 0.05 * H) if lari else (0.012 * H * np.cos(2 * f) - 0.03 * H)
        condong = 0.42 if lari else 0.08
        spek = {"pinggul": pl(r.berdiri + naik),
                "arah": {"perut": (0, 1, condong), "dada": (0, 1, condong * 1.1),
                         "leher": (0, 1, condong * 0.3), "kepala": (0, 1, 0)}}
        kaki(spek, z, y, lebar=0.75)
        del spek["diam"]
        for (s, k), geser in zip(sisi, (PI, 0)):     # lengan berlawanan dengan kaki
            ayun = np.sin(f + geser)
            a = spek["arah"]
            if lari:
                a["bahu" + s] = (k * 0.25, -0.6, 0.85 * ayun)
                a["siku" + s] = (k * 0.02, 0.15 + 0.5 * max(ayun, 0), 0.9)
            else:
                a["bahu" + s] = (k * 0.2, -1, 0.45 * ayun)
                a["siku" + s] = (k * 0.1, -1, 0.45 * ayun + 0.35)
        return spek

    def tidur(t):
        spek = {"pinggul": pl(r.berdiri), "putar": rx(-PI / 2),
                "arah": {"perut": (0, 1, 0), "dada": (0, 1, 0.012 * np.sin(2 * PI * t)),
                         "leher": (0, 1, 0.1), "kepala": (0.12, 1, 0.15)}}
        for s, k in sisi:
            a = spek["arah"]
            a["bahu" + s], a["siku" + s] = (k * 0.25, -1, 0), (k * 0.08, -1, 0.05)
            a["paha" + s], a["lutut" + s] = (k * 0.09, -1, 0), (k * 0.05, -1, 0)
            a["kaki" + s] = (k * 0.2, -0.4, 1)
        return spek

    def tembak_kaki(spek):
        return kaki(spek, z=(-0.16 * L, 0.16 * L), lebar=1.05)

    def pistol(t):
        spek = tembak_kaki({"pinggul": pl(r.berdiri - 0.04 * H),
                            "arah": {"perut": (0, 1, 0.08), "dada": (0, 1, 0.1)}})
        sasaran = np.array([px - 0.02 * H, bahu("A")[1] - 0.05 * H,
                            pz + (U + F) * 0.9 + 0.003 * H * np.sin(2 * PI * t)])
        spek["ik"]["lenganA"] = (sasaran, (-1, -0.8, 0))
        spek["ik"]["lenganB"] = (sasaran + [0.035 * H, -0.02 * H, -0.015 * H], (1, -0.8, 0))
        return spek

    def bidik(t):
        spek = tembak_kaki({"pinggul": pl(r.berdiri - 0.05 * H),
                            "arah": {"perut": (0, 1, 0.1), "dada": (0, 1, 0.12),
                                     "leher": (-0.2, 1, 0.3), "kepala": (-0.3, 1, 0.22)}})
        a = bahu("A") + [0.05 * H, -0.1 * H, 0.13 * H + 0.002 * H * np.sin(2 * PI * t)]
        spek["ik"]["lenganA"] = (a, (-1, -0.7, -0.4))
        spek["ik"]["lenganB"] = (a + [0.015 * H, 0.0, 0.2 * H], (0.4, -1, 0))
        return spek

    def godam(t):
        # 0..0.45 angkat, 0.45..0.65 hantam, sisanya tahan lalu kembali
        k = _halus(t / 0.45) if t < 0.45 else 1 - _halus((t - 0.45) / 0.18) if t < 0.8 \
            else 0.0
        if t >= 0.8:
            k = _halus((t - 0.8) / 0.2) * 0.15
        campur = lambda a, b: _n(a) * (1 - k) + _n(b) * k
        spek = tembak_kaki({"pinggul": pl(r.berdiri - 0.06 * H * (1 - k)),
                            "arah": {"perut": campur((0, 0.9, 0.45), (0, 1, -0.12)),
                                     "dada": campur((0, 0.85, 0.5), (0, 1, -0.15)),
                                     "leher": (0, 1, 0.1)}})
        a = spek["arah"]
        a["bahuA"] = campur((-0.3, -0.35, 1), (-0.55, 0.85, -0.2))
        a["sikuA"] = campur((-0.05, -0.6, 0.8), (-0.05, 0.55, -0.85))
        a["tanganA"] = a["sikuA"]
        a["bahuB"], a["sikuB"] = (0.6, -0.8, 0.15), (0.2, -0.5, 0.8)
        return spek

    def terbang(t):
        spek = {"pinggul": pl(0.75 * H + 0.035 * H * np.sin(2 * PI * t)), "putar": rx(PI * 0.43),
                "arah": {"perut": (0, 1, -0.05), "dada": (0, 1, -0.12),
                         "leher": (0, 0.7, -0.7), "kepala": (0, 0.5, -0.87)}}
        kibas = 0.08 * np.sin(2 * PI * t)
        for s, k in sisi:
            a = spek["arah"]
            a["bahu" + s] = a["siku" + s] = a["tangan" + s] = (k * 0.14, 1, 0.05)
            a["paha" + s] = (k * 0.07, -1, k * kibas)
            a["lutut" + s] = (k * 0.04, -1, k * kibas - 0.08)
            a["kaki" + s] = (0, -1, -0.1)
        return spek

    def joget(t):
        f = 2 * PI * t
        g = np.sin(f)
        spek = {"pinggul": pl(r.berdiri - 0.05 * H + 0.025 * H * np.cos(2 * f), dx=0.06 * H * g),
                "arah": {"perut": (-0.18 * g, 1, 0.05), "dada": (0.2 * g, 1, 0.03),
                         "leher": (0.05 * g, 1, 0.1), "kepala": (-0.3 * g, 1, 0)}}
        kaki(spek, lebar=1.15, kutub_x=0.45)
        for s, k in sisi:
            a, h = spek["arah"], np.sin(f + (0 if k < 0 else PI))
            a["bahu" + s] = (k, 0.1 + 0.55 * h, 0.25)
            a["siku" + s] = (k * 0.15 - k * 0.5 * max(-h, 0), 0.8 + 0.3 * h, 0.35 * np.cos(f) + 0.3)
        return spek

    def salto(t):
        udara = np.clip((t - 0.2) / 0.6, 0, 1)
        jongkok_k = np.sin(PI * np.clip(t / 0.2, 0, 1)) if t < 0.2 else \
            np.sin(PI * np.clip((t - 0.8) / 0.2, 0, 1)) if t > 0.8 else 0.0
        lipat = np.sin(PI * udara) ** 0.6 if 0 < udara < 1 else 0.0
        y = r.berdiri - 0.17 * H * jongkok_k + 0.75 * H * 4 * udara * (1 - udara)
        spek = {"pinggul": pl(y), "putar": rx(2 * PI * _halus(udara)),
                "arah": {"perut": (0, 1, 0.7 * lipat + 0.3 * jongkok_k),
                         "dada": (0, 1, 0.9 * lipat + 0.35 * jongkok_k)}}
        if lipat < 0.05:
            kaki(spek, lebar=0.9)
            santai(spek)
        else:
            for s, k in sisi:
                a = spek["arah"]
                a["paha" + s] = (k * 0.15, -1 + 1.35 * lipat, lipat)
                a["lutut" + s] = (k * 0.05, -1, -0.45 * lipat)
                a["bahu" + s] = (k * 0.3, -1 + 0.8 * lipat, lipat)
                a["siku" + s] = (-k * 0.2 * lipat, -1 + 0.4 * lipat, 0.5 * lipat + 0.2)
        return spek

    def loncat(t):
        # ancang-ancang -> melompat lurus ke atas -> mendarat -> berdiri lagi
        u = np.clip((t - 0.25) / 0.5, 0, 1)
        di_udara = 0 < u < 1
        tekuk = np.sin(PI / 2 * np.clip(t / 0.25, 0, 1)) if t < 0.25 else \
            np.sin(PI * np.clip((t - 0.75) / 0.25, 0, 1)) * 0.8 if t > 0.75 else 0.0
        y = r.berdiri - 0.22 * H * tekuk + 0.55 * H * 4 * u * (1 - u)
        spek = {"pinggul": pl(y, dz=-0.08 * H * tekuk),
                "arah": {"perut": (0, 1, 0.55 * tekuk), "dada": (0, 1, 0.65 * tekuk),
                         "leher": (0, 1, 0.1), "kepala": (0, 1, -0.1 * tekuk)}}
        a = spek["arah"]
        if di_udara:
            naik = np.sin(PI * u)
            for s, k in sisi:
                a["paha" + s] = (k * 0.14, -1, 0.55 * naik)
                a["lutut" + s] = (k * 0.06, -1, -0.7 * naik)
                a["bahu" + s] = (k * (0.3 + 0.25 * u), -0.2 + 1.2 * naik, 0.2)
                a["siku" + s] = (k * 0.2, -0.3 + 1.3 * naik, 0.25)
        else:
            kaki(spek, lebar=0.95, kutub_x=0.3)
            for s, k in sisi:           # lengan diayun ke belakang saat ancang-ancang
                a["bahu" + s] = (k * 0.3, -1, -1.1 * tekuk)
                a["siku" + s] = (k * 0.18, -1, 0.15 - 0.9 * tekuk)
        return spek

    def tangan(t):
        g = 0.06 * np.sin(2 * PI * t)
        spek = {"pinggul": pl(H * 0.6), "putar": Rotation.from_euler("z", PI).as_matrix(),
                "arah": {"leher": (0, 1, -0.3), "kepala": (0, 0.8, -0.6)}}
        for s, k in sisi:
            a = spek["arah"]
            a["bahu" + s] = a["siku" + s] = (k * 0.13, 1, 0)
            a["tangan" + s] = (k * 0.2, 1, 0.25)
            a["paha" + s] = (k * 0.14, -1, g * k)
            a["lutut" + s] = (k * 0.06, -1, g * k - 0.1)
        return spek

    def lambai(t):
        g = np.sin(4 * PI * t)
        spek = santai(kaki({"pinggul": pl(r.berdiri)}), kecuali="B")
        spek["arah"].update(bahuB=(1, 0.15, 0.15), sikuB=(0.1 + 0.45 * g, 1, 0.2),
                            tanganB=(0.1 + 0.6 * g, 1, 0.2), kepala=(0.12, 1, 0))
        return spek

    def tendang(t):
        k = np.sin(PI * np.clip(t / 0.7, 0, 1)) ** 2
        spek = {"pinggul": pl(r.berdiri - 0.03 * H, dx=-0.04 * H * k),
                "arah": {"perut": (-0.12 * k, 1, -0.3 * k), "dada": (-0.15 * k, 1, -0.3 * k)}}
        kaki(spek, z=(-0.05 * L, 0.05 * L))
        for s, m in sisi:
            a = spek["arah"]
            a["bahu" + s], a["siku" + s] = (m * 0.55, -0.7, 0.3), (-m * 0.3, 0.6, 0.7)
        del spek["ik"]["tungkaiB"]
        spek["diam"] = ("kakiA",)
        spek["arah"]["pahaB"] = (0.12, -1 + 1.2 * k, 0.05 + 1.0 * k)
        spek["arah"]["lututB"] = (0.05, -1 + 1.15 * k, -0.6 * np.sin(PI * k) + 1.0 * k)
        return spek

    def diam(t):
        return napas(t, santai(kaki({"pinggul": pl(r.berdiri + 0.004 * H * np.sin(2 * PI * t))})))

    def interaksi(t):
        k = np.sin(PI * t) ** 2
        spek = santai(kaki({"pinggul": pl(r.berdiri - 0.02 * H * k),
                            "arah": {"dada": (0, 1, 0.16 * k), "kepala": (0.1 * k, 1, 0.1 * k)}}), kecuali="A")
        spek["arah"].update(bahuA=(-0.25, -1 + 0.6 * k, 0.9 * k), sikuA=(-0.05, -1 + 1.15 * k, 0.2 + k),
                            tanganA=(0, -1 + 1.1 * k, 0.2 + k))
        return spek

    def gestur(t):
        g = np.sin(4 * PI * t)
        spek = santai(kaki({"pinggul": pl(r.berdiri)}), kecuali="AB")
        for s, k in sisi:
            spek["arah"]["bahu" + s] = (k * 0.45, -0.8, 0.35)
            spek["arah"]["siku" + s] = (k * (0.45 + 0.3 * g), 0.15 + 0.25 * g * k, 1)
        spek["arah"]["kepala"] = (0.18 * np.sin(2 * PI * t), 1, 0)
        return spek

    def serang(t):
        k = _halus(t / 0.35) - _halus((t - 0.45) / 0.15)        # ancang
        h = np.sin(PI * np.clip((t - 0.45) / 0.4, 0, 1))        # hantam
        spek = tembak_kaki({"pinggul": pl(r.berdiri - 0.07 * H, dz=0.1 * H * h),
                            "arah": {"perut": (0, 1, 0.15 + 0.3 * h), "dada": (0.12 * k, 1, 0.15 + 0.35 * h)}})
        a = spek["arah"]
        a["bahuA"] = _n((-0.6, -0.4, -0.7)) * k + _n((-0.15, 0.05, 1)) * h + _n((-0.4, -0.8, 0.3)) * (1 - k - h)
        a["sikuA"] = _n((-0.3, 0.7, 0.3)) * k + _n((0.05, 0, 1)) * h + _n((-0.1, -0.3, 1)) * (1 - k - h)
        a["tanganA"] = a["sikuA"]
        a["bahuB"], a["sikuB"] = (0.5, -0.7, 0.5), (-0.1, 0.55, 0.8)
        return spek

    def sihir(t):
        k = _halus(t / 0.4) - _halus((t - 0.8) / 0.2)
        g = np.sin(10 * PI * t) * 0.04
        spek = santai(kaki({"pinggul": pl(r.berdiri - 0.03 * H * k), "arah": {"dada": (0, 1, -0.08 * k),
                                                                             "kepala": (0, 1, -0.2 * k)}},
                           lebar=1.15), kecuali="AB")
        for s, m in sisi:
            a = spek["arah"]
            a["bahu" + s] = (m * (0.32 + 0.5 * k), -1 + 1.45 * k, 0.55 * k + g)
            a["siku" + s] = (m * (0.18 + 0.05 * k), -1 + 1.85 * k, 0.18 + 0.45 * k)
        return spek

    def hentak(t):
        k = np.sin(PI * np.clip(t / 0.6, 0, 1))
        h = np.sin(PI * np.clip((t - 0.55) / 0.2, 0, 1))
        spek = {"pinggul": pl(r.berdiri - 0.04 * H - 0.05 * H * h, dx=0.05 * H * k),
                "arah": {"perut": (0.1 * k, 1, 0.1 * h), "dada": (0.1 * k, 1, 0.2 * h)}}
        kaki(spek, lebar=1.25, y=(0.28 * L * k, 0), z=(0.1 * L * k, 0), kutub_x=0.5)
        for s, m in sisi:
            spek["arah"]["bahu" + s] = (m * (0.6 + 0.3 * k), -0.7 + 0.5 * k, 0.15)
            spek["arah"]["siku" + s] = (m * 0.2, -0.4 + 0.8 * k, 0.5)
        return spek

    def berputar(t):
        spek = jalan(3 * t % 1.0)
        spek["putar"] = Rotation.from_euler("y", 2 * PI * _halus(t)).as_matrix()
        return spek

    def panjat(t):
        f = 2 * PI * t
        spek = {"pinggul": pl(r.berdiri + 0.18 * H + 0.03 * H * np.sin(2 * f)),
                "arah": {"perut": (0, 1, 0.12), "kepala": (0, 1, -0.3)}}
        for s, k in sisi:
            h = np.sin(f + (0 if k < 0 else PI))
            a = spek["arah"]
            a["bahu" + s] = (k * 0.4, 0.45 + 0.55 * h, 0.45)
            a["siku" + s] = (-k * 0.1, 0.85 + 0.15 * h, 0.35)
            a["paha" + s] = (k * 0.55, -0.5 + 0.5 * -h, 0.6)
            a["lutut" + s] = (k * 0.05, -1, -0.15)
        return spek

    def ayun(t):
        s_ = np.sin(2 * PI * t)
        putar = Rotation.from_euler("z", 0.5 * s_).as_matrix()
        spek = {"pinggul": pl(0.72 * H, dx=0.22 * H * s_), "putar": putar,
                "arah": {"kepala": (0, 1, 0.1)}}
        for s, k in sisi:
            a = spek["arah"]
            a["bahu" + s] = a["siku" + s] = a["tangan" + s] = (k * 0.16, 1, 0)
            a["paha" + s] = (k * 0.2, -1, 0.45 + 0.3 * s_)
            a["lutut" + s] = (k * 0.05, -1, -0.45)
        return spek

    def gantung(t):
        spek = ayun(0)
        spek["putar"] = Rotation.from_euler("z", 0.08 * np.sin(2 * PI * t)).as_matrix()
        spek["pinggul"] = pl(0.72 * H)
        a = spek["arah"]
        a["bahuB"], a["sikuB"] = (0.3, -1, 0.1), (0.15, -1, 0.3)
        del a["tanganB"]
        return spek

    def raih(t):
        k = np.sin(PI * t) ** 2
        spek = santai(kaki({"pinggul": pl(r.berdiri), "arah": {"dada": (0.14 * k, 1, 0.05 * k),
                                                               "kepala": (-0.1 * k, 1, -0.3 * k)}}), kecuali="A")
        spek["arah"]["bahuA"] = (-0.45, -1 + 2.1 * k, 0.25)
        spek["arah"]["sikuA"] = (-0.15 * (1 - k), -1 + 2.2 * k, 0.15)
        spek["arah"]["tanganA"] = spek["arah"]["sikuA"]
        return spek

    # (nama, detik, jumlah frame, fungsi, cara menapak, properti)
    return tinggi_duduk, [
        ("Idle", 3.0, 24, diam, "tanah", ()),
        ("Interact", 2.4, 30, interaksi, "tanah", ()),
        ("Gesture", 2.4, 36, gestur, "tanah", ()),
        ("Turn", 3.0, 48, berputar, "tanah", ()),
        ("Attack", 1.4, 36, serang, "tanah", ()),
        ("Cast", 2.6, 40, sihir, "tanah", ()),
        ("Stomp", 1.6, 36, hentak, "tanah", ()),
        ("Climb", 1.6, 32, panjat, "bebas", ()),
        ("Swing", 2.0, 32, ayun, "bebas", ()),
        ("Hang", 3.0, 16, gantung, "bebas", ()),
        ("Reach", 2.4, 30, raih, "tanah", ()),
        ("Stand", 3.0, 12, rentang, "tanah", ()),
        ("Sit", 3.0, 12, duduk, "bebas", ("kursi",)),
        ("Walk", 1.3, 32, jalan, "tanah", ()),
        ("Run", 0.75, 24, lambda t: jalan(t, True), "bebas", ()),
        ("Jump", 1.6, 48, loncat, "lompat", ()),
        ("Fly", 2.5, 24, terbang, "bebas", ()),
        ("Sleep", 4.0, 16, tidur, "kasur", ("kasur",)),
        ("Crouch", 3.0, 12, jongkok, "tanah", ()),
        ("Pistol", 2.5, 10, pistol, "tanah", ("pistol",)),
        ("Sniper", 2.5, 10, bidik, "tanah", ("sniper",)),
        ("Hammer", 2.0, 40, godam, "tanah", ("palu",)),
        ("Dance", 1.6, 32, joget, "tanah", ()),
        ("Flip", 1.8, 48, salto, "lompat", ()),
        ("Handstand", 3.0, 16, tangan, "tanah", ()),
        ("Wave", 2.0, 32, lambai, "tanah", ()),
        ("Kick", 1.4, 28, tendang, "tanah", ()),
    ]


# ---------------------------------------------------------------- pembuatan klip
def _quat(m, sebelum=None):
    q = Rotation.from_matrix(m).as_quat()
    if sebelum is not None and q @ sebelum < 0:
        q = -q
    return q


def _rekam(frames):
    """frames: [(G, pos)] -> rotasi lokal tiap sendi dan posisi akar."""
    rot = np.zeros((len(frames), len(SENDI), 4))
    akar = np.zeros((len(frames), 3))
    for i, (G, pos) in enumerate(frames):
        akar[i] = pos["pinggul"]
        for k, j in enumerate(SENDI):
            lokal = G[INDUK[j]].T @ G[j] if j in INDUK else G[j]
            rot[i, k] = _quat(lokal, rot[i - 1, k] if i else None)
    return rot, akar


def _genggam(G, pos, P, s, sumbu):
    """Letakkan properti di telapak tangan, lalu nyatakan relatif terhadap tangan."""
    j = "tangan" + s
    telapak = pos[j] + G[j] @ (P["ujung_" + j] - P[j]) * 0.45
    z = _n(sumbu)
    atas = np.array([0, 1.0, 0]) if abs(z[1]) < 0.95 else np.array([0, 0, -1.0])
    x = _n(np.cross(atas, z))
    M = np.stack([x, np.cross(z, x), z], 1)
    return dict(induk=SENDI.index(j), t=G[j].T @ (telapak - pos[j]), q=_quat(G[j].T @ M))


def buat_klip(r, pilihan=None):
    """Hasil: (daftar klip, daftar properti) siap ditulis ke GLB.

    pilihan: nama gerakan yang dibuat, urut sesuai daftar itu (None = semua).
    """
    H = r.H
    tinggi_duduk, daftar = _daftar(r)
    if pilihan is not None:
        menurut = {d[0]: d for d in daftar}
        daftar = [menurut[n] for n in pilihan if n in menurut]
    tebal_kasur = 0.09 * H
    diam = {j: np.eye(3) for j in SENDI}
    pos_awal = {j: r.P[j] for j in SENDI}
    rot, akar = _rekam([(diam, pos_awal)] * 2)
    klip = [dict(nama="Original", waktu=np.array([0.0, 1.0]), rot=rot, akar=akar, properti=())]
    properti_jadi = {}

    for nama, detik, n, fungsi, tapak, benda in daftar:
        frames, batas = [], []
        for i in range(n + 1):
            G, pos = r.selesaikan(fungsi(i / n))
            if tapak != "bebas":
                y = r.kulit(G, pos)[:, 1]
                geser = -y.min()
                if tapak == "lompat":             # hanya jangan sampai menembus lantai
                    geser = max(geser, 0.0) if 0.2 < i / n < 0.8 else geser
                elif tapak == "kasur":
                    geser += tebal_kasur - 0.01 * H
                pos = {j: p + [0, geser, 0] for j, p in pos.items()}
            frames.append((G, pos))
        rot, akar = _rekam(frames)
        klip.append(dict(nama=nama, waktu=np.linspace(0, detik, n + 1), rot=rot, akar=akar,
                         properti=benda))

        G, pos = frames[0]
        if "kursi" in benda:
            badan = r.kulit(G, pos, penuh=True)
            dekat = (np.abs(badan[:, 0] - pos["pinggul"][0]) < 0.1 * H) & \
                    (badan[:, 1] > tinggi_duduk + 0.1 * H) & (badan[:, 1] < tinggi_duduk + 0.42 * H)
            belakang = float(np.percentile(badan[dekat, 2], 1)) if dekat.any() else -0.12 * H
            lebar = min(max(abs(r.P["pahaB"][0] - r.P["pahaA"][0]) * 1.6 + 0.16 * H, 0.3 * H), 0.55 * H)
            properti_jadi["kursi"] = dict(bagian=properti.kursi(
                H, tinggi_duduk, pos["pinggul"][2], lebar, belakang - 0.03 * H))
        if "kasur" in benda:
            badan = r.kulit(G, pos, penuh=True)
            properti_jadi["kasur"] = dict(bagian=properti.kasur(H, badan.min(0), badan.max(0), tebal_kasur))
        if "pistol" in benda:
            properti_jadi["pistol"] = dict(bagian=properti.pistol(H),
                                           **_genggam(G, pos, r.P, "A", (0, 0, 1)))
        if "sniper" in benda:
            properti_jadi["sniper"] = dict(bagian=properti.sniper(H),
                                           **_genggam(G, pos, r.P, "A", (0.0, 0.0, 1)))
        if "palu" in benda:                        # arah gagang dihitung saat menghantam
            G2, pos2 = frames[int(round(0.66 * n))]
            lengan = G2["sikuA"] @ _n(r.P["tanganA"] - r.P["sikuA"])
            properti_jadi["palu"] = dict(bagian=properti.palu(H),
                                         **_genggam(G2, pos2, r.P, "A", rx(0.35) @ lengan))
    return klip, properti_jadi
