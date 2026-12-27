"""Menyesuaikan bentuk Astra dengan panduan proporsi (data/proporsi_astra.json).

Disesuaikan setelah model selesai dibentuk dan diwarnai, supaya warna dan potongan tetap cocok dengan foto:
hanya letak dan ukuran bagian yang diubah, jumlah muka dan bobot tulang tetap."""
import json
import os

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import rangka


def muat():
    di_sini = os.path.dirname(os.path.abspath(__file__))
    for jalur in ("proporsi_astra.json", os.path.join(di_sini, "..", "data", "proporsi_astra.json")):
        if os.path.exists(jalur):
            with open(jalur, encoding="utf-8") as f:
                return json.load(f)
    return None


def _koma(x):
    return f"{x:.2f}".replace(".", ",")


# ---------------------------------------------------------------- manusia / humanoid
def manusia(b, jenis_id=None, acuan=None):
    """Ubah b (hasil astra.bentuk) di tempat. Hasil: keterangan proporsi, atau None.
    acuan: karakter database yang dipilih; jumlah kepalanya menggantikan panduan umum."""
    data = muat()
    if data is None:
        return None
    P = {n: np.array(a, float) for n, a in b["P"].items()}
    v0, kunci, w = np.array(b["v"], float), b["kunci"], np.asarray(b["bobot"])
    v = v0.copy()
    atas, dagu = P["kepala_atas"][1], P["kepala"][1]
    T, kepala = float(atas), float(atas - dagu)

    pilih = data["jenis"].get(jenis_id)
    if pilih not in data["manusia"]:
        # kepala besar pada badan manusia biasa: proporsi anak
        besar = kepala / T >= 1.1 / data["manusia"]["dewasa"]["kepala_total"]
        pilih = "anak" if besar and not b.get("makhluk") and not b.get("mata_besar") else "dewasa"
    t = data["manusia"][pilih]
    if acuan and acuan.get("kepala_total"):
        pilih, n = "acuan", float(acuan["kepala_total"])
        t = dict(data["manusia"]["dewasa"])
        kali = (n - 1) / (t["kepala_total"] - 1)          # badan, lengan, dan lebar ikut mengecil bersama
        for k in ("leher", "torso", "panggul", "kaki", "paha", "betis", "lengan_atas", "lengan_bawah", "tangan",
                  "bahu", "pinggul"):
            t[k] *= kali
        t.update(kepala_total=n, nama=f"acuan {acuan['kode']}, {_koma(n)} kepala")
    baku = T / t["kepala_total"]
    varian = kepala > baku * (1 + data["toleransi"])       # kepala sengaja besar (alien, kartun): dipertahankan
    h = kepala if varian else baku
    badan = t["leher"] + t["torso"] + t["panggul"] + t["kaki"]
    u = (T - h) / badan                                    # satu "kepala" untuk badan

    dagu_b = T - h
    bahu_b = dagu_b - (t["leher"] + 0.1) * u
    perut_b = dagu_b - (t["leher"] + t["torso"]) * u
    selangkang_b = perut_b - t["panggul"] * u
    mata_kaki = P["kakiA"][1]
    lutut_b = mata_kaki + (selangkang_b - mata_kaki) * t["betis"] / (t["paha"] + t["betis"])
    lama = [0.0, mata_kaki, P["lututA"][1], P["pahaA"][1], P["perut"][1], P["bahuA"][1], dagu, atas, atas + T]
    baru = [0.0, mata_kaki, lutut_b, selangkang_b, perut_b, bahu_b, dagu_b, dagu_b + h, dagu_b + h + T]
    if not np.all(np.diff(lama) > 0) or not np.all(np.diff(baru) > 0):
        return None
    naik = lambda y: np.interp(y, lama, baru, left=None)
    v[:, 1] = np.where(v0[:, 1] < 0, v0[:, 1], naik(v0[:, 1]))

    idx = {n: rangka.SENDI.index(n) for n in rangka.SENDI}
    jenis = np.empty(len(v), object)                       # jenis bagian tiap verteks
    for muka, kn in zip(b["q"], kunci):
        for i in muka:
            jenis[i] = kn[0] if isinstance(kn, tuple) else kn
    lebih = 1.25 if b.get("makhluk") else 1.0              # badan kekar boleh lebih lebar

    # lebar bahu dan panggul
    bola_bahu = v0[jenis == "sendi_bahu"]
    r_bahu = float(np.ptp(bola_bahu[:, 1]) / 2) if len(bola_bahu) else 0.04 * T
    x_bahu = abs(P["bahuA"][0])
    f_bahu = 1.0
    if not b.get("pegang"):
        sasaran = max(t["bahu"] * u / 2 * lebih - r_bahu, 0.6 * x_bahu)
        f_bahu = float(np.clip(sasaran / x_bahu, 0.75, 1.3))
    torso = (jenis == "badan")
    dekat = torso & (np.abs(v0[:, 1] - P["pahaA"][1]) < 0.06 * T)
    setengah = float(np.abs(v0[dekat, 0]).max()) if dekat.any() else 0.0
    f_pinggul = float(np.clip(t["pinggul"] * u / 2 * lebih / setengah, 0.85, 1.25)) if setengah else 1.0
    ikut = np.isin(jenis, ["badan", "rok", "tabard", "sabuk", "jubah", "tudung"]) & (w[:, idx["kepala"]] < 0.5)
    fx = np.interp(v0[:, 1], [P["pahaA"][1], P["perut"][1], P["bahuA"][1], dagu], [f_pinggul, 1.0, f_bahu, 1.0])
    v[ikut, 0] = v0[ikut, 0] * fx[ikut]

    # kepala: diskalakan utuh supaya bentuk wajah tidak gepeng
    skala = h / kepala
    kp = w[:, idx["kepala"]] > 0.5
    v[kp, 0], v[kp, 2] = v0[kp, 0] * skala, v0[kp, 2] * skala
    v[kp, 1] = dagu_b + (v0[kp, 1] - dagu) * skala

    Q = {n: np.array([a[0], float(naik(a[1])), a[2]]) for n, a in P.items()}
    for n in ("kepala", "kepala_atas"):
        if n in Q:
            Q[n][1] = dagu_b + (P[n][1] - dagu) * skala

    # kaki: digeser mengikuti panggul; bola sendi tetap bulat
    for s, tanda in (("A", -1), ("B", 1)):
        for n in ("paha", "lutut", "kaki"):
            Q[n + s][0] = P[n + s][0] * f_pinggul
        kena = w[:, [idx["paha" + s], idx["lutut" + s], idx["kaki" + s]]].sum(1) > 0.5
        kena &= ~np.isin(jenis, ["rok", "tabard", "badan"])
        v[kena, 0] = v0[kena, 0] + (Q["paha" + s][0] - P["paha" + s][0])
        for sendi, nama in ((f"lutut{s}", "sendi_lutut"), (f"kaki{s}", "sendi_kaki")):
            bulat = (jenis == nama) & (np.sign(v0[:, 0]) == tanda)
            v[bulat] = v0[bulat] + (Q[sendi] - P[sendi])

    # lengan: panjang tiap ruas sesuai panduan (tidak diubah bila sedang memegang senjata)
    if not b.get("pegang"):
        panjang = dict(bahu=t["lengan_atas"] * u, siku=t["lengan_bawah"] * u, tangan=t["tangan"] * u)
        rantai = ("bahu", "siku", "tangan", "ujung_tangan")
        for s, tanda in (("A", -1), ("B", 1)):
            awal = np.array([P["bahu" + s][0] * f_bahu, float(naik(P["bahu" + s][1])), P["bahu" + s][2]])
            Q["bahu" + s] = awal
            for a, c in zip(rantai[:-1], rantai[1:]):
                p0, p1 = P[a + s], P[c + s]
                L = float(np.linalg.norm(p1 - p0))
                arah = (p1 - p0) / max(L, 1e-6)
                Q[c + s] = Q[a + s] + arah * panjang[a]
                ruas = (w[:, idx[a + s]] > 0.5) & ~np.char.startswith(jenis.astype(str), "sendi_")
                rel = v0[ruas] - p0
                sepanjang = rel @ arah
                v[ruas] = Q[a + s] + rel + np.outer(sepanjang * (panjang[a] / max(L, 1e-6) - 1), arah)
                bulat = (w[:, idx[a + s]] > 0.5) & np.char.startswith(jenis.astype(str), "sendi_")
                v[bulat] = v0[bulat] + (Q[a + s] - p0)

    b["v"], b["P"] = v, {n: tuple(a) for n, a in Q.items()}
    tinggi = dagu_b + h
    ket = f"Proporsi mengikuti panduan Astra: {t['nama']} (hasil {_koma(tinggi / h)} kepala"
    ket += "; kepala besar sesuai foto dipertahankan sebagai varian)." if varian else ")."
    b["proporsi"] = dict(template=pilih, varian=bool(varian), kepala_total=round(float(tinggi / h), 2),
                         bahu=round(float(2 * (abs(Q["bahuA"][0]) + r_bahu) / h), 2),
                         kaki=round(float(Q["pahaA"][1] / h), 2), keterangan=ket)
    return b["proporsi"]


# ---------------------------------------------------------------- hewan
def ukur_hewan(b):
    """Rasio terhadap panjang badan L: kepala, tinggi kaki, ekor, lebar."""
    v, kunci = np.asarray(b["v"], float), np.array([str(k) for k in b["kunci"]])
    ambil = lambda *n: np.unique(b["q"][np.isin(kunci, n)]) if np.isin(kunci, n).any() else np.zeros(0, int)
    badan, kepala, ekor = ambil("badan", "tempurung"), ambil("kepala"), ambil("ekor")
    if not len(badan) or not len(kepala):
        return None
    lo, hi = v[badan].min(0), v[badan].max(0)
    L = float(hi[2] - lo[2])
    if L <= 0:
        return None
    hasil = dict(L=L, kepala=float(np.ptp(v[kepala], axis=0)[1]) / L, lebar=float(hi[0] - lo[0]) / L)
    tengah = np.abs(v[badan, 2] - (lo[2] + hi[2]) / 2) < 0.2 * L
    hasil["kaki"] = float(v[badan][tengah, 1].min() - v[:, 1].min()) / L
    if len(ekor):
        akar = np.array([0.0, (lo[1] + hi[1]) / 2, lo[2]])
        hasil["ekor"] = float(np.linalg.norm(v[ekor] - akar, axis=1).max()) / L
    return hasil


def _bola_sendi(q, kunci, n):
    """Daftar verteks tiap bola sendi (bagian yang tersambung dan berkunci sendi_)."""
    muka = q[np.char.startswith(kunci, "sendi_")]
    if not len(muka):
        return []
    baris, kolom = muka.ravel(), np.roll(muka, -1, axis=1).ravel()
    _, label = connected_components(coo_matrix((np.ones(len(baris)), (baris, kolom)), shape=(n, n)), directed=False)
    pakai = np.unique(muka)
    return [pakai[label[pakai] == k] for k in np.unique(label[pakai])]


def hewan(b, keluarga, jenis_id=None, acuan=None):
    """Tarik rasio yang di luar rentang panduan kembali ke tepi rentang (dengan toleransi)."""
    data = muat()
    if data is None:
        return None
    kelompok = (acuan or {}).get("proporsi") or data["jenis"].get(jenis_id)
    if kelompok not in data["hewan"]:
        kelompok = data["rangka"].get("primata" if keluarga == "primata" else b["rangka"])
    if kelompok is None:
        return None
    r, ukur = data["hewan"][kelompok], ukur_hewan(b)
    if ukur is None:
        return None
    tol, L = data["toleransi"], ukur["L"]
    faktor = {}
    for n in ("kepala", "kaki", "lebar", "ekor"):
        if n in r and ukur.get(n, 0) > 1e-3:
            sasaran = float(np.clip(ukur[n], r[n][0] * (1 - tol), r[n][1] * (1 + tol)))
            faktor[n] = float(np.clip(sasaran / ukur[n], 0.6, 2.2 if n == "kaki" else 1.6))
    v, pos, ujung = (np.array(b[n], float) for n in ("v", "pos", "ujung"))
    lantai = v[:, 1].min()
    kunci = np.array([str(k) for k in b["kunci"]])
    badan = np.unique(b["q"][np.isin(kunci, ["badan", "tempurung"])])
    tengah_z = float(v[badan, 2].min() + v[badan, 2].max()) / 2
    dasar = float(v[badan][np.abs(v[badan, 2] - tengah_z) < 0.2 * L, 1].min())     # perut, sama dengan yang diukur

    # lebar badan
    f = faktor.get("lebar", 1.0)
    for a in (v, pos, ujung):
        a[:, 0] *= f
    # tinggi kaki: bagian di bawah perut diregang, sisanya ikut naik atau turun
    f = faktor.get("kaki", 1.0)
    tinggi = dasar - lantai
    tapak = np.unique(b["q"][kunci == "telapak"])
    h0 = min(float(v[tapak, 1].max() - lantai) if len(tapak) else 0.0, 0.6 * tinggi)     # telapak tidak diregang

    angkat = max(tinggi * f, h0 + 0.01) - tinggi

    def regang(y):                                         # kaki: di antara telapak dan perut
        y = np.asarray(y, float) - lantai
        baru = np.interp(y, [0.0, h0 + 1e-9, tinggi], [0.0, h0 + 1e-9, tinggi + angkat])
        return lantai + np.where(y < 0, y, np.where(y < tinggi, baru, y + angkat))

    perut = lantai + tinggi                                # dada yang jauh di bawah perut tampak runcing: landaikan
    rendah = badan[v[badan, 1] < perut]                    # badan = daftar indeks verteks
    v[rendah, 1] = perut - (perut - v[rendah, 1]) * 0.4

    if abs(f - 1) > 1e-3:
        kaki = np.zeros(len(v), bool)
        kaki[np.unique(b["q"][np.isin(kunci, ["kaki", "telapak", "sendi_kaki"])])] = True
        bulat = _bola_sendi(b["q"], kunci, len(v))
        awal = v.copy()
        v[kaki, 1] = regang(v[kaki, 1])
        v[~kaki, 1] += angkat                              # badan dan yang lain hanya ikut naik, tidak diregang
        for i in bulat:                                    # bola sendi tetap bulat: hanya pusatnya yang pindah
            c = awal[i].mean(0)
            v[i] = awal[i] + [0, float(regang(c[1]) - c[1]), 0]
        for a in (pos, ujung):
            a[:, 1] = regang(a[:, 1])
    # kepala dan ekor: diskalakan dari pangkalnya
    bobot_idx, bobot = np.asarray(b["idx"]), np.asarray(b["bobot"])
    utama = bobot_idx[np.arange(len(v)), bobot.argmax(1)]
    nama = list(b["nama"])
    for n, kunci_n in (("kepala", "kepala"), ("ekor", "ekor")):
        f = faktor.get(n, 1.0)
        muka = kunci == kunci_n
        if abs(f - 1) < 1e-3 or not muka.any():
            continue
        inti = np.unique(b["q"][muka])
        sendi = set(utama[inti].tolist())
        if n == "kepala":                                  # semua yang ikut sendi kepala (mata, telinga, moncong)
            kena = np.isin(utama, list(sendi))
            pusat = v[inti].mean(0)
            poros = np.array([pusat[0], pusat[1], v[inti, 2].min() + 0.25 * np.ptp(v[inti, 2])])
        else:
            kena = np.isin(utama, list(sendi))
            akar = v[inti][np.argmin(np.linalg.norm(v[inti] - [0, v[badan, 1].mean(), tengah_z], axis=1))]
            poros = akar
        v[kena] = poros + (v[kena] - poros) * f
        for j in sendi:
            pos[j] = poros + (pos[j] - poros) * f
            ujung[j] = poros + (ujung[j] - poros) * f
    turun = v[:, 1].min()
    for a in (v, pos, ujung):
        a[:, 1] -= turun
    b.update(v=v, pos=pos, ujung=ujung)
    ubah = [n for n, f_ in faktor.items() if abs(f_ - 1) > 0.02]
    ket = f"Proporsi mengikuti panduan Astra ({kelompok.replace('_', ' ')}): "
    ket += ("disesuaikan " + ", ".join({"kaki": "tinggi kaki", "lebar": "lebar badan"}.get(n, n) for n in ubah) + "."
            if ubah else "sudah dalam rentang.")
    b["proporsi"] = dict(template=kelompok, faktor={n: round(x, 2) for n, x in faktor.items()}, keterangan=ket)
    return b["proporsi"]
