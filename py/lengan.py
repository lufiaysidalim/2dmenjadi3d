"""Lengan dipisahkan dari badan dan pakaian, supaya gerakan lengan tidak menyeret kain.

Lengan dibaca dari foto depan baris demi baris: di bawah ketiak ia berupa batang tersendiri di sisi
luar. Bila tangan menempel pakaian, garis pemisah diteruskan dari baris-baris di atasnya."""
import cv2
import numpy as np
from scipy import ndimage

import rangka


def _rentang(baris):
    """Potongan terisi pada satu baris: [(awal, akhir_eksklusif), ...]."""
    tepi = np.flatnonzero(np.diff(np.r_[0, baris.astype(np.int8), 0]))
    return tepi.reshape(-1, 2).tolist()


TAK_BISA = "tak_bisa"       # lengan tidak bisa dipisahkan: menyatu dengan sayap, atau ada anggota tambahan


def _satu_sisi(m, cx, tanda, y0, tinggi, y_maks):
    """Daerah satu lengan, baris ketiak, baris-baris yang menempel pakaian, apakah ujung jarinya bebas,
    dan baris ujungnya. None bila lengan tidak terpisah dari badan."""
    h, w = m.shape
    lebar_maks = 0.13 * tinggi

    def terluar(y):
        """Batang tipis paling luar di sisi ini, yang tidak menyentuh sumbu badan."""
        r = _rentang(m[y])
        if not r:
            return None
        a, b = r[0] if tanda < 0 else r[-1]
        luar = ((a + b) / 2 - cx) * tanda > 0.1 * tinggi
        return (a, b) if luar and 0.012 * tinggi < b - a < lebar_maks and not a <= cx < b else None

    # ketiak: baris pertama yang diikuti cukup banyak baris dengan batang terpisah
    jendela = max(6, int(0.05 * tinggi))

    def telusuri(ketiak):
        """Ikuti batang lengan dari ketiak ke bawah sampai ujung jari."""
        lengan = np.zeros_like(m)
        lalu, ujung = terluar(ketiak), ketiak
        nempel, beruntun, bebas = [], 0, True
        awal = [terluar(y) for y in range(ketiak, ketiak + jendela)]
        lebar_lengan = float(np.median([r[1] - r[0] for r in awal if r]))
        for y in range(ketiak, min(h, int(y_maks))):
            kena = [(a, b) for a, b in _rentang(m[y]) if a < lalu[1] + 3 and b > lalu[0] - 3
                    and ((a + b) / 2 - cx) * tanda > 0]
            if not kena:
                break
            baru, menyatu = [], False
            for a, b in kena:
                # tangan menempel pakaian: batang mendadak / jauh lebih lebar daripada lengannya
                if b - a > min(1.25 * (lalu[1] - lalu[0]) + 4, 1.9 * lebar_lengan) or a <= cx < b:
                    a, b = (max(a, lalu[0]), min(b, lalu[1]))       # tepinya tidak boleh merembes
                    menyatu = True
                if b > a:
                    lengan[y, a:b] = True
                    baru.append((a, b))
            if not baru:
                break
            beruntun = beruntun + 1 if menyatu else 0
            if menyatu:
                nempel.append(y)
            lalu = (min(a for a, _ in baru), max(b for _, b in baru))
            ujung = y
            if beruntun > 0.08 * tinggi:          # sudah melewati ujung jari, sisanya pakaian / kaki
                bebas = False
                break
        return lengan, ketiak, nempel, bebas, ujung, lebar_lengan

    # ketiak: baris pertama yang diikuti batang terpisah yang cukup panjang (tonjolan sayap / hiasan
    # kostum yang pendek dilewati)
    y = int(y0 + 0.2 * tinggi)
    hasil = None
    while y < int(y0 + 0.55 * tinggi):
        if terluar(y) and sum(terluar(j) is not None for j in range(y, y + jendela)) > 0.8 * jendela:
            coba = telusuri(y)
            if coba[4] - y >= 0.14 * tinggi:
                hasil = coba
                break
            y = max(coba[4], y) + 1
        else:
            y += 1
    if hasil is None:
        return None
    lengan, ketiak, nempel, bebas, ujung, lebar_lengan = hasil
    # ada dua anggota tipis di satu sisi (mis. kostum berkaki banyak): tidak jelas mana lengannya
    ganda = sum(sum(b - a > 0.55 * lebar_lengan and ((a + b) / 2 - cx) * tanda > 0 and not a <= cx < b
                    for a, b in _rentang(m[y])) >= 2 for y in range(ketiak, ujung))
    if ganda > 0.3 * (ujung - ketiak):
        return TAK_BISA
    return lengan, ketiak, nempel, bebas, ujung


def _satu_sisi_menempel(foto, m, cx, tanda, y0, tinggi):
    """Lengan yang menempel badan sepanjang sisinya (tidak ada celah di siluet): garis pisahnya dicari
    pada lipatan / bayangan di foto, pada jarak selebar lengan dari tepi luar."""
    h, w = m.shape
    ketiak, ujung = int(y0 + 0.32 * tinggi), min(h - 1, int(y0 + 0.64 * tinggi))
    tepi = []
    for y in range(ketiak, ujung + 1):                 # tepi luar potongan yang memuat badan
        semua_r = _rentang(m[y])
        r = [(a, b) for a, b in semua_r if a <= cx < b]
        if not r:
            return None
        inti = r[0][0] if tanda < 0 else r[0][1] - 1
        luar = semua_r[0][0] if tanda < 0 else semua_r[-1][1] - 1
        # tangan yang sedikit terpisah ikut dihitung; ekor / benda yang jauh tidak
        tepi.append(luar if abs(luar - inti) <= 0.14 * tinggi else inti)
    tepi = ndimage.median_filter(np.array(tepi), size=15, mode="nearest")
    dekat, jauh = int(0.045 * tinggi), int(0.125 * tinggi)
    if np.any((cx - tepi) * -tanda < jauh + 0.04 * tinggi):
        return None                                    # badan di sini terlalu sempit untuk berlengan
    abu = cv2.GaussianBlur(cv2.cvtColor(foto[..., :3], cv2.COLOR_RGB2GRAY), (0, 0), 1.2).astype(np.float32)
    garis = np.abs(cv2.Sobel(abu, cv2.CV_32F, 1, 0))
    garis = np.clip(garis / max(np.percentile(garis[m], 92), 1.0), 0, 1)
    d = np.arange(dekat, jauh + 1)
    kolom = np.clip(tepi[:, None] - tanda * d[None, :], 0, w - 1)
    baris = np.arange(ketiak, ujung + 1)[:, None]
    lebih = 0.25 * ((d - 0.085 * tinggi) / (0.04 * tinggi)) ** 2       # lebar lengan yang wajar
    biaya = 1 - garis[baris, kolom] + lebih[None, :]
    total, asal = biaya[0].copy(), np.zeros(biaya.shape, np.int32)
    for i in range(1, len(biaya)):
        pilih = np.stack([np.r_[np.inf, total[:-1]] + 0.15, total, np.r_[total[1:], np.inf] + 0.15])
        k = np.argmin(pilih, axis=0)
        asal[i] = np.arange(len(d)) + k - 1
        total = pilih[k, np.arange(len(d))] + biaya[i]
    j = int(np.argmin(total))
    lengan = np.zeros_like(m)
    semua = np.arange(w)
    for i in range(len(biaya) - 1, -1, -1):
        x = kolom[i, j]
        lengan[ketiak + i] = m[ketiak + i] & ((semua - x) * tanda >= 0) & ((semua - x) * tanda <= jauh + 2)
        j = asal[i, j]
    return lengan, ketiak, [], True, ujung


def _buang_celah(foto, m, daftar, sisi, tinggi):
    """Sisa latar yang terjepit di sela jari atau antara tangan dan pakaian (warnanya persis latar)."""
    rgb = foto[..., :3].astype(np.int16)
    luar = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0
    dekat = np.zeros_like(m)
    for daerah, (_, ketiak, _, _, ujung) in zip(daftar, sisi):
        a, b = int(ketiak + 0.55 * (ujung - ketiak)), int(ujung + 0.02 * tinggi)
        k = int(0.04 * tinggi) | 1
        dekat[a:b] |= cv2.dilate(daerah.astype(np.uint8), np.ones((3, k), np.uint8))[a:b] > 0
    baris = np.flatnonzero(dekat.any(1))
    if not len(baris):
        return np.zeros_like(m)
    contoh = rgb[baris][luar[baris]]
    if len(contoh) < 50:
        return np.zeros_like(m)
    latar = np.median(contoh, axis=0)
    return dekat & m & (np.abs(rgb - latar).max(2) < 10)


def pisahkan(foto, titik):
    """foto: foto depan RGBA yang sudah dirapatkan.
    Hasil: (mask_badan, [lengan_kiri_gambar, lengan_kanan], sendi_lengan); None bila kedua lengan
    tidak bisa dipisahkan dengan jelas; TAK_BISA bila lengan menggantung tanpa batas yang bisa dipotong
    (sayap) atau ada anggota tambahan. sendi_lengan memakai satuan titik (0..1), A = kiri gambar."""
    m = foto[..., 3] > 127
    h, w = m.shape
    ys, xs = np.nonzero(m)
    y0, tinggi = int(ys.min()), int(ys.max() - ys.min() + 1)
    cx = float(np.median(xs[(ys > y0 + 0.2 * tinggi) & (ys < y0 + 0.45 * tinggi)]))
    bahu_y = int(np.clip(np.mean([titik["bahuA"][1], titik["bahuB"][1]]) * h - 0.015 * tinggi,
                         y0 + 0.14 * tinggi, y0 + 0.3 * tinggi))
    sisi = [_satu_sisi(m, cx, tanda, y0, tinggi, y0 + 0.8 * tinggi) for tanda in (-1, 1)]
    if TAK_BISA in sisi:
        return TAK_BISA
    if None in sisi:
        # hanya untuk lengan yang menggantung; pose T (bahu sangat lebar) sudah ditangani rangka
        lebar_bahu = max(int(m[y].sum()) for y in range(int(y0 + 0.2 * tinggi), int(y0 + 0.35 * tinggi)))
        if lebar_bahu > 0.6 * tinggi:
            return None
        sisi = [_satu_sisi_menempel(foto, m, cx, tanda, y0, tinggi) if s is None else s
                for s, tanda in zip(sisi, (-1, 1))]
        if None in sisi:          # menggantung tetapi tak ada batasnya (kostum bersayap): jangan digerakkan
            return TAK_BISA
    # tangan yang menempel dipotong sepanjang tangan yang bebas (atau perkiraan proporsi tubuh)
    bebas = [s[4] for s in sisi if s[3]]
    batas = (max(bebas) + 0.02 * tinggi) if bebas else y0 + 0.66 * tinggi
    for k, tanda in enumerate((-1, 1)):
        if not sisi[k][3]:
            sisi[k] = _satu_sisi(m, cx, tanda, y0, tinggi, batas)
            if sisi[k] is None or sisi[k] == TAK_BISA:
                return sisi[k]

    badan, daftar, sendi = m.copy(), [], {}
    for (lengan, ketiak, nempel, _, ujung), tanda, huruf in zip(sisi, (-1, 1), "AB"):
        a, b = np.flatnonzero(lengan[ketiak])[[0, -1]]
        dalam = b if tanda < 0 else a                  # tepi dalam lengan di ketiak
        lebar = b - a + 1
        kolom = np.arange(w)
        for y in range(bahu_y, ketiak):                # di atas ketiak: potong miring ke arah bahu
            t = (ketiak - y) / max(ketiak - bahu_y, 1)
            garis = dalam - tanda * 0.3 * lebar * t
            lengan[y] = m[y] & ((kolom - garis) * tanda >= 0)
        badan &= ~lengan
        daftar.append(lengan)

        def tengah(y):
            isi = np.flatnonzero(lengan[int(y)])
            return float(np.median(isi)) if len(isi) else float((a + b) / 2)

        atas = bahu_y + 0.5 * (ketiak - bahu_y)
        for nama, bagian_ in (("bahu", 0.0), ("siku", 0.43), ("tangan", 0.76), ("ujung_tangan", 0.98)):
            y = atas + bagian_ * (ujung - atas)
            x = tengah(max(y, ketiak)) - (tanda * 0.15 * lebar if nama == "bahu" else 0)
            sendi[nama + huruf] = (x / w, y / h)

    # pakaian yang tertutup tangan yang menempel dipulihkan menurut sisi badan seberangnya
    cermin = np.zeros_like(badan)
    x_asal = np.clip(np.round(2 * cx - np.arange(w)).astype(int), 0, w - 1)
    cermin[:] = badan[:, x_asal]
    for (lengan, _, nempel, _, _), daerah in zip(sisi, daftar):
        if nempel:
            baris = np.zeros_like(badan)
            baris[min(nempel) - 2:max(nempel) + 3] = True
            badan |= daerah & cermin & baris
    # pangkal lengan tumpang tindih sedikit dengan badan supaya sambungan bahu tidak berlubang
    for daerah, (_, ketiak, _, _, _) in zip(daftar, sisi):
        pangkal = np.zeros_like(m)
        pangkal[bahu_y:ketiak] = True
        lebar = int(daerah[ketiak].sum())
        inti = np.ones((3, max(3, lebar // 2)), np.uint8)
        badan |= daerah & pangkal & cv2.dilate(badan.astype(np.uint8), inti).astype(bool)

    celah = _buang_celah(foto, m, daftar, sisi, tinggi)
    badan &= ~celah
    daftar = [a & ~celah for a in daftar]

    n, label, st, _ = cv2.connectedComponentsWithStats(badan.astype(np.uint8))
    if n < 2:
        return None
    badan = label == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    if badan[int(y0 + 0.93 * tinggi):].sum() < 0.6 * (m[int(y0 + 0.93 * tinggi):]).sum():
        return None                                    # kaki ikut terpotong: pemisahan tidak sah
    return badan, daftar, sendi


def bobot(xy, titik_px, sisi):
    """Bobot kulit verteks sebuah lengan: hanya bahu - siku - tangan, pangkalnya menyatu ke dada.
    xy: (n, 2) koordinat peta. Hasil: (n, jumlah_sendi)."""
    nama = [f"bahu{sisi}", f"siku{sisi}", f"tangan{sisi}", f"ujung_tangan{sisi}"]
    p = np.array([titik_px[n] for n in nama], float)
    ruas = np.diff(p, axis=0)
    panjang = np.maximum(np.linalg.norm(ruas, axis=1), 1e-6)
    awal = np.r_[0, np.cumsum(panjang)]
    jarak, posisi = [], []
    for k in range(3):
        t = np.clip((xy - p[k]) @ ruas[k] / panjang[k] ** 2, 0, 1)
        jarak.append(np.linalg.norm(xy - p[k] - t[:, None] * ruas[k], axis=1))
        posisi.append(awal[k] + t * panjang[k])
    k = np.argmin(jarak, axis=0)
    s = np.array(posisi)[k, np.arange(len(xy))]              # panjang menyusuri lengan dari bahu
    halus = 0.1 * awal[-1]
    naik = lambda batas: np.clip((s - batas) / (2 * halus) + 0.5, 0, 1)
    ke_siku, ke_tangan = naik(awal[1]), naik(awal[2])
    w = np.zeros((len(xy), len(rangka.SENDI)))
    w[:, rangka.SENDI.index(nama[0])] = 1 - ke_siku
    w[:, rangka.SENDI.index(nama[1])] = ke_siku * (1 - ke_tangan)
    w[:, rangka.SENDI.index(nama[2])] = ke_siku * ke_tangan
    ikut = np.clip(s / (0.13 * awal[-1]), 0, 1)                # pangkal tetap ikut dada
    w *= ikut[:, None]
    w[:, rangka.SENDI.index("dada")] = 1 - ikut
    return w


def sayap(foto):
    """Sayap lebar di kedua sisi: (daerah badan, daerah sayap, sumbu x, tinggi px), atau None.

    Dibedakan dari lengan pose T: selaput sayap tinggi di bagian luar, lengan hanya pipih."""
    m = foto[..., 3] > 127
    ys, xs = np.nonzero(m)
    if not len(ys):
        return None
    y0, H = int(ys.min()), int(ys.max() - ys.min() + 1)
    pita = (ys > y0 + 0.05 * H) & (ys < y0 + 0.3 * H)
    cx = float(np.median(xs[pita]))
    x = np.arange(m.shape[1])
    for tanda in (-1, 1):
        luar = m[:, (x - cx) * tanda > 0.33 * H]
        isi = luar.sum(axis=0)
        isi = isi[isi > 0]
        if len(isi) < 0.07 * H or np.median(isi) < 0.2 * H:
            return None
    baris = np.arange(m.shape[0])[:, None]
    atas_pinggang = baris < y0 + 0.72 * H
    badan = m & ((np.abs(x - cx)[None, :] <= 0.23 * H) | ~atas_pinggang)
    n, label, st, _ = cv2.connectedComponentsWithStats(badan.astype(np.uint8))
    if n < 2:
        return None
    badan = label == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    selaput = m & (np.abs(x - cx)[None, :] > 0.12 * H) & atas_pinggang       # masuk ke balik badan: tanpa celah
    n, label, st, _ = cv2.connectedComponentsWithStats(selaput.astype(np.uint8))
    selaput = np.isin(label, 1 + np.flatnonzero(st[1:, cv2.CC_STAT_AREA] > 0.01 * H * H))
    if not selaput.any():
        return None
    return badan, selaput, cx, H
