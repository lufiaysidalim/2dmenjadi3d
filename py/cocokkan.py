"""Penyempurnaan berulang: model jadi dipotret dari enam sisi, dicocokkan dengan gambar acuan, lalu diperbaiki.

Tiap putaran mencoba perbaikan kecil satu per satu: menggeser titik model pada satu bidang, menambahkan
selisih warna dari satu sisi, lalu coba-coba menebalkan, menipiskan, atau meregangkan tiap bagian. Sebuah perbaikan hanya dipakai bila KEENAM sisi tidak ada yang turun, rata-ratanya
naik, dan tidak ada bagian gambar (petak 3x3) yang jadi lebih buruk daripada sebelum diperbaiki.
Target putaran ke-k = 90% x 1,01^(k-1).

kemiripan satu sisi = 55% bentuk (IoU garis luar) + 30% warna + 15% kerapatan corak."""

import cv2
import numpy as np
from scipy import ndimage
import optimasi_iteratif

#            sumbu kolom, sumbu baris, sumbu dalam, arah, kolom dibalik, baris dibalik (sama dengan SISI_FOTO)
TAMPAK = {
    "depan": (0, 1, 2, 1, False, True), "belakang": (0, 1, 2, -1, True, True),
    "kiri": (2, 1, 0, 1, True, True), "kanan": (2, 1, 0, -1, False, True),
    "atas": (0, 2, 1, 1, False, False), "bawah": (0, 2, 1, -1, False, True),
}
BIDANG = {"depan": ("depan", "belakang"), "samping": ("kiri", "kanan"), "atas": ("atas", "bawah")}
SKALA = 1.5            # piksel potret per voxel
CUPLIK = 6             # titik cuplik per sisi quad
PETAK_TURUN = 2.0      # penurunan terbesar yang dibiarkan pada satu petak gambar


def target(k):
    return min(99.0, 90.0 * 1.01 ** (k - 1))


def _rapat(img):
    ys, xs = np.nonzero(img[..., 3] > 127)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _sdf(mask):
    m = mask.astype(np.uint8)
    return (cv2.distanceTransform(m, cv2.DIST_L2, 3) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)).astype(np.float32)


class Potret:
    """Kamera ortografis untuk kisi berukuran `ukuran` (voxel)."""

    def __init__(self, ukuran):
        self.ukuran = ukuran

    def piksel(self, P, nama):
        a, b, _, _, balik_a, balik_b = TAMPAK[nama]
        x = P[..., a] * SKALA
        y = P[..., b] * SKALA
        if balik_a:
            x = (self.ukuran[a] - 1) * SKALA - x
        if balik_b:
            y = (self.ukuran[b] - 1) * SKALA - y
        return x, y

    def luas(self, nama):
        a, b = TAMPAK[nama][:2]
        return int(self.ukuran[b] * SKALA) + 1, int(self.ukuran[a] * SKALA) + 1     # (tinggi, lebar)

    def bayang(self, v, q, nama):
        x, y = self.piksel(v, nama)
        titik = np.round(np.stack([x, y], 1) * 4).astype(np.int32)[q]
        m = np.zeros(self.luas(nama), np.uint8)
        for t in titik:
            cv2.fillConvexPoly(m, t, 1, cv2.LINE_8, 2)
        return m > 0

    def cuplikan(self, v, q, k, sumbu):
        """Titik cuplik di permukaan dan urutan jauh-dekatnya pada satu sumbu. Diingat, karena satu bentuk
        difoto dari enam sisi berturut-turut."""
        if getattr(self, "_v", None) is not v:
            s = np.linspace(0.02, 0.98, k, dtype=np.float32)
            u_, v_ = np.meshgrid(s, s)
            w4 = np.stack([(1 - u_) * (1 - v_), u_ * (1 - v_), u_ * v_, (1 - u_) * v_], -1)      # (k, k, 4)
            self._v, self._P = v, np.matmul(w4.reshape(-1, 4), v[q].astype(np.float32)).reshape(-1, 3)
            self._urut = {}
        if sumbu not in self._urut:
            d = self._P[:, sumbu]
            # bilangan bulat 16 bit diurutkan dengan radix sort: jauh lebih cepat daripada pecahan
            self._urut[sumbu] = np.argsort((d * (32000 / max(1.0, float(np.abs(d).max())))).astype(np.int16),
                                           kind="stable")
        return self._P, self._urut[sumbu]

    def foto(self, v, q, warna, nama):
        """Potret berwarna: (mask, gambar, peta kedalaman). warna: (nq, k, k, 3) titik cuplik."""
        _, _, d, arah = TAMPAK[nama][:4]
        P, urut = self.cuplikan(v, q, warna.shape[1], d)
        if arah < 0:
            urut = urut[::-1]
        x, y = self.piksel(P, nama)
        h, w = self.luas(nama)
        xi = np.clip((x + 0.5).astype(np.int32), 0, w - 1)
        yi = np.clip((y + 0.5).astype(np.int32), 0, h - 1)
        letak = np.take(yi * w + xi, urut)                    # yang dekat ditulis belakangan, jadi menang
        if getattr(self, "_warna", None) is not warna:
            rgba = np.zeros((warna.size // 3, 4), np.uint8)
            rgba[:, :3] = warna.reshape(-1, 3)
            self._warna, self._padat = warna, rgba.view(np.uint32).ravel()
        kanvas = np.zeros(h * w, np.uint32)
        kanvas[letak] = np.take(self._padat, urut)
        gambar = kanvas.view(np.uint8).reshape(h, w, 4)[..., :3].copy()
        z = np.full(h * w, -1e9, np.float32)
        z[letak] = np.take(P[:, d], urut) * arah
        z = z.reshape(h, w)
        ada = np.zeros(h * w, np.uint8)
        ada[letak] = 1
        ada = ada.reshape(h, w)
        mask = self.bayang(v, q, nama)
        inti = np.ones((3, 3), np.uint8)
        for _ in range(3):                                   # lubang antar titik cuplik diisi tetangganya
            kosong = mask & (ada == 0)
            if not kosong.any():
                break
            gambar[kosong] = cv2.dilate(gambar, inti)[kosong]
            z[kosong] = cv2.dilate(z, inti)[kosong]
            ada = cv2.dilate(ada, inti)
        return mask, gambar, z


def _kotak(m):
    ys, xs = np.nonzero(m)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def _letak(a, mask):
    """(skala, x, y) yang membuat garis luar acuan `a` paling berimpit dengan `mask` (satu skala, bebas digeser).

    Kotak luar saja tidak cukup: satu ekor atau sayap yang menonjol akan menggeser seluruh badan."""
    kecil = 96.0 / max(mask.shape)
    T = cv2.resize(mask.astype(np.float32), None, fx=kecil, fy=kecil, interpolation=cv2.INTER_AREA)
    A = cv2.resize(a.astype(np.float32), None, fx=kecil, fy=kecil, interpolation=cv2.INTER_AREA)
    x0, y0, x1, y1 = _kotak(mask)
    s0 = float(np.sqrt((x1 - x0) * (y1 - y0) / (a.shape[0] * a.shape[1])))
    tepi = max(T.shape) // 2
    T = np.pad(T, tepi)
    terbaik = (-1.0, s0, (x0 + x1) / 2 - s0 * a.shape[1] / 2, (y0 + y1) / 2 - s0 * a.shape[0] / 2)

    def coba(skala):
        nonlocal terbaik
        w, h = int(round(a.shape[1] * skala * kecil)), int(round(a.shape[0] * skala * kecil))
        if w < 4 or h < 4 or w >= T.shape[1] or h >= T.shape[0]:
            return
        B = cv2.resize(A, (w, h), interpolation=cv2.INTER_LINEAR)
        sama = cv2.matchTemplate(T, B, cv2.TM_CCORR)
        iou = sama / np.maximum(T.sum() + B.sum() - sama, 1e-3)
        _, nilai, _, titik = cv2.minMaxLoc(iou)
        if nilai > terbaik[0]:
            terbaik = (nilai, skala, (titik[0] - tepi) / kecil, (titik[1] - tepi) / kecil)

    for k in np.linspace(-0.3, 0.3, 9):
        coba(s0 * float(np.exp(k)))
    pusat = terbaik[1]
    for k in (-0.05, -0.025, 0.025, 0.05):
        coba(pusat * float(np.exp(k)))
    return terbaik[1:]


def _sejajarkan(acuan, mask, seragam):
    """Gambar acuan (RGBA rapat) ditaruh di bingkai potret model.

    seragam: satu skala untuk lebar dan tinggi (perbandingan yang salah ikut ternilai), di posisi yang paling
    berimpit; selain itu acuan diregangkan ke kotak model, sama seperti saat melukis warna."""
    x0, y0, x1, y1 = _kotak(mask)
    h, w = acuan.shape[:2]
    sx, sy = (x1 - x0) / w, (y1 - y0) / h
    tx, ty = (x0 + x1) / 2 - sx * w / 2, (y0 + y1) / 2 - sy * h / 2
    if seragam:
        sx, tx, ty = _letak(acuan[..., 3] > 127, mask)
        sy = sx
    M = np.float32([[sx, 0, tx], [0, sy, ty]])
    return cv2.warpAffine(acuan, M, (mask.shape[1], mask.shape[0]), flags=cv2.INTER_LINEAR)


def _nilai(acuan, mask, gambar):
    a = _sejajarkan(acuan, mask, True)[..., 3] > 127
    bentuk = (a & mask).sum() / max(1, (a | mask).sum())
    r = _sejajarkan(acuan, mask, False)
    sama = (r[..., 3] > 127) & mask
    if sama.sum() < 20:
        return 55 * bentuk, bentuk, 0.0, 0.0, np.zeros(9)
    lunak = [cv2.cvtColor(cv2.GaussianBlur(g, (0, 0), 2), cv2.COLOR_RGB2LAB).astype(np.float32)
             for g in (r[..., :3], gambar)]
    selisih = lunak[0] - lunak[1]
    selisih[..., 0] *= 100 / 255                             # L pada skala 8 bit
    warna = float(np.clip(1 - np.sqrt((selisih[sama] ** 2).sum(1)).mean() / 50, 0, 1))
    energi = []
    for g in (r[..., :3], gambar):
        abu = cv2.cvtColor(g, cv2.COLOR_RGB2GRAY).astype(np.float32)
        tepi = np.abs(cv2.Sobel(abu, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(abu, cv2.CV_32F, 0, 1))
        energi.append(cv2.GaussianBlur(tepi, (0, 0), 3))
    dalam = cv2.erode(sama.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if not dalam.any():
        dalam = sama
    ea, eb = energi[0][dalam], energi[1][dalam]
    corak = float(np.clip(1 - (np.abs(ea - eb) / (ea + eb + 8)).mean(), 0, 1))
    # per petak 3x3: bagian kecil (kepala, kaki) tidak boleh dikorbankan demi rata-rata seluruh gambar
    salah = a ^ mask
    gabung = a | mask
    jarak = np.where(sama, np.minimum(np.sqrt((selisih ** 2).sum(2)) / 50, 1), 0)
    x0, y0, x1, y1 = _kotak(mask)
    xs, ys = np.linspace(x0, x1, 4).astype(int), np.linspace(y0, y1, 4).astype(int)
    petak = np.full(9, np.nan)
    for j in range(3):
        for i in range(3):
            k = (slice(ys[j], ys[j + 1]), slice(xs[i], xs[i + 1]))
            n = gabung[k].sum()
            if n > 0.03 * gabung.sum():
                petak[3 * j + i] = 100 * (1 - 0.65 * salah[k].sum() / n - 0.35 * jarak[k].sum() / max(1, sama[k].sum()))
    return float(100 * (0.55 * bentuk + 0.30 * warna + 0.15 * corak)), float(bentuk), warna, corak, petak


def ketaatan_acuan(acuan):
    """Seberapa cocok dua gambar acuan yang berseberangan (sebagai cermin): batas wajar untuk satu bentuk."""
    hasil = {}
    for nama, (a, b) in BIDANG.items():
        if a in acuan and b in acuan:
            x, y = acuan[a][..., 3] > 127, acuan[b][..., 3] > 127
            y = y[:, ::-1] if nama != "atas" else y[::-1]
            tepi = max(x.shape) // 4
            x = np.pad(x, tepi)
            sk, tx, ty = _letak(y, x)                        # posisi dan skala paling berimpit
            y = cv2.warpAffine(y.astype(np.uint8) * 255, np.float32([[sk, 0, tx], [0, sk, ty]]),
                               (x.shape[1], x.shape[0]), flags=cv2.INTER_LINEAR) > 127
            hasil[nama] = float((x & y).sum() / max(1, (x | y).sum()))
    return hasil


def _geser(v, q, potret, acuan, nama_bidang, kuat, lindung):
    """Geser verteks pada satu bidang supaya garis luar model mendekati rata-rata kedua acuannya."""
    pasangan = [n for n in BIDANG[nama_bidang] if n in acuan]
    if not pasangan:
        return v
    a, b = TAMPAK[pasangan[0]][:2]
    lebar, tinggi = potret.ukuran[a], potret.ukuran[b]
    m = np.zeros((tinggi, lebar), np.uint8)                  # bidang dalam koordinat voxel
    for t in np.round(v[:, [a, b]] * 4).astype(np.int32)[q]:
        cv2.fillConvexPoly(m, t, 1, cv2.LINE_8, 2)
    if not m.any():
        return v
    kini = _sdf(m > 0)
    mau = 0
    for n in pasangan:
        _, _, _, _, balik_a, balik_b = TAMPAK[n]
        gbr = acuan[n]
        if balik_a:
            gbr = gbr[:, ::-1]
        if balik_b:
            gbr = gbr[::-1]
        mau = mau + _sdf(_sejajarkan(np.ascontiguousarray(gbr), m > 0, True)[..., 3] > 127)
    mau = mau / len(pasangan)
    beda = np.clip(mau - kini, -5, 5)
    gy, gx = np.gradient(cv2.GaussianBlur(kini, (0, 0), 2))
    pj = np.maximum(np.hypot(gx, gy), 1e-3)
    bobot = np.exp(-(kini / 5) ** 2).astype(np.float32)
    bawah = cv2.GaussianBlur(bobot, (0, 0), 3) + 0.05
    medan = [cv2.GaussianBlur((-beda * g / pj * bobot).astype(np.float32), (0, 0), 3) / bawah for g in (gx, gy)]
    di = [v[:, b], v[:, a]]
    baru = v.copy()
    for sumbu, medan_ in zip((a, b), medan):
        baru[:, sumbu] += kuat * lindung * ndimage.map_coordinates(medan_, di, order=1, mode="nearest")
    return baru


def _arah_luar(v, q):
    """Arah keluar di tiap verteks."""
    e = v[q]
    n = np.cross(e[:, 2] - e[:, 0], e[:, 3] - e[:, 1])
    N = np.zeros_like(v)
    for k in range(4):
        np.add.at(N, q[:, k], n)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    if np.median(((v - v.mean(0)) * N).sum(1)) < 0:
        N = -N
    return N


def _contoh_bentuk(v, q, lindung, besar):
    """Percobaan coba-coba: tiap bagian badan ditebalkan atau ditipiskan sedikit, dan tiap sumbu diregangkan.

    Mengembalikan daftar (kunci, fungsi(v) -> v baru). Perubahannya halus (meluruh ke sekitarnya) dan
    kepala tidak ikut."""
    lo, hi = v.min(0), v.max(0)
    R = 0.16 * float((hi - lo).max())
    daftar = []
    for sumbu in range(3):
        for tanda in (1, -1):
            def regang(w, sumbu=sumbu, tanda=tanda, k=besar):
                baru = w.copy()
                baru[:, sumbu] += tanda * 0.025 * k * (w[:, sumbu] - w[:, sumbu].mean()) * lindung
                return baru
            daftar.append((("regang", sumbu, tanda), regang))
    for ix in (0.2, 0.5, 0.8):
        for iy in (0.2, 0.5, 0.8):
            for iz in (0.15, 0.4, 0.65, 0.85):
                pusat = lo + (hi - lo) * np.array([ix, iy, iz])
                jarak2 = ((v - pusat) ** 2).sum(1)
                if jarak2.min() > (0.7 * R) ** 2:                # tidak ada permukaan di situ
                    continue
                for tanda in (1, -1):
                    def gembung(w, pusat=pusat, tanda=tanda, k=besar):
                        bobot = np.exp(-((w - pusat) ** 2).sum(1) / (0.6 * R) ** 2) * lindung
                        return w + _arah_luar(w, q) * (tanda * 1.1 * k * bobot)[:, None]
                    daftar.append((("gembung", ix, iy, iz, tanda), gembung))
    return daftar


class Atlas:
    """Atlas petak per quad seperti yang dibuat satwa._panggang."""

    def __init__(self, atlas, nq):
        T = atlas.shape[0]
        self.kolom = int(np.ceil(np.sqrt(nq)))
        self.s = T // self.kolom
        self.baris = int(np.ceil(nq / self.kolom))
        self.nq = nq
        self._ingat = (None, None)

    def cuplik(self, atlas):
        if getattr(self, "_atlas", None) is atlas:
            return self._cuplik
        a = np.linspace(0.02, 0.98, CUPLIK)
        i = np.clip(np.round(1 + a * (self.s - 2) - 0.5).astype(int), 0, self.s - 1)
        n = np.arange(self.nq)
        ys = (n // self.kolom)[:, None, None] * self.s + i[None, :, None]
        xs = (n % self.kolom)[:, None, None] * self.s + i[None, None, :]
        self._atlas, self._cuplik = atlas, atlas[ys, xs]
        return self._cuplik

    def posisi(self, v, q):
        """Posisi dan arah tiap piksel atlas yang dipakai."""
        if self._ingat[0] is v:
            return self._ingat[1]
        s, kolom = self.s, self.kolom
        a = np.clip((np.arange(s) + 0.5 - 1) / (s - 2), 0, 1).astype(np.float32)
        bu, bv = a[None, :], a[:, None]
        w4 = np.stack([(1 - bu) * (1 - bv), bu * (1 - bv), bu * bv, (1 - bu) * bv], -1)
        P = np.zeros((self.baris * s, kolom * s, 3), np.float32)
        N = np.zeros_like(P)
        e = v[q].astype(np.float32)
        nq_ = np.cross(e[:, 2] - e[:, 0], e[:, 3] - e[:, 1])
        nq_ /= np.maximum(np.linalg.norm(nq_, axis=1, keepdims=True), 1e-6)
        for j in range(self.baris):
            potong = e[j * kolom:(j + 1) * kolom]
            m = len(potong)
            P[j * s:(j + 1) * s, :m * s] = np.einsum("abk,qkc->qabc", w4, potong).transpose(1, 0, 2, 3).reshape(s, m * s, 3)
            N[j * s:(j + 1) * s, :m * s] = np.repeat(nq_[j * kolom:(j + 1) * kolom], s, 0)[None]
        self._ingat = (v, (P, N))
        return P, N


def _warnai(atlas, A, v, q, potret, acuan, pakai, bobot_tampak, kuat, lindung_z):
    """Tambahkan selisih warna (acuan - potret) ke atlas, menurut seberapa tiap titik menghadap sisi itu."""
    P, N = A.posisi(v, q)
    h, w = P.shape[:2]
    jumlah = np.zeros((h, w, 3), np.float32)
    berat = np.zeros((h, w), np.float32)
    cuplik = A.cuplik(atlas)
    for nama in pakai:
        mask, gambar, z = potret.foto(v, q, cuplik, nama)
        r = _sejajarkan(acuan[nama], mask, False)
        dalam = cv2.erode(r[..., 3], np.ones((9, 9), np.uint8))
        alfa = ((dalam > 127) & mask).astype(np.float32)
        selisih = r[..., :3].astype(np.float32) - gambar.astype(np.float32)
        besar = np.sqrt((selisih ** 2).sum(2))
        selisih *= (alfa / (1 + (besar / 70) ** 4))[..., None]
        selisih = cv2.GaussianBlur(selisih, (0, 0), 1.0)
        x, y = potret.piksel(P, nama)
        x, y = x.astype(np.float32), y.astype(np.float32)
        _, _, d, arah = TAMPAK[nama][:4]
        hadap = np.clip(N[..., d] * arah, 0, 1)
        terlihat = P[..., d] * arah > cv2.remap(z, x, y, cv2.INTER_NEAREST) - 2.0
        g = (np.clip((hadap - 0.45) / 0.55, 0, 1) ** 2 * terlihat * bobot_tampak[nama]
             * cv2.remap(alfa, x, y, cv2.INTER_LINEAR)).astype(np.float32)
        jumlah += cv2.remap(selisih, x, y, cv2.INTER_LINEAR) * g[..., None]
        berat += g
    tambah = jumlah / np.maximum(berat, 0.35)[..., None] * kuat
    if lindung_z is not None:                                 # kepala tidak diubah
        tambah *= np.clip((lindung_z - P[..., 2]) / 4, 0, 1)[..., None]
    baru = atlas.copy()
    baru[:h, :w] = np.clip(atlas[:h, :w] + tambah, 0, 255).astype(np.uint8)
    return baru


def berulang(v, q, atlas, foto, ukuran, dominan="seimbang", muka=None, pakai=None,
             maks=12, lapor=lambda teks, persen: None, pilihan=None):
    """v dalam koordinat kisi. Mengembalikan (v, atlas, laporan)."""
    acuan = {n: _rapat(foto[n]) for n in TAMPAK if n in foto}
    pakai = [n for n in acuan if pakai is None or n in pakai]     # sisi yang boleh dipakai mengoreksi
    potret = Potret(ukuran)
    A = Atlas(atlas, len(q))
    utama = BIDANG.get(dominan, ())
    pilihan = pilihan or {}
    dipilih, ragu = set(pilihan.get("acuan_utama") or ()), set(pilihan.get("ragu") or ())
    bobot = {n: (1.0 if not utama or n in utama else 0.6) for n in acuan}
    if dipilih:
        bobot = {n: (1.0 if n in dipilih else 0.6) for n in acuan}
    bobot.update({n: 0.35 for n in ragu if n in bobot})
    pakai = [n for n in pakai if n not in ragu] or pakai                  # tampak ragu tidak mengubah bentuk
    # kepala tidak diubah: angka bisa naik sementara wajahnya justru rusak
    if muka is not None:
        lindung_z = muka["ez"] - 2.2 * muka["a"]
    else:
        lindung_z = float(v[:, 2].min() + 0.74 * np.ptp(v[:, 2]))          # seperempat panjang bagian depan
    lindung = np.clip((lindung_z - v[:, 2]) / 6, 0, 1)

    def satu(v_, atlas_c, n):
        return _nilai(acuan[n], *potret.foto(v_, q, atlas_c, n)[:2])

    def nilai(v_, atlas_):
        c = A.cuplik(atlas_)
        return {n: satu(v_, c, n) for n in acuan}

    awal = kini = nilai(v, atlas)
    # Checkpoint dalam memori: hanya keadaan yang telah lolos pemeriksaan semua acuan.
    checkpoint = {
        "v": v.copy(), "atlas": atlas.copy(),
        "skor": {n: float(x[0]) for n, x in kini.items()},
        "putaran": 0, "jumlah_pembaruan": 0,
    }

    def simpan_checkpoint(v_, atlas_, hasil, putaran):
        checkpoint["v"] = v_.copy()
        checkpoint["atlas"] = atlas_.copy()
        checkpoint["skor"] = {n: float(x[0]) for n, x in hasil.items()}
        checkpoint["putaran"] = int(putaran)
        checkpoint["jumlah_pembaruan"] += 1

    def periksa(v_, atlas_, dulu):
        """Nilai baru bila tidak ada satu sisi pun yang turun, selain itu None (berhenti di sisi pertama yang turun)."""
        c = A.cuplik(atlas_)
        h = {}
        for n in sorted(acuan, key=lambda n: n != dulu):
            x = satu(v_, c, n)
            if x[0] < max(awal[n][0], kini[n][0] - 0.05) or np.any(x[4] < awal[n][4] - PETAK_TURUN):
                return None
            h[n] = x
        return h if sum(h[n][0] - kini[n][0] for n in h) > 0.03 else None

    def rata(h):
        return float(np.mean([h[n][0] for n in h]))

    riwayat = [{n: round(awal[n][0], 1) for n in awal}]
    k, alasan = 0, "batas putaran"
    urut = sorted(BIDANG, key=lambda b: b != dominan)            # bidang acuan utama lebih dulu
    # urutan percobaan: warna dari semua sisi sekaligus (saling mengimbangi), bentuk per bidang, warna per sisi
    langkah = {("warna", "semua"): 0.6}
    langkah.update({("bentuk", b): 0.6 if b == dominan or not utama else 0.4 for b in urut})
    langkah.update({("warna", n): 0.6 for n in sorted(pakai, key=lambda n: n not in utama)})
    besar, contoh_gagal = 1.0, set()
    while k < maks:
        if min(kini[n][0] for n in acuan) >= target(k + 1):
            alasan = "target tercapai"
            break
        k += 1
        lapor(f"Mencocokkan dengan acuan, putaran {k} (target {target(k):.1f}%)...", min(79, 70 + k))
        maju, sebelum = False, sum(x[0] for x in kini.values())
        for (jenis, nama), kuat in list(langkah.items()):
            if kuat < 0.1:                                       # sudah terlalu kecil untuk berarti
                continue
            if jenis == "bentuk":
                v_ = _geser(v, q, potret, {n: acuan[n] for n in pakai}, nama, kuat, lindung)
                # warna disesuaikan dengan bentuk baru, supaya sisi lain tidak ikut turun
                atlas_ = atlas if v_ is v else _warnai(atlas, A, v_, q, potret, acuan, pakai, bobot, 0.6, lindung_z)
                dulu = BIDANG[nama][0]
            else:
                v_ = v
                daftar = pakai if nama == "semua" else [nama]
                atlas_ = _warnai(atlas, A, v, q, potret, acuan, daftar, bobot, kuat, lindung_z)
                dulu = daftar[0]
            h = None if (v_ is v and atlas_ is atlas) else periksa(v_, atlas_, dulu)
            if h is None:
                langkah[(jenis, nama)] = kuat * 0.45             # langkah berikutnya lebih kecil
            else:
                v, atlas, kini, maju = v_, atlas_, h, True
                simpan_checkpoint(v, atlas, kini, k)
        # coba-coba bentuk: satu bagian diubah, difoto dari enam sisi, dipakai hanya bila tidak ada yang turun
        diterima = 0
        for kunci, ubah in _contoh_bentuk(v, q, lindung, besar):
            if kunci in contoh_gagal:
                continue
            v_ = ubah(v)
            h = periksa(v_, atlas, "atas" if "atas" in acuan else next(iter(acuan)))
            if h is None:
                contoh_gagal.add(kunci)
            else:
                v, kini, maju = v_, h, True
                simpan_checkpoint(v, atlas, kini, k)
                diterima += 1
                contoh_gagal.discard((kunci[0],) + kunci[1:-1] + (-kunci[-1],))
        if diterima < 3:                                         # langkah diperkecil, semua dicoba lagi
            besar *= 0.6
            contoh_gagal.clear()
        riwayat.append({n: round(kini[n][0], 1) for n in kini})
        if sum(x[0] for x in kini.values()) - sebelum < 0.5 and (besar < 0.25 or not maju):
            alasan = "tidak bisa naik lagi"
            break
    # Verifikasi ulang keadaan akhir. Jika hasil render ulang menyimpang dari checkpoint
    # atau menunjukkan regresi, pulihkan geometri dan atlas terakhir yang terverifikasi.
    skor_akhir_terverifikasi = nilai(v, atlas)
    audit_final = audit_checkpoint(
        {n: x[0] for n, x in skor_akhir_terverifikasi.items()},
        checkpoint["skor"],
    )
    regresi_akhir = audit_final["regresi"]
    rollback = not audit_final["aman"]
    if rollback:
        v, atlas = checkpoint["v"].copy(), checkpoint["atlas"].copy()
        kini = nilai(v, atlas)
        alasan = "rollback ke checkpoint terverifikasi"
    else:
        kini = skor_akhir_terverifikasi

    bulat = lambda h, i: {n: round(float(h[n][i]) * (1 if i == 0 else 100), 1) for n in h}
    laporan = dict(awal=bulat(awal, 0), akhir=bulat(kini, 0), bentuk=bulat(kini, 1), warna=bulat(kini, 2),
                   corak=bulat(kini, 3), putaran=k, target=round(target(max(1, k)), 1), riwayat=riwayat,
                   alasan=alasan, acuan_cocok={n: round(100 * x, 1) for n, x in ketaatan_acuan(acuan).items()},
                   checkpoint=dict(tersedia=True, putaran=checkpoint["putaran"],
                                   jumlah_pembaruan_terverifikasi=checkpoint["jumlah_pembaruan"],
                                   rollback_dilakukan=rollback,
                                   regresi_terdeteksi=regresi_akhir,
                                   status="dipulihkan" if rollback else "terverifikasi"))
    laporan["evaluasi_enam_tampilan"] = ringkasan_enam_tampilan(laporan, acuan.keys())
    laporan["audit_anti_regresi"] = audit_anti_regresi(laporan, acuan.keys())
    return v, atlas, laporan


def audit_checkpoint(skor_aktual, skor_checkpoint, toleransi=0.05):
    """Temukan regresi saat verifikasi ulang terhadap checkpoint yang telah diterima."""
    regresi = {}
    for nama, skor in skor_checkpoint.items():
        if nama not in skor_aktual:
            regresi[nama] = None
            continue
        delta = float(skor_aktual[nama]) - float(skor)
        if delta < -abs(float(toleransi)):
            regresi[nama] = round(delta, 5)
    return {"aman": not regresi, "regresi": regresi}


def audit_anti_regresi(laporan, tersedia):
    """Audit perubahan skor enam arah dengan pengendali optimasi; tidak menggantikan gate geometri."""
    names = set(tersedia)
    if names != set(optimasi_iteratif.VIEWS):
        return {
            "status": "tidak_dapat_diaudit",
            "alasan": "Audit anti-regresi enam arah membutuhkan enam foto acuan.",
            "jumlah_tampilan": len(names),
        }
    awal = laporan.get("awal", {})
    akhir = laporan.get("akhir", {})
    if set(awal) != names or set(akhir) != names:
        return {
            "status": "data_tidak_lengkap",
            "alasan": "Skor awal atau akhir belum tersedia untuk semua arah.",
            "jumlah_tampilan": len(names),
        }
    hasil = optimasi_iteratif.evaluasi_kandidat(awal, akhir)
    return {
        "status": "lulus" if hasil["diterima"] else "ditolak",
        "diterima": hasil["diterima"],
        "delta_per_tampilan": hasil["delta"],
        "tampilan_regresi": hasil["regresi"],
        "tampilan_meningkat": hasil["peningkatan"],
        "skor_minimum_akhir": hasil["skor_minimum"],
        "skor_rata_rata_akhir": hasil["skor_rata_rata"],
        "alasan": hasil["alasan"],
    }


def ringkasan_enam_tampilan(laporan, tersedia):
    """Laporkan keenam arah secara eksplisit; arah tanpa foto tidak boleh dianggap lulus."""
    tersedia = set(tersedia)
    awal, akhir = laporan.get("awal", {}), laporan.get("akhir", {})
    target_ = float(laporan.get("target", 90.0))
    hasil = {}
    for nama in ("depan", "belakang", "kiri", "kanan", "atas", "bawah"):
        if nama not in tersedia or nama not in akhir:
            hasil[nama] = dict(status="belum_dinilai", skor_awal=None, skor_akhir=None,
                               lolos_target=False)
        else:
            skor = float(akhir[nama])
            hasil[nama] = dict(status="dinilai", skor_awal=awal.get(nama),
                               skor_akhir=skor, lolos_target=skor >= target_)
    dinilai = [x["skor_akhir"] for x in hasil.values() if x["status"] == "dinilai"]
    jumlah = len(dinilai)
    lengkap = jumlah == 6
    lolos = lengkap and all(x["lolos_target"] for x in hasil.values())
    belum_dinilai = [n for n, x in hasil.items() if x["status"] != "dinilai"]
    belum_lolos = [n for n, x in hasil.items() if x["status"] == "dinilai" and not x["lolos_target"]]
    return dict(tampilan=hasil, jumlah_dinilai=jumlah, jumlah_diharapkan=6,
                cakupan_persen=round(100 * jumlah / 6, 1), lengkap=lengkap,
                semua_lolos_target=lolos, target=target_,
                skor_minimum_terukur=None if not dinilai else min(dinilai),
                skor_rata_rata_terukur=None if not dinilai else round(sum(dinilai) / jumlah, 2),
                tampilan_belum_dinilai=belum_dinilai, tampilan_belum_lolos=belum_lolos,
                status=("lulus" if lolos else "data_tidak_lengkap" if not lengkap else "target_belum_tercapai"),
                catatan="Skor hanya berlaku untuk tampilan yang memiliki foto acuan; arah tanpa foto tidak diberi skor.")
