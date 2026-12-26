"""Hewan berkaki empat yang berdiri, dibentuk per bagian tubuh.

Irisan siluet membuat hewan menggembung dan kaki kiri-kanan menyatu. Di sini tiap bagian dibuat sendiri lalu
disambung: torso dan leher, kepala, moncong, telinga, empat kaki, dan ekor.
  - foto samping  : profil punggung, perut, wajah, bentuk tiap kaki dan ekor
  - foto depan    : lebar dada, jarak dan tebal kaki, garis luar kepala dan telinga
Koordinat: x = kiri hewan, y = tinggi (0 = tanah), z = panjang (depan = besar).
"""
import cv2
import numpy as np
from scipy import ndimage


def _deret(baris):
    return np.flatnonzero(np.diff(np.r_[0, baris.astype(np.int8), 0])).reshape(-1, 2)


def _gabung_halus(a, b, k):
    """Gabungan dua volume dengan sambungan membulat (positif = di dalam)."""
    h = np.maximum(k - np.abs(a - b), 0)
    return np.maximum(a, b) + h * h / (4 * k)


def _lingkar(u, v, p):
    return (np.abs(u) ** p + np.abs(v) ** p) ** (1 / p)


def _bagian_samping(sm):
    """Pisahkan siluet samping menjadi inti (badan+kepala), kaki depan, kaki belakang, dan ekor."""
    ny, nz = sm.shape
    dasar = np.where(sm.any(0), sm.argmax(0), ny).astype(float)
    tengah_ = dasar[int(0.25 * nz):int(0.75 * nz)]
    kolong = tengah_[(tengah_ > 0.09 * ny) & (tengah_ < 0.65 * ny)]
    if len(kolong) < 0.08 * nz:
        return None
    perut = int(round(min(np.percentile(kolong, 60), 0.6 * ny)))
    if perut < 0.14 * ny:
        return None                                        # duduk atau meringkuk
    atas = sm.copy()
    atas[:perut] = False
    d = max(5, int(0.2 * ny)) | 1
    bulat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
    inti = cv2.morphologyEx(np.pad(atas.astype(np.uint8), d), cv2.MORPH_OPEN, bulat)[d:-d, d:-d] > 0
    n, label = cv2.connectedComponents(inti.astype(np.uint8))
    if n <= 1:
        return None
    inti = label == 1 + int(np.argmax(np.bincount(label.ravel())[1:]))
    z_inti = np.flatnonzero(inti.any(0))
    tengah = (z_inti[0] + z_inti[-1]) / 2
    depan, belakang, ekor = np.zeros_like(sm), np.zeros_like(sm), np.zeros_like(sm)

    bawah = sm.copy()
    bawah[perut:] = False
    n, label, st, pusat = cv2.connectedComponentsWithStats(bawah.astype(np.uint8), connectivity=8)
    for c in range(1, n):
        if st[c][4] >= 0.002 * sm.sum() and st[c][1] <= 0.09 * ny:      # menyentuh tanah: kaki
            (depan if pusat[c][0] > tengah else belakang)[label == c] = True
    if not depan.any() or not belakang.any():
        return None
    sisa = sm & ~inti & ~depan & ~belakang
    n, label, st, pusat = cv2.connectedComponentsWithStats(sisa.astype(np.uint8), connectivity=8)
    for c in range(1, n):
        if pusat[c][0] < z_inti[0] + 0.16 * len(z_inti) and st[c][4] > 0.008 * sm.sum():
            ekor |= label == c
    return inti, depan, belakang, ekor


def _rapikan(depan):
    """Buang sisa latar di sekeliling kepala pada foto depan (tepi abu-abu membuat telinga tumpul)."""
    h = int(0.5 * depan.shape[0])
    a = (depan[:h, :, 3] > 127).astype(np.uint8)
    if a.sum() < 100 or (a == 0).sum() < 100:
        return depan
    t = max(3, int(0.035 * depan.shape[1])) | 1
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (t, t))
    m = np.full(a.shape, cv2.GC_BGD, np.uint8)
    m[cv2.dilate(a, k) > 0] = cv2.GC_PR_BGD
    m[a > 0] = cv2.GC_PR_FGD
    m[cv2.erode(a, k, iterations=2) > 0] = cv2.GC_FGD
    cv2.setRNGSeed(0)
    cv2.grabCut(np.ascontiguousarray(depan[:h, :, 2::-1]), m, None, np.zeros((1, 65)), np.zeros((1, 65)), 5,
                cv2.GC_INIT_WITH_MASK)
    badan = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)) & (a > 0)
    if badan.sum() < 0.75 * a.sum():                        # hasil meragukan: biarkan apa adanya
        return depan
    hasil = depan.copy()
    hasil[:h, :, 3] = np.where(badan, depan[:h, :, 3], 0)
    return hasil


def _jejak_kaki(kaki, maks=None):
    """Dua lintasan (satu untuk tiap sisi): baris -> (pusat z, setengah panjang). maks: tebal kaki paling besar
    yang masuk akal (kaki belakang yang berimpit di foto samping dipisah kembali)."""
    baris = [y for y in range(len(kaki)) if kaki[y].any()]
    lebar = [b - a for y in baris[: max(3, len(baris) // 2)] for a, b in _deret(kaki[y]) if b - a >= 2]
    lazim = float(np.median(lebar)) if lebar else 6.0
    if maks:
        lazim = min(lazim, maks)
    kiri, kanan = {}, {}
    for y in baris:
        r = [(a, b) for a, b in _deret(kaki[y]) if b - a >= max(2, 0.35 * lazim)]
        if not r:
            continue
        if len(r) >= 2:
            a, b = r[0], r[-1]
        elif r[0][1] - r[0][0] > 1.35 * lazim:                 # dua kaki berimpit
            a, b = (r[0][0], r[0][0] + lazim), (r[0][1] - lazim, r[0][1])
        else:
            a = b = r[0]
        for jejak, (p, q) in ((kiri, a), (kanan, b)):
            jejak[y] = ((p + q - 1) / 2, max(min(q - p, 1.3 * lazim) / 2, 1.6))
    for jejak in (kiri, kanan):                              # lintasan mulus: tidak ada tapak yang menjadi lempeng
        if len(jejak) > 3:
            y = sorted(jejak)
            z, h = (ndimage.gaussian_filter1d([jejak[v][i] for v in y], 1.3, mode="nearest") for i in (0, 1))
            jejak.update(zip(y, zip(z, h)))
    return kiri, kanan, lazim


def _kaki_depan_foto(depan, um, skala):
    """Jarak kaki dari sumbu dan setengah tebalnya (voxel), dari foto depan."""
    alfa = depan[..., 3] > 127
    h = len(alfa)
    jauh, tebal = [], []
    for y in range(int(0.82 * h), int(0.94 * h)):
        r = [(a, b) for a, b in _deret(alfa[y]) if b - a >= 0.04 * alfa.shape[1]]
        kiri = [t for t in r if (t[0] + t[1]) / 2 < um]
        kanan = [t for t in r if (t[0] + t[1]) / 2 > um]
        if kiri and kanan:
            a, b = max(kiri, key=lambda t: t[1]), min(kanan, key=lambda t: t[0])
            jauh.append(((b[0] + b[1]) - (a[0] + a[1])) / 4)
            tebal.append(((a[1] - a[0]) + (b[1] - b[0])) / 4)
    if len(jauh) < 3:
        return None, None
    return float(np.median(jauh)) * skala, float(np.median(tebal)) * skala


def bentuk_hewan(sm, foto, wajah, ukuran_kisi, tepi, D):
    """sm: siluet samping (baris 0 = tanah, kolom besar = kepala). Hasil (F, info) atau None bila hewan
    tidak berdiri atau bagian tubuhnya tidak terbaca."""
    nx, ny, nz = (a - 2 * tepi for a in ukuran_kisi)
    sm = np.asarray(sm) > 0
    bagian = _bagian_samping(sm)
    if bagian is None:
        return None
    inti, kaki_d, kaki_b, ekor = bagian

    foto["depan"] = _rapikan(foto["depan"])
    samping, depan = foto["kiri"], foto["depan"]
    H, W = samping.shape[:2]
    mu, mv = wajah["samping"]
    ez, ey = (1 - mu) * (nz - 1), (1 - mv) * (ny - 1)          # mata pada foto samping
    (u1, v1), (u2, v2) = wajah["depan"]
    um, vm = (u1 + u2) / 2, (v1 + v2) / 2
    skala = ny / depan.shape[0]                                # voxel per piksel foto depan
    ex = max((u2 - u1) / 2 * skala, 2.0)
    cx = (nx - 1) / 2

    # ---- ukuran dari foto depan
    alfa = depan[..., 3] > 127
    r = _deret(alfa[int(np.clip(vm, 0, len(alfa) - 1))])
    if not len(r):
        return None
    a0, b0 = min(r, key=lambda t: 0 if t[0] <= um < t[1] else min(abs(t[0] - um), abs(t[1] - um)))
    a = float(np.clip((b0 - a0) / 2 * skala, 1.6 * ex, 3.6 * ex))          # setengah lebar kepala
    u0, u1_ = int(max(um - 1.2 * a / skala, 0)), int(um + 1.2 * a / skala)
    puncak_f = np.flatnonzero(alfa[:, u0:u1_].any(1))
    kepala_s = np.flatnonzero(sm[:, int(np.clip(ez - 1.2 * a, 0, nz - 1)):].any(1))
    skala_atas = skala
    if len(puncak_f) and len(kepala_s) and vm - puncak_f[0] > 4:
        skala_atas = float(np.clip((min(kepala_s[-1], ny - 1.5) - ey) / (vm - puncak_f[0]),
                                   0.75 * skala, 1.15 * skala))
    kolom = np.flatnonzero(alfa[:, int(np.clip(um, 0, alfa.shape[1] - 1))])
    atas_f = (vm - kolom[0]) * skala_atas if len(kolom) else 0.75 * a
    # punuk di belakang kepala ikut terlihat dari depan; dahi tidak boleh lebih tinggi daripada profil di atas mata
    di_mata = np.flatnonzero(sm[:, int(np.clip(ez, 0, nz - 1))])
    if len(di_mata):
        atas_f = min(atas_f, di_mata[-1] - ey + 0.05 * a)
    dahi = float(np.clip(atas_f, 0.55 * a, 1.0 * a))                       # puncak tengkorak di atas mata
    dagu = float(D.get("dagu_kepala", 0.82)) * a                           # dagu di bawah mata
    y_atas, y_dagu = ey + dahi, ey - dagu

    xo, rk = _kaki_depan_foto(depan, um, skala)
    if xo is None:
        xo, rk = 0.55 * a, 0.25 * a

    Xg = (np.arange(nx, dtype=np.float32) - cx)
    Y = np.arange(ny, dtype=np.float32)
    Z = np.arange(nz, dtype=np.float32)
    AX = np.abs(Xg)[:, None, None]

    # ---- profil muka dari foto samping
    ada = sm.any(1)
    depan_z = np.where(ada, nz - 1 - sm[:, ::-1].argmax(1), 0).astype(float)
    baris = np.clip(np.arange(ny), int(max(y_dagu, 0)), int(min(y_atas - 0.2 * a, ny - 1)))
    zp = ndimage.gaussian_filter1d(depan_z[baris], 0.7)
    z_mata = float(zp[int(np.clip(ey, 0, ny - 1))])
    panjang = float(D.get("panjang_kepala", 1.75)) * a
    zc = z_mata - panjang / 2

    # ---- torso dan leher
    z_ada = inti.any(0)
    kol = np.flatnonzero(z_ada)
    t, b = np.zeros(nz), np.zeros(nz)
    for z in kol:
        r = _deret(inti[:, z])
        p, q = max(r, key=lambda s: s[1] - s[0])
        b[z], t[z] = p, q - 1
    t = np.where(z_ada, t, np.interp(Z, kol, t[kol]))
    b = np.where(z_ada, b, np.interp(Z, kol, b[kol]))
    b = ndimage.gaussian_filter1d(b, 1.2)
    z_blk_kepala = z_mata - panjang
    badan_saja = kol[kol < z_blk_kepala - 0.3 * a]
    h_med = float(np.median((t - b)[badan_saja])) / 2 if len(badan_saja) else float(np.median((t - b)[kol])) / 2
    # lebar dada dari depan, di antara dagu dan perut
    v_dada = int(np.clip(vm + (dagu + 0.5 * a) / skala, 0, len(alfa) - 1))
    r = _deret(alfa[v_dada])
    dada = max(((q - p) / 2 * skala for p, q in r if p - 3 <= um <= q + 3), default=0.9 * a)
    ramping = float(D.get("ramping", 0.74))
    lebar_t = float(np.clip(min(ramping * h_med, dada), 0.8 * a, 1.6 * a))
    # sesudah di belakang kepala: menyempit menjadi leher
    ke_leher = np.clip((Z - (z_blk_kepala - 0.6 * a)) / (1.1 * a), 0, 1)
    Wz = lebar_t * (1 - ke_leher) + 0.72 * a * ke_leher
    Wz = np.minimum(Wz, np.maximum(0.92 * (t - b) / 2, 1.5))
    bulat_pantat = np.clip((Z - kol[0] + 1) / max(1.1 * lebar_t, 1.0), 0, 1)     # pantat membulat, bukan dinding
    Wz = (Wz * (0.3 + 0.7 * np.sqrt(1 - (1 - bulat_pantat) ** 2))).astype(np.float32)
    atas_badan = np.where(Z > zc, np.minimum(t, y_dagu + 0.35 * a), t)     # di depan leher hanya dada
    # di sekitar kepala badan tidak boleh lebih tinggi daripada dahi, supaya sela kedua telinga tetap terlihat
    dekat = np.clip((Z - (z_blk_kepala - 0.9 * a)) / (0.9 * a), 0, 1)
    batas_y = (ny + 2) * (1 - dekat) + (ey + 0.55 * dahi) * dekat
    atas_badan = np.minimum(atas_badan, batas_y)
    cy = ((atas_badan + b) / 2).astype(np.float32)
    hy = np.maximum((atas_badan - b) / 2 + 0.5, 0.5).astype(np.float32)
    norm = _lingkar(AX / np.maximum(Wz, 1.0)[None, None, :],
                    (Y[None, :, None] - cy[None, None, :]) / hy[None, None, :], 2.15)
    F = ((1 - norm) * np.minimum(Wz, hy)[None, None, :] + 0.5).astype(np.float32)
    F = np.where((z_ada & (atas_badan > b))[None, None, :], F, -3.0).astype(np.float32)
    F = np.clip(F, -4, None)

    # ---- kepala: penampang bulat pada tiap ketinggian, depannya mengikuti profil foto samping
    tegak = np.where(Y >= ey, (Y - ey) / max(dahi, 1.0), (ey - Y) / max(dagu, 1.0))
    ada_y = tegak < 1.0
    lengkung = np.clip(1 - np.clip(tegak, 0, 1) ** 2.5, 0, 1) ** (1 / 2.5)
    wy = a * lengkung
    for y in np.flatnonzero(ada_y):                       # jangan lebih lebar daripada garis luar foto depan
        v = int(np.clip(vm - (y - ey) / (skala_atas if y > ey else skala), 0, len(alfa) - 1))
        r = _deret(alfa[v])
        lebar = max(((q - p) / 2 * skala for p, q in r if p - 2 <= um <= q + 2), default=a)
        wy[y] = min(wy[y], lebar)
    muka_z = np.minimum(zp, z_mata + 0.08 * a)
    dz = Z[None, None, :] - zc
    hz_b = np.maximum((panjang / 2) * (0.45 + 0.55 * lengkung), 0.5).astype(np.float32)
    wy3 = np.maximum(wy, 0.5).astype(np.float32)[None, :, None]
    belakang_k = (1 - _lingkar(AX / wy3, dz / hz_b[None, :, None], 2.25)) * np.minimum(wy3, hz_b[None, :, None]) + 0.5
    # setengah depan: kedalaman menurut jarak dari sumbu. Di tinggi mata, permukaan pada x = mata tepat sedalam
    # mata pada foto samping, sehingga mata depan dan mata samping adalah titik yang sama (dua mata saja).
    iy_mata = int(np.clip(round(ey), 0, ny - 1))
    r_e = float(np.clip(ex / max(wy[iy_mata], 1.0), 0.25, 0.6))
    k_e = float(np.clip((ez - zc) / max(muka_z[iy_mata] - zc, 1.0), 0.4, 0.92))
    r = AX[:, 0, 0][:, None] / np.maximum(wy, 0.5)[None, :]                       # (x, y)
    g_mata = np.interp(r, [0, 0.5 * r_e, r_e, 0.5 * (1 + r_e), 1], [1, 1 - 0.3 * (1 - k_e), k_e, 0.55 * k_e, 0])
    g_bulat = np.clip(1 - np.clip(r, 0, 1) ** 2.25, 0, 1) ** (1 / 2.25)
    bm = np.exp(-((Y - ey) / (0.42 * a)) ** 4)[None, :]
    kedalaman = (np.maximum(muka_z - zc, 0.5)[None, :] * (bm * g_mata + (1 - bm) * g_bulat)).astype(np.float32)
    depan_k = np.minimum((kedalaman[:, :, None] - dz) * 0.75, (wy3 - AX) + 0.5) + 0.25
    kepala = np.where(dz >= 0, depan_k, belakang_k)
    kepala = np.where(ada_y[None, :, None], kepala, -3.0).astype(np.float32)
    # moncong: lebih sempit, menjorok sampai ujung hidung
    am = float(D.get("moncong_lebar", 0.56)) * a
    y_moncong, tinggi_m = ey - 0.52 * a, 0.45 * a
    tm = np.abs(Y - y_moncong) / tinggi_m
    lm = np.clip(1 - np.clip(tm, 0, 1) ** 2.2, 0, 1) ** (1 / 2.2)
    hz_m = np.maximum((zp - zc) * (0.7 + 0.3 * lm), 0.5).astype(np.float32)
    wm = np.maximum(am * (0.45 + 0.55 * lm), 0.5).astype(np.float32)
    moncong = (1 - _lingkar(AX / wm[None, :, None], dz / hz_m[None, :, None], 2.0)) * \
        np.minimum(wm[None, :, None], hz_m[None, :, None]) + 0.5
    moncong = np.where(((tm < 1.0) & (dz[0, 0] >= 0)[:, None]).T[None, :, :], moncong, -3.0).astype(np.float32)
    kepala = _gabung_halus(kepala, moncong, 1.6).astype(np.float32)
    F = _gabung_halus(F, np.clip(kepala, -4, None), 3.0).astype(np.float32)

    # ---- kaki: kiri dan kanan selalu terpisah
    celah = max(1.6, 0.012 * ny)
    xo = float(np.clip(xo, 0.45 * lebar_t, 0.8 * lebar_t))
    lazim_d = _jejak_kaki(kaki_d)[2]
    rk = float(np.clip(min(rk, 0.5 * lazim_d, 0.3 * a), 1.8, max(1.8, xo - celah)))
    xo = max(xo, rk + celah)
    kaki = np.full(F.shape, -3.0, np.float32)
    for nama, mask in (("depan", kaki_d), ("belakang", kaki_b)):
        kiri, kanan, lazim = _jejak_kaki(mask, None if nama == "depan" else 1.1 * lazim_d)
        for tanda, jejak in ((-1.0, kiri), (1.0, kanan)):
            if not jejak:
                continue
            puncak = max(jejak)
            zc_, hz_ = jejak[puncak]
            z_i = int(np.clip(round(zc_), 0, nz - 1))
            pusat_badan = float(cy[z_i])
            tujuan = max(int(pusat_badan), puncak + 1)
            naik = dict(jejak)
            for y in range(puncak + 1, min(tujuan + 1, ny)):          # pangkal: paha atau bahu
                s = (y - puncak) / max(tujuan - puncak, 1)
                naik[y] = (zc_, hz_ * (1 + (0.9 if nama == "belakang" else 0.55) * s))
            for y, (z_, h_) in naik.items():
                s = np.clip((y - puncak * 0.55) / max(tujuan - puncak * 0.55, 1), 0, 1)
                rx = rk * (1.14 if y < 0.07 * ny else 1.0) + s * max(0.5 * lebar_t - rk, 0)
                xc = tanda * (xo + s * min(0.5 * lebar_t - xo, 0))
                if y < b[z_i] - 0.5:                                   # di bawah perut: jaga sela
                    xc = tanda * max(abs(xc), rx + celah * min(1.0, (b[z_i] - y) / (0.12 * ny)))
                nilai = (1 - _lingkar((Xg - xc)[:, None] / rx, (Z - z_)[None, :] / h_, 2.1)) * min(rx, h_) + 0.5
                kaki[:, y, :] = np.maximum(kaki[:, y, :], nilai.astype(np.float32))
    F = np.where(kaki > -2.5, _gabung_halus(F, kaki, 1.8), F).astype(np.float32)

    # ---- ekor: tabung mengikuti garis tengahnya
    if ekor.any():
        pangkal = ekor & (cv2.dilate(inti.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        if pangkal.any():
            jarak = np.full(ekor.shape, -1, int)
            muka_ = pangkal
            langkah = 0
            while muka_.any():
                jarak[muka_] = langkah
                muka_ = (cv2.dilate(muka_.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ekor & (jarak < 0)
                langkah += 1
            tebal = ndimage.distance_transform_edt(np.pad(ekor, 1))[1:-1, 1:-1]
            titik = []
            for d0 in range(0, langkah, 3):
                sel_ = (jarak >= d0) & (jarak < d0 + 3)
                if sel_.any():
                    ys, zs = np.nonzero(sel_)
                    titik.append((ys.mean(), zs.mean(), max(float(tebal[sel_].max()), 2.0)))
            if len(titik) >= 2:
                ys, zs, rr = (np.array(c, float) for c in zip(*titik))
                rr = ndimage.gaussian_filter1d(np.minimum(rr, 1.25 * np.median(rr)), 1.0, mode="nearest")
                ys, zs = (ndimage.gaussian_filter1d(c, 0.8, mode="nearest") for c in (ys, zs))
                # sambungkan pangkal ke dalam pantat
                z0 = int(np.clip(round(zs[0] + rr[0] * 2), 0, nz - 1))
                ys = np.r_[min(ys[0], t[z0] - rr[0]), ys]
                zs = np.r_[zs[0] + 2 * rr[0], zs]
                rr = np.r_[rr[0] * 1.2, rr]
                pipa = np.full(F.shape, -3.0, np.float32)
                YY, ZZ = np.meshgrid(Y, Z, indexing="ij")
                for i in range(len(ys) - 1):
                    d = np.array([ys[i + 1] - ys[i], zs[i + 1] - zs[i]])
                    s = np.clip(((YY - ys[i]) * d[0] + (ZZ - zs[i]) * d[1]) / max(float(d @ d), 1e-6), 0, 1)
                    jr = np.hypot(YY - ys[i] - s * d[0], ZZ - zs[i] - s * d[1]).astype(np.float32)
                    rad = (rr[i] + s * (rr[i + 1] - rr[i])).astype(np.float32)
                    pipa = np.maximum(pipa, rad[None] - np.sqrt(jr[None] ** 2 + (Xg ** 2)[:, None, None]))
                F = _gabung_halus(F, np.clip(pipa, -3, None), 1.5).astype(np.float32)

    F = ndimage.grey_closing(F, size=3)                # lubang kecil di lipatan sambungan ditutup

    # tampak samping harus sama persis dengan foto
    luar = ndimage.distance_transform_edt(~sm)
    dalam = ndimage.distance_transform_edt(sm)
    ss = np.where(sm, dalam - 0.5, 0.5 - luar).astype(np.float32) + 0.9
    F = np.minimum(F, ss[None, :, :])

    # ---- telinga: bagian garis luar foto depan yang keluar dari tengkorak
    xs = np.arange(nx) - cx
    u = (um + xs / skala).astype(np.float32)
    v = (vm - (Y - ey) / np.where(Y > ey, skala_atas, skala)).astype(np.float32)
    mu_, mv_ = np.meshgrid(u, v)
    luar_f = cv2.remap(depan[..., 3], mu_.astype(np.float32), mv_.astype(np.float32), cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT) > 140                     # (y, x)
    yy, xx = np.meshgrid(Y, xs, indexing="ij")
    tengkorak = _lingkar(xx / (0.93 * a), (yy - ey) / np.where(yy >= ey, dahi - 0.8, dagu), 2.5) <= 1
    daun = luar_f & ~tengkorak & (yy > ey + 0.3 * a) & (np.abs(xx) < 1.25 * a) & (yy < ey + 2.3 * a) \
        & (np.abs(xx) > 0.18 * a)
    daun = daun.astype(np.uint8)
    n, label, st, pusat = cv2.connectedComponentsWithStats(daun)
    pilih = np.zeros_like(luar_f)
    for tanda in (-1, 1):
        calon = [k for k in range(1, n) if np.sign(pusat[k][0] - cx) == tanda and st[k, 4] >= 0.06 * a * a
                 and st[k, 1] + st[k, 3] >= y_atas - 0.25 * a]       # telinga menjulang di atas dahi
        if calon:
            pilih |= label == max(calon, key=lambda k: st[k, 4])
    dua = miring = None
    tebal = max(1.4, 0.11 * a)
    if pilih.any():
        daun_y = np.arange(ny) > y_atas
        kena = sm & daun_y[:, None]
        z_tel = float(np.median(np.nonzero(kena)[1])) if kena.any() else zc + 0.1 * a
        z_tel = float(np.clip(z_tel, zc - 0.35 * a, z_mata - 0.55 * a))
        # pangkal daun masuk ke tengkorak supaya tidak melayang
        utuh = pilih | ((cv2.dilate(pilih.astype(np.uint8), np.ones((7, 5), np.uint8)) > 0) & tengkorak)
        d2 = ndimage.distance_transform_edt(utuh) - ndimage.distance_transform_edt(~utuh)
        d2 = cv2.GaussianBlur(d2.astype(np.float32), (0, 0), 0.6)                  # (y, x)
        miring = (z_tel - 0.3 * np.maximum(np.abs(xs) - 0.6 * a, 0)).astype(np.float32)
        jauh = Z[None, :] - miring[:, None]                                        # (x, z)
        # cekung di muka: tepi daun lebih maju daripada tengahnya
        cekung = 0.55 * tebal * np.clip(d2 / (0.3 * a), 0, 1)
        y_ujung = float(np.flatnonzero(pilih.any(1))[-1])
        for y in np.flatnonzero(utuh.any(1)):
            sisi2 = d2[y][:, None]
            pangkal_t = tebal * (1 + 1.7 * np.clip((y_ujung - y) / max(y_ujung - y_atas, 1.0), 0, 1))
            lembar = np.minimum(sisi2 + 0.5, pangkal_t - np.abs(jauh + cekung[y][:, None] * 0.8))
            F[:, y, :] = np.maximum(F[:, y, :], lembar.astype(np.float32))
        dua = d2.T

    F = np.pad(F.astype(np.float32), tepi, constant_values=-3.0)
    zz = np.arange(nz, dtype=np.float32)
    info = {"ex": ex, "ey": ey + tepi, "ez": ez + tepi, "a": 0.62 * a, "cx": cx + tepi,
            "z": zz + tepi, "bawah": np.full(nz, y_dagu + tepi, np.float32),
            "lebar": np.full(nz, a, np.float32), "puncak": np.full(nz, y_atas + tepi, np.float32),
            "telinga": None, "z_telinga": None, "mata_depan": True,
            "foto": (skala, um, vm, skala_atas), "hapus_mata_samping": True}
    if dua is not None:
        info["telinga"] = np.pad(dua, tepi, constant_values=-9.0)
        info["z_telinga"] = (np.pad(miring + tepi, tepi, mode="edge"), 2.7 * tebal + 0.8)
    info["ukuran"] = dict(kepala=a, torso=lebar_t, jarak_kaki=xo, tebal_kaki=rk, sela=xo - rk)
    return F, info
