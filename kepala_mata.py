"""Kepala hewan yang dipatok pada mata.

Masalah lama: muka dari foto depan dan mata dari foto samping menempel di tempat berbeda pada kepala,
sehingga tampak ada empat mata dan empat telinga. Di sini mata ditetapkan SATU kali sebagai titik 3D:
tinggi dan majunya dari foto samping, jarak kiri-kanannya dari foto depan. Bentuk kepala dibuat melalui
titik itu, dan kedua foto digeser supaya matanya jatuh tepat di titik tersebut.
"""
import cv2
import numpy as np
from scipy import ndimage

PANGKAT = 2.05


def _abu(img):
    return cv2.cvtColor(img[..., :3], cv2.COLOR_RGB2GRAY)


# ---------------------------------------------------------------- mencari mata
def _sumbu_simetri(g):
    h, w = g.shape
    kecil = cv2.resize(g, (128, max(8, int(128 * h / w)))).astype(np.float32)
    balik = kecil[:, ::-1]
    baik = (-2.0, 127.0 / 2)
    a = kecil[:, 32:96] - kecil[:, 32:96].mean()
    for s in range(-24, 25):
        geser = cv2.warpAffine(balik.copy(), np.float32([[1, 0, s], [0, 1, 0]]), (128, kecil.shape[0]),
                               borderMode=cv2.BORDER_REPLICATE)
        b = geser[:, 32:96] - geser[:, 32:96].mean()
        c = float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-6))
        if c > baik[0]:
            baik = (c, (127 + s) / 2)
    return baik[1] * w / 128


def mata_depan(img):
    """Sepasang mata pada foto wajah dekat: ((x1, y1), (x2, y2), jari-jari) atau None.
    Ciri yang dicari: dua bulatan gelap berkilau, serupa bila dicerminkan."""
    H, W = img.shape[:2]
    s = 400 / W
    g = _abu(cv2.resize(img[..., :3], (400, int(H * s)), interpolation=cv2.INTER_AREA))
    h = g.shape[0]
    cx = _sumbu_simetri(g)
    gf = cv2.GaussianBlur(g, (0, 0), 1.2).astype(np.float32)
    calon = []
    for r in (6, 9, 13, 18):
        dog = cv2.GaussianBlur(gf, (0, 0), r * 1.6) - cv2.GaussianBlur(gf, (0, 0), r * 0.55)
        puncak = (dog == cv2.dilate(dog, np.ones((2 * r + 1, 2 * r + 1)))) & (dog > 6)
        for y, x in zip(*np.nonzero(puncak)):
            if 0.12 * h < y < 0.68 * h and 16 < cx - x < 136:
                calon.append((int(x), int(y), r, float(dog[y, x])))

    def kilau(px, py, r):
        d = g[py - r:py + r + 1, px - r:px + r + 1]
        if d.size < 9:
            return 0.0
        gelap = d <= np.percentile(d, 45)
        tutup = cv2.morphologyEx(gelap.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        lubang = ndimage.binary_fill_holes(tutup) & ~gelap
        return float((float(d[lubang].max()) - np.median(d[gelap])) / 255) if lubang.any() else 0.0

    baik = None
    for x, y, r, v in calon:
        P = int(2.2 * r)
        x2 = int(round(2 * cx - x))
        if y - P - 8 < 0 or y + P + 8 >= h or x - P < 0 or x + P >= 400 or x2 - P - 8 < 0 or x2 + P + 8 >= 400:
            continue
        t = g[y - P:y + P + 1, x - P:x + P + 1][:, ::-1]
        res = cv2.matchTemplate(g[y - P - 8:y + P + 9, x2 - P - 8:x2 + P + 9], t.copy(), cv2.TM_CCOEFF_NORMED)
        _, mirip, _, letak = cv2.minMaxLoc(res)
        x2, y2 = x2 - 8 + letak[0], y - 8 + letak[1]
        inti = g[y - r // 2:y + r // 2 + 1, x - r // 2:x + r // 2 + 1]
        luar = g[y - P:y + P + 1, x - P:x + P + 1]
        gelap = max(0.0, 1 - float(inti.min()) / max(1.0, float(np.median(luar))))
        sekitar = g[y - r:y + r + 1, x - r:x + r + 1]
        kontras = float(np.percentile(sekitar, 95) - np.percentile(sekitar, 5))
        jarak = (x2 - x) / 400
        skor = (max(mirip, 0) ** 2 * v ** 0.5 * (kontras / 255) * (0.3 + gelap)
                * np.exp(-((y / h - 0.4) / 0.22) ** 2) * (0.25 + min(kilau(x, y, r), kilau(x2, y2, r)))
                * np.exp(-max(0, jarak - 0.36) ** 2 / 0.02))
        if baik is None or skor > baik[0]:
            baik = (skor, x, y, x2, y2, r)
    if baik is None:
        return None
    _, x, y, x2, y2, r = baik
    return (x / s, y / s), (x2 / s, y2 / s), r / s


def mata_di_foto_depan(depan, close, mata):
    """Letak pasangan mata close-up pada foto depan seluruh badan: cocokkan potongan muka utuh."""
    (x1, y1), (x2, y2), _ = mata
    sep = x2 - x1
    xm, ym = (x1 + x2) / 2, (y1 + y2) / 2
    gc = _abu(close)
    kiri, atas = int(max(0, xm - sep)), int(max(0, ym - 0.6 * sep))
    kanan, bawah = int(min(gc.shape[1], xm + sep)), int(min(gc.shape[0], ym + 1.0 * sep))
    petak = gc[atas:bawah, kiri:kanan]
    alfa = depan[..., 3]
    g = np.where(alfa > 127, _abu(depan), 235).astype(np.uint8)
    g = g[:int(0.7 * g.shape[0])]
    H = depan.shape[0]
    baik = None
    for s in np.geomspace(0.05 * H / sep, 0.6 * H / sep, 34):
        t = cv2.resize(petak, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        if min(t.shape) < 14 or t.shape[0] >= g.shape[0] or t.shape[1] >= g.shape[1]:
            continue
        res = cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)
        _, mirip, _, letak = cv2.minMaxLoc(res)
        if baik is None or mirip > baik[0]:
            baik = (mirip, s, letak)
    if baik is None:
        return None
    mirip, s, (px, py) = baik
    return ((px + (x1 - kiri) * s, py + (y1 - atas) * s), (px + (x2 - kiri) * s, py + (y2 - atas) * s), mirip)


def cari_wajah(depan, close, titik=None):
    """Titik-titik wajah. `titik` boleh berisi {"mata_samping": (x, y)} (bagian 0..1 dari foto samping)
    dan {"mata_depan": ((x1, y1), (x2, y2))} (bagian 0..1 dari foto wajah dekat) hasil ketukan pengguna."""
    titik = titik or {}
    if close is None or titik.get("mata_samping") is None:
        return None
    if titik.get("mata_depan"):
        h, w = close.shape[:2]
        (a, b), (c, d) = sorted(titik["mata_depan"])
        mata = ((a * w, b * h), (c * w, d * h), 0.12 * (c - a) * w)
    else:
        mata = mata_depan(close)
    if mata is None:
        return None
    di_depan = mata_di_foto_depan(depan, close, mata)
    if di_depan is None:
        return None
    return {"close": mata, "depan": di_depan[:2], "samping": tuple(titik["mata_samping"])}


# ---------------------------------------------------------------- bentuk
def _ada_di_close(close, mata, daun, ex, ey, cx):
    """Bagian calon telinga yang pada foto close-up memang terisi (bukan latar polos)."""
    (x1, y1), (x2, y2), _ = mata
    kc = (x2 - x1) / 2 / ex
    ys, xs = np.nonzero(daun)
    u = ((x1 + x2) / 2 + (xs - cx) * kc).astype(int)
    v = ((y1 + y2) / 2 - (ys - ey) * kc).astype(int)
    h, w = close.shape[:2]
    dalam = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    if not dalam.any():
        return 0.0
    tepi_ = int(0.04 * w)
    latar = np.median(np.concatenate([close[tepi_:3 * tepi_, tepi_:3 * tepi_, :3].reshape(-1, 3),
                                      close[tepi_:3 * tepi_, -3 * tepi_:-tepi_, :3].reshape(-1, 3)]), axis=0)
    beda = np.abs(close[v[dalam], u[dalam], :3].astype(float) - latar).max(1)
    return float((beda > 24).mean())


def _sisa_latar(foto, daun, peta_x, peta_y, um, vm, ex_px):
    """Benar bila daerah calon telinga ternyata berwarna latar (terang pucat) padahal mukanya gelap."""
    muka = foto[int(max(0, vm - ex_px)):int(vm + ex_px) + 1, int(max(0, um - ex_px)):int(um + ex_px) + 1]
    muka = muka[..., :3][muka[..., 3] > 200].astype(float)
    ys, xs = np.nonzero(daun)
    px = np.clip(peta_x[xs].astype(int), 0, foto.shape[1] - 1)
    py = np.clip(peta_y[ys].astype(int), 0, foto.shape[0] - 1)
    w = foto[py, px][:, :3].astype(float)
    if not len(muka) or not len(w):
        return False
    terang, pudar = np.median(w.max(1)), np.median(w.max(1) - w.min(1))
    return bool(terang > 185 and pudar < 55 and terang - np.median(muka.max(1)) > 60)


def _sdf(mask, halus=0.7):
    d = ndimage.distance_transform_edt(mask) - ndimage.distance_transform_edt(~mask)
    d = np.where(mask, d - 0.5, d + 0.5)
    return ndimage.gaussian_filter(d.astype(np.float32), halus)


def _mulus(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def bentuk_kepala(F, sm, wajah, foto_depan, ukuran_kisi, tepi, D, close=None):
    """F (x, y, z) diganti di daerah kepala. sm (y, z): baris 0 = tanah, z membesar ke depan.
    Mengembalikan F baru dan keterangan untuk melukis."""
    nx, ny, nz = ukuran_kisi
    ny0, nz0 = sm.shape
    sx, sy = wajah["samping"]
    ez, ey = (1 - sx) * nz0, (1 - sy) * ny0
    H, W = foto_depan.shape[:2]
    (u1, v1), (u2, v2) = wajah["depan"]
    vpp = ny0 / H                                   # voxel per piksel foto depan
    ex = (u2 - u1) / 2 * vpp

    # tinggi kepala pada kolom mata membatasi jarak mata
    def deret(z, acuan):
        y = np.flatnonzero(sm[:, z])
        if not len(y):
            return None
        kel = np.split(y, np.flatnonzero(np.diff(y) > 1) + 1)
        return min(kel, key=lambda k: 0 if k[0] <= acuan <= k[-1] else min(abs(k[0] - acuan), abs(k[-1] - acuan)))

    kol = int(np.clip(ez, 0, nz0 - 1))
    r = deret(kol, ey)
    if r is None:
        return F, None
    atas_mata = float(r[-1])
    ex = float(np.clip(ex, 0.3 * max(atas_mata - ey, 3), 2.4 * max(atas_mata - ey, 3)))
    ex = max(ex, 2.0)
    bawah_batas, atas_batas = ey - float(D.get("dagu_mata", 2.1)) * ex, ey + float(D.get("dahi_mata", 1.8)) * ex
    kolom_t = foto_depan[:, int(np.clip((u1 + u2) / 2, 0, W - 1)), 3] > 127
    if kolom_t.any():
        dahi = ((v1 + v2) / 2 - int(np.argmax(kolom_t))) * vpp
        if dahi > 0.5 * ex:
            atas_batas = min(atas_batas, ey + dahi * 1.04 + 0.5)

    if "dagu_mata" not in D:
        rendah = []
        for z in range(int(min(ez + 0.5 * ex, nz0 - 1)), int(min(ez + 2.5 * ex, nz0 - 1)) + 1):
            rr = deret(z, ey - ex)
            if rr is not None and rr[0] < ey:
                rendah.append(rr[0])
        if rendah:
            bawah_batas = min(bawah_batas, max(float(np.percentile(rendah, 25)), ey - 4.2 * ex))
    jendela = sm[int(max(0, ey - max(2.0 * ex, ey - bawah_batas))):int(min(ny0, ey + 0.5 * ex)) + 1, kol:]
    ada = jendela.any(0)
    zn = kol + (int(np.flatnonzero(~ada)[0]) - 1 if (~ada).any() else len(ada) - 1)
    zn = int(max(zn, ez + 0.6 * ex))
    zn = min(zn, nz0 - 1)
    z_blk = int(max(0, ez - 2.2 * ex))
    kolom = np.arange(z_blk, zn + 1)
    atas, bawah = np.zeros(len(kolom)), np.zeros(len(kolom))
    acuan = ey
    for i in range(len(kolom) - 1, -1, -1):
        rr = deret(int(kolom[i]), min(acuan, ey))
        if rr is None:
            atas[i], bawah[i] = (atas[i + 1], bawah[i + 1]) if i + 1 < len(kolom) else (ey + 1, ey - 1)
            continue
        atas[i] = min(rr[-1] + 0.5, atas_batas)
        bawah[i] = max(rr[0] - 0.5, bawah_batas)
        acuan = (atas[i] + bawah[i]) / 2
    # telinga tidak ikut membentuk tengkorak: puncak profil diratakan
    lebar_buka = max(3, int(1.5 * ex)) | 1
    atas_tanpa = ndimage.grey_opening(atas, size=lebar_buka, mode="nearest")
    tonjol = atas - atas_tanpa
    atas_tanpa = ndimage.gaussian_filter1d(np.minimum(atas, atas_tanpa), 1.0, mode="nearest")
    bawah = ndimage.gaussian_filter1d(bawah, 1.2, mode="nearest")
    hy = np.maximum((atas_tanpa - bawah) / 2, 1.2)
    yc = (atas_tanpa + bawah) / 2

    i_mata = int(np.clip(round(ez) - z_blk, 0, len(kolom) - 1))
    beda = min(abs(ey - yc[i_mata]) / hy[i_mata], 0.9)
    # lebar kepala setinggi mata menurut foto depan
    baris = foto_depan[int(np.clip((v1 + v2) / 2, 0, H - 1)), :, 3] > 127
    titik_ = np.flatnonzero(baris)
    um_ = int((u1 + u2) / 2)
    separuh = 1.5 * ex
    if len(titik_):
        kel = np.split(titik_, np.flatnonzero(np.diff(titik_) > 2) + 1)
        tengah_ = min(kel, key=lambda k: 0 if k[0] <= um_ <= k[-1] else 10 ** 6)
        separuh = (tengah_[-1] - tengah_[0]) / 2 * vpp
    nisbah = separuh / ex
    a_maks = float(np.clip(separuh, 1.3 * ex, float(D.get("kepala_maks", 1.9)) * ex))
    a_mata = float(np.clip(ex / (1 - beda ** PANGKAT) ** (1 / PANGKAT), 1.1 * ex, 1.45 * ex))
    a_moncong = min(float(D.get("moncong", 0.85)) * ex, 0.9 * a_mata)
    zz = [z_blk, max(z_blk + 0.1, ez - 1.0 * ex), ez, min(ez + 0.75 * ex, zn - 0.2), zn]
    aa = [a_maks, a_maks, a_mata, a_moncong, 0.68 * a_moncong]
    zz = np.maximum.accumulate(np.array(zz, float) + np.arange(5) * 1e-3)
    a = ndimage.gaussian_filter1d(np.interp(kolom, zz, aa), 0.8, mode="nearest")
    a[i_mata] = max(a[i_mata], a_mata)
    mata_depan_ = D.get("mata", "depan" if nisbah >= 1.3 else "samping") == "depan"

    X = (np.arange(nx) - tepi).astype(np.float32)
    Y = (np.arange(ny) - tepi).astype(np.float32)
    Z = (np.arange(nz) - tepi).astype(np.float32)
    cx = (nx - 1) / 2 - tepi
    a3 = np.interp(Z, kolom, a).astype(np.float32)
    h3 = np.interp(Z, kolom, hy).astype(np.float32)
    c3 = np.interp(Z, kolom, yc).astype(np.float32)
    # rahang lebih sempit daripada tengkorak, supaya dagu tidak menjadi "rak" datar selebar kepala
    turun = np.clip((c3[None, :] - Y[:, None]) / h3[None, :], 0, 1)            # (y, z)
    lebar_y = a3[None, :] * (1 - float(D.get("rahang", 0.4)) * turun ** 2)
    norm = ((np.abs(X - cx)[:, None, None] / lebar_y[None, :, :]) ** PANGKAT
            + (np.abs(Y[None, :, None] - c3[None, None, :]) / h3[None, None, :]) ** PANGKAT) ** (1 / PANGKAT)
    kepala = ((1 - norm) * np.minimum(a3, h3)[None, None, :] + 0.5).astype(np.float32)
    del norm
    ujung = np.minimum(zn + 0.8 - Z, Z - (z_blk - 0.5)).astype(np.float32)
    kepala = np.clip(np.minimum(kepala, ujung[None, None, :]), -3, 8)

    bawah3 = np.interp(Z, kolom, bawah).astype(np.float32)
    atas3 = np.interp(Z, kolom, atas_tanpa).astype(np.float32)
    # hewan bersayap: sayap di samping kepala tidak boleh ikut terpotong
    lajur = (np.abs(X - cx) <= (1.35 * a_maks if D.get("cara") == "sayap_tegak" else 1e9))[:, None, None]
    depan_ = lajur & (Z >= ez - 0.7 * a_mata)[None, None, :] & (Y[None, :, None] >= bawah3[None, None, :] - 1.5)
    F = np.where(depan_, kepala, np.maximum(F, kepala)).astype(np.float32)
    # telinga lama (tonjolan profil samping selebar badan) dipangkas
    pangkas = lajur & (Z >= z_blk)[None, None, :] & (Y[None, :, None] > ey)
    F = np.where(pangkas, np.minimum(F, (atas3[None, None, :] + 0.8 - Y[None, :, None])), F).astype(np.float32)

    # leher: badan tepat di belakang kepala melebar berangsur, bukan menjadi "kerah" yang lebih lebar dari kepala
    z_leher = ez - 0.7 * a_mata
    zz = Z
    bagian = (zz < z_leher) & (zz >= z_leher - 3.0 * ex)
    batas_x = float(np.interp(z_leher, kolom, a)) + 0.75 * (z_leher - zz)
    bawah_l = float(np.interp(z_leher, kolom, bawah))
    # di bawah dagu batasnya melebar landai ke arah dada, supaya tidak terbentuk anak tangga
    sempit = (batas_x[None, None, :] + 1.2 * np.maximum(bawah_l - Y, 0)[None, :, None]
              - np.abs(X - cx)[:, None, None])
    if D.get("cara") != "sayap_tegak":
        F = np.where(bagian[None, None, :], np.minimum(F, sempit), F).astype(np.float32)

    # telinga lebar (gajah): lebar foto depan adalah rentang telinga, jadi badan di belakangnya lebih sempit
    if D.get("telinga_lebar"):
        lim = float(D.get("badan_lebar", 0.7)) * (nx - 2 * tepi) / 2
        sempit = lim + 1.5 * np.maximum(ey - 2.6 * ex - Y, 0)[None, :, None] - np.abs(X - cx)[:, None, None]
        F = np.where((Z < z_leher)[None, None, :], np.minimum(F, sempit), F).astype(np.float32)

    # sirip tipis di sekitar dagu (sisa potongan) dibuang; telinga dipasang sesudahnya
    iy = slice(max(0, int(bawah_l - 2.5 * ex) + tepi), min(ny, int(ey) + tepi))
    iz = slice(max(0, int(ez - 3.0 * ex) + tepi), min(nz, int(zn) + tepi + 1))
    irisan = F[:, iy, iz]
    if irisan.size:
        buka = ndimage.grey_opening(irisan, size=(3, 4, 3))
        F[:, iy, iz] = np.minimum(irisan, np.maximum(buka, -3))

    # ---- telinga: bagian siluet depan di atas/samping tengkorak, dibuat lempeng tipis
    um, vm = (u1 + u2) / 2, (v1 + v2) / 2
    ex_px = (u2 - u1) / 2
    skala = ex / max(ex_px, 1e-3)                   # voxel per piksel menurut jarak mata
    lajur = foto_depan[:, int(max(0, um - 2.3 * ex_px)):int(min(W, um + 2.3 * ex_px)) + 1, 3] > 127
    puncak_f = int(np.argmax(lajur.any(1))) if lajur.any() else 0
    skala_atas = min(skala, (ny0 - 2 - ey) / max(vm - puncak_f, 1))       # bagian di atas mata
    yf = np.arange(ny0, dtype=np.float32) - ey               # baris keluaran (0 = tanah) relatif mata
    peta_y = np.where(yf > 0, vm - yf / max(skala_atas, 1e-3), vm - yf / skala).astype(np.float32)
    peta_x = ((np.arange(nx - 2 * tepi, dtype=np.float32) - cx) / skala + um).astype(np.float32)
    topeng = cv2.remap(foto_depan[..., 3], np.tile(peta_x, (ny0, 1)), np.tile(peta_y[:, None], (1, len(peta_x))),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) > 127
    proy = (kepala > 0).any(2)[tepi:-tepi, tepi:-tepi].T if tepi else (kepala > 0).any(2).T
    xx = np.arange(proy.shape[1], dtype=np.float32) - cx
    yy = np.arange(proy.shape[0], dtype=np.float32)
    lebar_telinga = bool(D.get("telinga_lebar"))
    daerah = (yy[:, None] > (ey - 2.2 * ex if lebar_telinga else ey + 0.35 * ex)) & \
             (np.abs(xx)[None, :] < (4.5 if lebar_telinga else 2.3) * ex) & (yy[:, None] < ey + 4.5 * ex)
    if lebar_telinga:
        daerah &= (np.abs(xx)[None, :] > a_mata * 0.9) | (yy[:, None] > ey + ex)
    telinga = topeng & daerah & ~cv2.dilate(proy.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    telinga &= (np.abs(xx) > (a_mata if lebar_telinga else 0.4 * ex))[None, :] | (yy[:, None] < ey)
    if not lebar_telinga:
        telinga = cv2.morphologyEx(telinga.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    puncak_tengkorak = int(np.flatnonzero(proy.any(1))[-1]) if proy.any() else int(ey)
    if not lebar_telinga:                             # pipi dan bulu leher bukan telinga
        telinga &= yy[:, None] > ey + 0.8 * ex
    n, label, st, pusat = cv2.connectedComponentsWithStats(telinga.astype(np.uint8))
    baik = []
    for sisi in (-1, 1):                              # paling banyak satu daun telinga tiap sisi
        calon = [k for k in range(1, n) if (pusat[k][0] - cx) * sisi > 0 and st[k, 4] >= max(4, 0.12 * ex * ex)
                 and (lebar_telinga or (st[k, 2] <= 2.2 * ex and st[k, 4] <= 6.0 * ex * ex
                                       and st[k, 1] + st[k, 3] >= puncak_tengkorak - 0.5 * ex))]
        # daun pucat di atas kepala yang gelap adalah sisa latar, bukan telinga
        calon = [k for k in calon if not _sisa_latar(foto_depan, label == k, peta_x, peta_y, um, vm, ex_px)]
        # telinga harus juga tampak pada foto wajah dekat; duri atau punuk di belakang kepala tidak
        if close is not None and not lebar_telinga:      # daun gajah melewati bingkai close-up
            calon = [k for k in calon if _ada_di_close(close, wajah["close"], label == k, ex, ey, cx) >= 0.55]
        if calon:
            baik.append(max(calon, key=lambda k: st[k, 4]))
    telinga = np.isin(label, baik)
    # telinga sudah berupa lempeng: telinga dari profil samping (selebar badan) di belakang kepala ikut dibuang,
    # asalkan punggung memang lebih rendah daripada kepala
    if telinga.any() and not lebar_telinga and D.get("cara") != "sayap_tegak":
        di_mata = np.flatnonzero(np.asarray(sm)[:, int(np.clip(round(ez), 0, sm.shape[1] - 1))] > 0)
        dahi_atas = float(di_mata[-1]) if len(di_mata) else float(np.max(atas_tanpa))
        batas_atas = min(float(np.max(atas_tanpa)), dahi_atas + 0.12 * ex) + 0.8
        belakang_ = Z < z_blk - 3.0 * ex
        punggung = F[:, :, belakang_] > 0
        tinggi_punggung = float(Y[np.flatnonzero(punggung.any((0, 2)))[-1]]) if punggung.any() else 0.0
        if tinggi_punggung <= batas_atas + 0.8 * ex:
            potong = ((Z >= z_blk - 3.0 * ex) & (Z < ez - 0.3 * ex))[None, None, :]
            F = np.where(potong, np.minimum(F, batas_atas - Y[None, :, None]), F).astype(np.float32)
            atas_tanpa = np.minimum(atas_tanpa, batas_atas)        # pangkal telinga dilukis sebagai telinga
    info = {"ex": ex, "ey": ey + tepi, "ez": ez + tepi, "a": a_mata, "cx": cx + tepi,
            "z": kolom + tepi, "bawah": bawah + tepi, "puncak": atas_tanpa + tepi, "zn": zn + tepi,
            "telinga": None, "z_telinga": None, "mata_depan": mata_depan_, "lebar": a}
    if telinga.any():
        batas_t = (kolom > ez - 2.0 * ex) & (kolom < ez)
        if tonjol[batas_t].max(initial=0) > 1.0:
            z_t = float(kolom[batas_t][np.argmax(tonjol[batas_t])])
        else:
            z_t = ez - 0.9 * a_mata
        z_t = float(np.clip(z_t, ez - 1.7 * a_mata, ez - 0.35 * a_mata))
        dasar = float(np.interp(z_t, kolom, atas_tanpa))
        utuh = telinga.copy()
        for k in baik:                               # pangkal diperpanjang ke dalam kepala
            m = label == k
            for x in np.flatnonzero(m.any(0)):
                y0 = int(np.flatnonzero(m[:, x])[0])
                if pusat[k][1] > ey:
                    utuh[int(max(0, min(y0, dasar - 3))):y0, x] = True
        # pangkal daun menembus ke dalam tengkorak; tanpa ini daun melayang lalu terbuang sebagai serpih
        lebar_p = 2 * int(max(3, 0.5 * ex)) + 1
        utuh |= (cv2.dilate(telinga.astype(np.uint8), np.ones((3, lebar_p), np.uint8)) > 0) & \
                (cv2.dilate(proy.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        utuh = cv2.morphologyEx(utuh.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
        dua = _sdf(np.pad(utuh, tepi), 0.6).T                                  # (x, y)
        tebal = max(1.3, 0.15 * a_mata)
        miring = z_t + tepi - float(D.get("sapu_telinga", 0.35)) * np.maximum(
            np.abs(np.arange(nx) - tepi - cx) - 0.7 * a_mata, 0)
        lempeng = np.minimum(dua[:, :, None], tebal - np.abs(np.arange(nz)[None, None, :] - miring[:, None, None]))
        F = np.maximum(F, np.clip(lempeng, -3, 8)).astype(np.float32)
        info["telinga"] = dua
        info["z_telinga"] = (miring, tebal)
    info["foto"] = (skala, um, vm, skala_atas)
    return F, info


# ---------------------------------------------------------------- lukisan
def _ambil(img, u, v):
    return cv2.remap(img, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE).astype(np.float32)


def _isi_luar(img, rembes, susut):
    r = max(3, int(round(susut * max(img.shape[:2])))) | 1
    inti = cv2.erode(img[..., 3], np.ones((r, r), np.uint8))
    return rembes(np.dstack([img[..., :3], inti]))


def _hapus_telinga_samping(rgb, alfa, wajah, info, ukuran_kisi, tepi):
    """Telinga yang tergambar di foto samping dihapus dari tengkorak; telinga hanya ada pada lempengnya."""
    if info["telinga"] is None:
        return rgb
    nx, ny, nz = (a - 2 * tepi for a in ukuran_kisi)
    H, W = alfa.shape
    ez, ey, ex = info["ez"] - tepi, info["ey"] - tepi, info["ex"]
    topeng = np.zeros((H, W), np.uint8)
    for z, puncak in zip(info["z"] - tepi, info["puncak"] - tepi):
        if not (ez - 2.0 * ex < z < ez - 0.3 * ex):
            continue
        u = int((1 - z / nz) * W)
        v = int((1 - (puncak + 0.2 * ex) / ny) * H)
        if 0 <= u < W:
            cv2.circle(topeng, (u, max(0, v)), int(max(2, 0.45 * ex / ny * H)), 255, -1)
    sx, sy = wajah["samping"]
    cv2.circle(topeng, (int(sx * W), int(sy * H)), int(max(3, 0.6 * ex / ny * H)), 0, -1)
    if not topeng.any():
        return rgb
    return cv2.inpaint(np.ascontiguousarray(rgb), topeng, 7, cv2.INPAINT_TELEA)


def lukis(warna, P, N, info, wajah, foto, close, ukuran_kisi, tepi, rembes):
    """warna (h, w, 3) atlas; P posisi 3D (koordinat kisi) dan N normal tiap piksel atlas."""
    nx, ny, nz = (a - 2 * tepi for a in ukuran_kisi)
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    ex, ey, ez, a, cx = info["ex"], info["ey"], info["ez"], info["a"], info["cx"]
    bawah = np.interp(Z, info["z"], info["bawah"]).astype(np.float32)
    bobot_kepala = (_mulus((Z - (ez - 1.3 * a)) / (0.8 * a)) * _mulus((Y - (bawah - 2.5)) / 2.5)).astype(np.float32)
    # bahu dan leher yang lebih lebar daripada kepala tetap memakai warna badan
    lebar = np.interp(Z, info["z"], info["lebar"]).astype(np.float32)
    bobot_kepala *= 1 - _mulus((np.abs(X - cx) - 1.08 * lebar) / 2.0).astype(np.float32)
    di_telinga = np.zeros(X.shape, bool)
    if info["telinga"] is not None:
        miring, tebal = info["z_telinga"]
        dua = info["telinga"]
        ix = np.clip(np.round(X).astype(int), 0, dua.shape[0] - 1)
        iy = np.clip(np.round(Y).astype(int), 0, dua.shape[1] - 1)
        puncak = np.interp(Z, info["z"], info["puncak"])
        di_telinga = (dua[ix, iy] > -1.5) & (np.abs(Z - miring[ix]) < tebal + 1.2) & (Y > puncak - 0.5)
        bobot_kepala = np.maximum(bobot_kepala, di_telinga.astype(np.float32))
    if not (bobot_kepala > 0).any():
        return warna

    # foto samping (dipakai untuk kedua sisi, kepala simetris): mata ada di (ez, ey) menurut definisi
    samping = foto["kiri"]
    H, W = samping.shape[:2]
    isi_s = _isi_luar(samping, rembes, 0.028)
    if info.get("hapus_mata_samping"):               # mata cukup dari depan; yang di foto samping ditambal bulu
        mu, mv = wajah["samping"]
        lubang = np.zeros((H, W), np.uint8)
        cv2.ellipse(lubang, (int(mu * (W - 1)), int(mv * (H - 1))),
                    (max(3, int(0.8 * ex * W / nz)), max(3, int(0.65 * ex * H / ny))), 0, 0, 360, 255, -1)
        isi_s = cv2.inpaint(np.ascontiguousarray(isi_s, np.uint8), lubang, 4, cv2.INPAINT_TELEA)
    u = (1 - (Z - tepi + 0.5) / nz) * (W - 1)
    v = (1 - (Y - tepi + 0.5) / ny) * (H - 1)
    s_asli = _ambil(isi_s, u, v)
    s_kulit = _ambil(_hapus_telinga_samping(isi_s, samping[..., 3], wajah, info, ukuran_kisi, tepi), u, v)

    # foto wajah dekat: digeser dan diperbesar sehingga kedua matanya jatuh di (cx +- ex, ey)
    (x1, y1), (x2, y2), _ = wajah["close"]
    kc = (x2 - x1) / 2 / ex
    uc = (x1 + x2) / 2 + (X - cx) * kc
    vc = (y1 + y2) / 2 - (Y - ey) * kc
    c = _ambil(np.ascontiguousarray(close[..., :3]), uc, vc)
    hc, wc = close.shape[:2]
    # berlaku hanya bila foto depan (yang berlatar tembus) menyatakan titik itu memang badan hewan
    skala, um, vm, skala_atas = info["foto"]
    depan = foto["depan"]
    uf = um + (X - cx) / skala
    vf = vm - (Y - ey) / np.where(Y > ey, skala_atas, skala)
    rd = max(3, int(round(0.015 * max(depan.shape[:2])))) | 1
    alfa_d = cv2.erode(depan[..., 3], np.ones((rd, rd), np.uint8))
    tep = 0.05 * wc                                  # pinggir kotak close-up: garis bingkai, bukan hewan
    sah = (_ambil(alfa_d, uf, vf) > 200) & (uc > tep) & (uc < wc - tep) & (vc > tep) & (vc < hc - tep)
    sah = cv2.GaussianBlur(sah.astype(np.float32), (0, 0), 1.0) * sah

    hadap = N[..., 2] - (0.55 if info["mata_depan"] else 1.0) * np.abs(N[..., 0])
    w = _mulus((hadap + 0.15) / 0.32) * (N[..., 2] > -0.05)
    # sekitar mata: satu sumber saja, supaya tidak pernah ada mata bayangan
    pakai = 1.0 if info["mata_depan"] else 0.0
    for tanda in (-1, 1):
        jarak = np.sqrt((X - cx - tanda * ex) ** 2 + (Y - ey) ** 2 + 0.3 * (Z - ez) ** 2)
        campur = (1 - _mulus((jarak - 0.45 * ex) / (0.22 * ex))).astype(np.float32)
        w = w * (1 - campur) + pakai * campur
    # pipi dan sisi kepala yang jauh dari mata memakai foto samping (bulu asli sisi itu, bukan tepi close-up)
    w = w * (1 - _mulus((np.abs(X - cx) - 1.35 * ex) / (0.4 * ex)) * _mulus((np.abs(N[..., 0]) - 0.1) / 0.35))
    w = (w * sah).astype(np.float32)

    # warna kedua foto disamakan pada daerah peralihan
    peralihan = (bobot_kepala > 0.9) & (sah > 0.9) & (N[..., 2] > 0.2) & (N[..., 2] < 0.85)
    kali = np.ones(3, np.float32)
    if peralihan.sum() > 200:
        kali = np.clip((s_asli[peralihan].mean(0) + 6) / (c[peralihan].mean(0) + 6), 0.72, 1.18).astype(np.float32)
    c = c * (0.25 + 0.75 * kali)

    kulit = s_kulit * (1 - w[..., None]) + c * w[..., None]
    if di_telinga.any():
        d = _ambil(_isi_luar(depan, rembes, 0.02), uf, vf) * (0.25 + 0.75 * kali)
        muka = _mulus((N[..., 2] + 0.15) / 0.4)[..., None]
        daun = d * muka + (0.55 * d + 0.45 * s_asli) * (1 - muka)
        kulit = np.where(di_telinga[..., None], daun, kulit)
    g = bobot_kepala[..., None]
    return warna * (1 - g) + kulit * g


def tanpa_wajah(depan, wajah):
    """Foto depan untuk melukis BADAN: seluruh kepala (di atas dagu) dibuat tembus, supaya badan di belakang
    dan di bawah kepala tidak ikut bergambar mata, pipi, atau telinga."""
    (u1, v1), (u2, v2) = wajah["depan"]
    sep, um, vm = u2 - u1, (u1 + u2) / 2, (v1 + v2) / 2
    topeng = np.zeros(depan.shape[:2], np.uint8)
    topeng[:max(0, min(int(vm + 0.6 * sep), int(0.55 * len(topeng)))),
           max(0, int(um - 1.8 * sep)):max(0, int(um + 1.8 * sep))] = 255
    cv2.ellipse(topeng, (int(um), int(vm + 0.55 * sep)), (int(1.05 * sep), int(1.3 * sep)), 0, 0, 360, 255, -1)
    alfa = np.where(topeng > 0, 0, depan[..., 3]).astype(np.uint8)
    warna = depan[..., :3].copy()
    baris = np.flatnonzero(topeng.any(1))
    if len(baris):                       # dada di bawah potongan dicerminkan ke atas, sampai sekitar dagu
        y0 = int(baris[-1]) + 1
        for y in range(y0 - 1, max(int(vm + 0.9 * sep), 0), -1):
            asal = min(2 * y0 - y, len(depan) - 1)
            isi = (topeng[y] > 0) & (depan[y, :, 3] > 127) & (depan[asal, :, 3] > 127) & (topeng[asal] == 0)
            warna[y][isi] = depan[asal][isi, :3]
            alfa[y][isi] = 255
    return np.dstack([warna, alfa])
