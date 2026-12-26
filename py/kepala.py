"""Tekstur kepala yang menyatu.

Badan diwarnai dengan memilih satu foto untuk tiap quad. Pada kepala cara itu meninggalkan petak-petak
berbatas tegas (foto samping biasanya lebih gelap dan letaknya sedikit bergeser). Di sini warna kepala
dilukis ulang per titik permukaan: foto depan, belakang, dan samping dicampur menurut arah permukaan,
nada warnanya disamakan, lalu disimpan pada petak atlas tersendiri. Foto close-up wajah (kotak 7 pada
lembar 12 kotak) dipakai untuk mempertajam wajah."""

import cv2
import numpy as np
from scipy import ndimage

import lembar
import wajah

PETAK = 4                # petak atlas "atas", dipakai bila tidak ada foto tampak atas
TINGGI_SELIMUT = 0.66    # bagian petak untuk selimut silinder; sisanya untuk ubun-ubun


def _halus(a, b, t):
    t = np.clip((t - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- foto close-up wajah
def tempel_dekat(depan, mask, asal, dekat):
    """Pertajam wajah pada petak depan (isi x isi) dengan foto close-up.

    asal: dict(cx, mata, mulut, R) wajah pada petak depan (piksel petak, sx dan sy boleh berbeda).
    Nada warna tetap dari foto depan; yang diambil dari close-up hanya detailnya."""
    rinci = wajah.cari_dekat(dekat)
    if rinci is None:
        return depan
    isi = depan.shape[0]
    # skala petak depan: mendatar dan tegak tidak sama karena foto diregangkan menjadi persegi
    kx = asal["Rx"] / rinci["R"]
    ky = kx * asal["sy"] / asal["sx"]
    mata_t = (asal["mata"] + asal["mulut"]) / 2
    mata_d = (rinci["mata"] + rinci["mulut"]) / 2
    M = np.float32([[kx, 0, asal["cx"] - kx * rinci["cx"]], [0, ky, mata_t - ky * mata_d]])

    lebar = int(5 * asal["Rx"])
    tinggi = int(lebar * asal["sy"] / asal["sx"])
    x0 = int(np.clip(asal["cx"] - lebar / 2, 0, isi - 2))
    y0 = int(np.clip(mata_t - tinggi * 0.55, 0, isi - 2))
    x1, y1 = min(isi, x0 + lebar), min(isi, y0 + tinggi)
    Mk = M.copy()
    Mk[:, 2] -= (x0, y0)
    kecil = dekat[..., :3]
    if kx < 0.6:                                   # perkecil dulu supaya tidak bergerigi
        kecil = cv2.GaussianBlur(kecil, (0, 0), 0.4 / kx)
    lengkung = cv2.warpAffine(kecil, Mk, (x1 - x0, y1 - y0), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
    lama = depan[y0:y1, x0:x1]

    # luruskan lagi: cocokkan gambarnya sendiri (mata, hidung, mulut) pada ukuran kecil
    f = min(1.0, 160 / max(lama.shape[:2]))
    a = cv2.resize(cv2.cvtColor(lama, cv2.COLOR_RGB2GRAY), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    b = cv2.resize(cv2.cvtColor(lengkung, cv2.COLOR_RGB2GRAY), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]].astype(np.float32)
    elips = np.hypot((xx / f + x0 - asal["cx"]) / (1.0 * asal["Rx"]),
                     (yy / f + y0 - mata_t) / (1.3 * asal["Rx"] * asal["sy"] / asal["sx"]))
    geser = np.eye(2, 3, dtype=np.float32)
    try:
        _, geser = cv2.findTransformECC(a, b, geser, cv2.MOTION_AFFINE,
                                        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5),
                                        (elips < 1).astype(np.uint8), 5)
        ubah = np.abs(geser[:, :2] - np.eye(2)).max()
        if ubah > 0.18 or np.abs(geser[:, 2]).max() > 0.2 * asal["Rx"] * f:
            geser = np.eye(2, 3, dtype=np.float32)          # hasil tidak masuk akal
    except cv2.error:
        pass
    geser[:, 2] /= f
    lengkung = cv2.warpAffine(lengkung, geser, (x1 - x0, y1 - y0),
                              flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)

    # latar foto close-up (garis rahang / telinganya tidak persis sama) tidak boleh ikut ditempel
    orang = lembar.alpha(dekat)
    if orang is not None:
        orang = cv2.warpAffine(orang, Mk, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
        orang = cv2.warpAffine(orang, geser, (x1 - x0, y1 - y0),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        e = max(3, int(asal["Rx"] / 8)) | 1
        orang = cv2.erode((orang > 127).astype(np.float32), np.ones((e, e), np.uint8))

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    elips = np.hypot((xx - asal["cx"]) / (1.25 * asal["Rx"]),
                     (yy - mata_t) / (1.55 * asal["Rx"] * asal["sy"] / asal["sx"]))
    bobot = 1 - _halus(0.75, 1.05, elips)
    bobot *= cv2.erode(mask[y0:y1, x0:x1].astype(np.float32), np.ones((5, 5), np.uint8))
    if orang is not None:
        bobot *= orang
    bobot = cv2.GaussianBlur(bobot, (0, 0), max(1.0, asal["Rx"] / 12)) * (mask[y0:y1, x0:x1] > 0)
    s = max(1.0, asal["Rx"] / 5)
    lama_f, baru_f = lama.astype(np.float32), lengkung.astype(np.float32)
    gabung = baru_f - cv2.GaussianBlur(baru_f, (0, 0), s) + cv2.GaussianBlur(lama_f, (0, 0), s)
    hasil = depan.copy()
    hasil[y0:y1, x0:x1] = np.clip(lama_f + (gabung - lama_f) * bobot[..., None], 0, 255).astype(np.uint8)
    return hasil


# ---------------------------------------------------------------- lukisan kepala
def _garis_leher(bentuk, tepi_m):
    """Baris bahu (koordinat mesh, y ke bawah): tempat kepala berakhir."""
    wj = bentuk.wajah
    jarak = wj["mulut"] - wj["mata"]
    kolom = int(wj["cx"] + bentuk.W / 2 + tepi_m)

    def lebar(y):
        garis = bentuk.mask[int(np.clip(y + bentuk.H / 2 + tepi_m, 0, len(bentuk.mask) - 1))]
        if not garis[kolom]:
            return 0
        kiri, kanan = kolom, kolom
        while kiri > 0 and garis[kiri - 1]:
            kiri -= 1
        while kanan < len(garis) - 1 and garis[kanan + 1]:
            kanan += 1
        return kanan - kiri + 1

    ys = np.arange(wj["mulut"] + 0.5 * jarak, wj["mulut"] + 4 * jarak, 1.0)
    ls = np.array([lebar(y) for y in ys])
    leher = int(np.argmin(np.where(ls > 0, ls, 10 ** 9)[: max(4, len(ys) * 2 // 3)]))
    lebih = np.flatnonzero(ls[leher:] > 1.6 * ls[leher])
    return float(ys[leher + lebih[0]] if len(lebih) else ys[leher] + jarak)


def _normal_halus(v, q, kali=6):
    n = np.cross(v[q[:, 2]] - v[q[:, 0]], v[q[:, 3]] - v[q[:, 1]])
    nv = np.zeros_like(v)
    for k in range(4):
        np.add.at(nv, q[:, k], n)
    tepi = np.concatenate([q[:, [k, (k + 1) % 4]] for k in range(4)])
    jumlah = np.maximum(np.bincount(tepi[:, 0], minlength=len(v)), 1)
    for _ in range(kali):
        nv /= np.maximum(np.linalg.norm(nv, axis=1, keepdims=True), 1e-12)
        rata = np.stack([np.bincount(tepi[:, 0], weights=nv[tepi[:, 1], k], minlength=len(v))
                         for k in range(3)], axis=1) / jumlah[:, None]
        nv = 0.4 * nv + 0.6 * rata
    return nv / np.maximum(np.linalg.norm(nv, axis=1, keepdims=True), 1e-12)


def _rentang_baris(alfa):
    """Kolom pertama dan terakhir objek pada tiap baris petak."""
    ada = alfa.any(axis=1)
    a = np.argmax(alfa, axis=1).astype(np.float32)
    b = (alfa.shape[1] - 1 - np.argmax(alfa[:, ::-1], axis=1)).astype(np.float32)
    i = np.arange(len(alfa))
    return np.interp(i, i[ada], a[ada]), np.interp(i, i[ada], b[ada])


def _tanpa_tepi(foto, alfa, ukuran):
    """Warna pinggir siluet (sisa latar, pendar) diganti warna tepat di sebelah dalamnya.

    ukuran: (tinggi, lebar) foto aslinya; pinggiran yang dibuang kira-kira 2 piksel foto asli."""
    ky, kx = (int(round(2 * foto.shape[k] / ukuran[k])) * 2 + 1 for k in (0, 1))
    dalam = cv2.erode(alfa.astype(np.uint8), np.ones((ky, kx), np.uint8)) > 0
    if not dalam.any():
        return foto
    _, (iy, ix) = ndimage.distance_transform_edt(~dalam, return_indices=True)
    return np.where(dalam[..., None], foto, foto[iy, ix])


def _sampel(foto, u, v):
    mx = (u * (foto.shape[1] - 1)).astype(np.float32)
    my = (v * (foto.shape[0] - 1)).astype(np.float32)
    return cv2.remap(foto, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)


def lukis(bentuk, v, q, uv, sisi, warna, alfa, asli, atlas, normal, p, tepi_m, peta_normal):
    """Ganti warna quad kepala dengan lukisan campuran. uv, atlas, normal diubah di tempat."""
    wj = bentuk.wajah
    if not wj or "atas" in warna or "belakang" not in warna or not ({"kiri", "kanan"} & set(warna)):
        return
    W, H = bentuk.W, bentuk.H
    bahu = _garis_leher(bentuk, tepi_m)
    pusat = v[q].mean(axis=1)
    kepala = (-pusat[:, 1] < bahu) & (np.abs(pusat[:, 0] - wj["cx"]) < 3.2 * wj["R"])
    if kepala.sum() < 100:
        return
    nv = _normal_halus(v, q)
    iq = np.flatnonzero(kepala)
    sudut = v[q[iq]]                                     # (n, 4, 3)
    T, pad = int(p["tekstur"]), 4
    isi = T - 2 * pad

    # --- letak tiap sudut pada petak: selimut silinder + tudung planar untuk ubun-ubun
    zs = v[q[iq].ravel(), 2]
    cx, cz = wj["cx"], float((np.percentile(zs, 3) + np.percentile(zs, 97)) / 2)
    y_atas, y_bawah = sudut[..., 1].max(), sudut[..., 1].min()
    ubun = (nv[q[iq]].mean(axis=1)[:, 1] > 0.72) & (-pusat[iq, 1] < wj["mata"])
    sd = np.arctan2(sudut[..., 0] - cx, sudut[..., 2] - cz)
    sd = sd + 2 * np.pi * np.round((sd[:, :1] - sd) / (2 * np.pi))     # satu quad tidak terbelah
    lebih = 0.3
    tu = (sd + np.pi + lebih) / (2 * np.pi + 2 * lebih)
    tv = (y_atas - sudut[..., 1]) / max(y_atas - y_bawah, 1e-6) * TINGGI_SELIMUT
    if ubun.any():
        rx = np.abs(sudut[ubun][..., 0] - cx).max() + 1e-6
        rz = np.abs(sudut[ubun][..., 2] - cz).max() + 1e-6
        r = max(rx, rz)
        sisi_tudung = 1 - TINGGI_SELIMUT - 0.03
        tu[ubun] = 0.01 + (sudut[ubun][..., 0] - cx + r) / (2 * r) * sisi_tudung
        tv[ubun] = TINGGI_SELIMUT + 0.02 + (sudut[ubun][..., 2] - cz + r) / (2 * r) * sisi_tudung
    tu, tv = np.clip(tu, 0, 1), np.clip(tv, 0, 1)

    # --- titik dan normal 3D untuk tiap piksel petak (affine per quad)
    titik = np.stack([tu * (isi - 1), tv * (isi - 1)], axis=-1)
    A = np.concatenate([titik, np.ones((*titik.shape[:2], 1))], axis=-1)          # (n, 4, 3)
    nilai = np.concatenate([sudut, nv[q[iq]]], axis=-1)                           # (n, 4, 6)
    AtA = np.einsum("nki,nkj->nij", A, A) + np.eye(3) * 1e-6
    koef = np.linalg.solve(AtA, np.einsum("nki,nkj->nij", A, nilai))              # (n, 3, 6)
    nomor = np.full((isi, isi), -1, np.int32)
    for k, pt in enumerate(np.round(titik * 16).astype(np.int32)):
        cv2.fillConvexPoly(nomor, pt, int(k), cv2.LINE_8, 4)
    ada = nomor >= 0
    ys_, xs_ = np.nonzero(ada)
    k_ = nomor[ada]
    hasil6 = (koef[k_, 0] * xs_[:, None] + koef[k_, 1] * ys_[:, None] + koef[k_, 2]).astype(np.float32)
    # isi celah dengan piksel terdekat
    _, (iy, ix) = ndimage.distance_transform_edt(~ada, return_indices=True)
    peta = np.zeros((isi, isi, 6), np.float32)
    peta[ys_, xs_] = hasil6
    peta = peta[iy, ix]
    x, y, z = peta[..., 0], peta[..., 1], peta[..., 2]
    nm = peta[..., 3:]
    nm /= np.maximum(np.linalg.norm(nm, axis=2, keepdims=True), 1e-6)
    nx, ny, nz = nm[..., 0], nm[..., 1], nm[..., 2]

    # --- ambil warna dari tiap foto
    v_foto = np.clip((H / 2 - y) / H, 0, 1)
    depan = _sampel(_tanpa_tepi(warna["depan"], alfa["depan"], asli["depan"].shape),
                    np.clip((x + W / 2) / W, 0, 1), v_foto)
    belakang = _sampel(_tanpa_tepi(warna["belakang"], alfa["belakang"], asli["belakang"].shape),
                       np.clip((W / 2 - x) / W, 0, 1), v_foto)
    # rentang depan-belakang kepala pada tiap ketinggian, supaya foto samping pas pada siluetnya
    kotak_y = np.linspace(y_bawah, y_atas, 48)
    pts = v[np.unique(q[iq])]
    pts = pts[np.abs(pts[:, 0] - cx) < 1.6 * wj["R"]]
    ik = np.clip(np.round((pts[:, 1] - y_bawah) / max(y_atas - y_bawah, 1e-6) * 47).astype(int), 0, 47)
    lo, hi = np.full(48, np.inf), np.full(48, -np.inf)
    np.minimum.at(lo, ik, pts[:, 2])
    np.maximum.at(hi, ik, pts[:, 2])
    ok = np.isfinite(lo)
    zlo, zhi = np.interp(y, kotak_y[ok], lo[ok]), np.interp(y, kotak_y[ok], hi[ok])
    letak = np.clip((z - zlo) / np.maximum(zhi - zlo, 1e-3), 0, 1)
    samping = {}
    for nama, arah in (("kiri", letak), ("kanan", 1 - letak)):
        sumber = nama if nama in warna else ("kanan" if nama == "kiri" else "kiri")
        foto, al = warna[sumber], alfa[sumber]
        a, b = _rentang_baris(al)
        foto = _tanpa_tepi(foto, al, asli[sumber].shape)
        if sumber != nama:                               # dicerminkan
            foto, a, b = foto[:, ::-1], isi - 1 - b, isi - 1 - a
        baris = np.clip(np.round(v_foto * (isi - 1)).astype(int), 0, isi - 1)
        kolom = a[baris] + 1 + arah * np.maximum(b[baris] - a[baris] - 2, 0)
        samping[nama] = _sampel(foto, kolom / (isi - 1), v_foto)
    kiri = (nx < 0)[..., None]
    sisi_warna = np.where(kiri, samping["kiri"], samping["kanan"])

    wf = np.clip(nz + 0.08, 0, 1) ** 4
    wb = np.clip(-nz + 0.08, 0, 1) ** 4
    ws = np.clip(np.abs(nx) - 0.12, 0, 1) ** 3 * 1.6
    rw = wajah.koordinat(wj, x, -y)[2]
    di_muka = _halus(-0.3 * wj["R"], 0.3 * wj["R"], z - cz)      # 0 = belakang kepala, 1 = depan
    muka = (1 - _halus(0.9, 1.3, rw)) * di_muka          # wajah selalu dari foto depan
    wf = wf + muka * 3
    ws = ws * (1 - muka)
    # dekat bahu kembali sama dengan badan (depan / belakang saja) supaya sambungannya halus
    bawah = _halus(bahu - 0.35 * (bahu - wj["mulut"]), bahu, -y)
    ws = ws * (1 - bawah)
    wf = wf + bawah * di_muka
    wb = wb + bawah * (1 - di_muka)

    # --- samakan nada warna foto samping dan belakang dengan foto depan
    def sama(sumber, acuan, pilih):
        if pilih.sum() < 200:
            return sumber
        g = np.median(acuan[pilih], axis=0) / np.maximum(np.median(sumber[pilih], axis=0), 1)
        return sumber * np.clip(g, 0.82, 1.22)

    sisi_warna = sama(sisi_warna, depan, ada & (nz > 0.3) & (nz < 0.8) & (np.abs(ny) < 0.5))
    belakang = sama(belakang, sisi_warna, ada & (nz < -0.3) & (nz > -0.8) & (np.abs(ny) < 0.5))
    jumlah = np.maximum(wf + wb + ws, 1e-6)
    cat = (depan * wf[..., None] + belakang * wb[..., None] + sisi_warna * ws[..., None]) / jumlah[..., None]
    cat = np.clip(cat, 0, 255).astype(np.uint8)

    yy, xx = (PETAK // 3) * T, (PETAK % 3) * T
    atlas[yy:yy + T, xx:xx + T] = cv2.copyMakeBorder(cat, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    normal[yy:yy + T, xx:xx + T] = cv2.copyMakeBorder(peta_normal(cat, float(p["relief"]) * 0.35),
                                                      pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    au = ((PETAK % 3) * T + pad + tu * (isi - 1) + 0.5) / (3 * T)
    av = ((PETAK // 3) * T + pad + tv * (isi - 1) + 0.5) / (2 * T)
    uv[iq] = np.stack([au, av], axis=-1)
