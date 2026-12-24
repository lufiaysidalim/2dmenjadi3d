"""Inti 2D -> 3D: peta bentuk, medan volume, surface nets (quad), dan tekstur.

Sumbu 3D: x ke kanan, y ke atas, z ke arah depan (menghadap kamera).
Arah gambar tiap tampilan:
  depan    : apa adanya
  belakang : dilihat dari belakang (otomatis dicerminkan)
  kiri     : dilihat dari kiri, bagian depan objek ada di KANAN gambar
  kanan    : dilihat dari kanan, bagian depan objek ada di KIRI gambar
  atas     : dilihat dari atas, bagian depan objek ada di BAWAH gambar
  bawah    : dilihat dari bawah, bagian depan objek ada di ATAS gambar
"""

import cv2
import numpy as np
from scipy import ndimage, sparse
from scipy.spatial import cKDTree

import perkiraan
import pindai

PETA = 512      # resolusi peta 2D pada sisi terpanjang tampilan depan (bisa dinaikkan lewat "mutu")
M = 6           # margin kosong di sekeliling peta
PI4 = np.pi / 4

DEFAULT = dict(topologi="quad", poligon=5000, tebal=1.0, bulat=1.0, halus=4, mutu=512,
               kedalaman=0.5, relief=0.4, bagian=0.5, simetris=False, belakang="kira",
               tekstur=1024, tinggi_cm=20.0, putaran=10, metal=0.0, kasar=0.7, tembus=False)


# ---------------------------------------------------------------- persiapan 2D
def rapatkan(rgba, depth=None):
    ys, xs = np.nonzero(rgba[..., 3] > 127)
    if len(xs) < 50:
        raise ValueError("Ada tampilan yang kosong. Periksa hasil hapus background.")
    s = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    return rgba[s], (None if depth is None else depth[s])


def ubah_ukuran(a, w, h):
    mode = cv2.INTER_AREA if w < a.shape[1] else cv2.INTER_LINEAR
    return cv2.resize(a, (max(2, int(w)), max(2, int(h))), interpolation=mode)


def rembes(rgba):
    """Warna tepi objek diratakan keluar, supaya tekstur tidak berhalo."""
    solid = cv2.erode((rgba[..., 3] > 200).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if not solid.any():
        solid = rgba[..., 3] > 127
    _, (iy, ix) = ndimage.distance_transform_edt(~solid, return_indices=True)
    return rgba[..., :3][iy, ix]


def jarak_bertanda(mask):
    luar = ndimage.distance_transform_edt(~mask)
    dalam = ndimage.distance_transform_edt(mask)
    return np.where(mask, dalam - 0.5, 0.5 - luar).astype(np.float32)


def profil_baris(mask):
    """Penampang elips sepanjang tiap deretan piksel pada satu baris (0..1)."""
    def hitung(m):
        idx = np.broadcast_to(np.arange(m.shape[1]), m.shape)
        terakhir = np.maximum.accumulate(np.where(m, -1, idx), axis=1)
        return np.where(m, idx - terakhir, 0)
    kiri = hitung(mask).astype(np.float32)
    kanan = hitung(mask[:, ::-1])[:, ::-1].astype(np.float32)
    total = np.maximum(kiri + kanan - 1, 1)
    return np.sqrt(np.clip(4 * (kiri - 0.5) * (kanan - 0.5), 0, None)) / total * mask


def rentang_per_baris(mask):
    """Untuk tiap baris: kolom pertama dan terakhir (tepi piksel) yang terisi."""
    ada = mask.any(axis=1)
    awal = mask.argmax(axis=1).astype(np.float32)
    akhir = (mask.shape[1] - mask[:, ::-1].argmax(axis=1)).astype(np.float32)
    i = np.arange(len(ada))
    awal = np.interp(i, i[ada], awal[ada])
    akhir = np.interp(i, i[ada], akhir[ada])
    return (ndimage.gaussian_filter1d(awal, 1.2).astype(np.float32),
            ndimage.gaussian_filter1d(akhir, 1.2).astype(np.float32))


class Bentuk:
    """Semua peta 2D yang menentukan volume objek (satuan: piksel peta)."""

    def __init__(self, tampilan, p, datar=None, garis=None, relief=None):
        """datar: (setengah_tebal) untuk benda mekanik berbentuk lempeng."""
        depan = tampilan["depan"]
        sk = int(p.get("mutu", PETA)) / max(depan.shape[:2])
        self.W = W = max(8, round(depan.shape[1] * sk))
        self.H = H = max(8, round(depan.shape[0] * sk))
        besar = (H + 2 * M, W + 2 * M)

        mask = np.zeros(besar, bool)
        mask[M:-M, M:-M] = ubah_ukuran(depan[..., 3], W, H) > 127
        d = ndimage.distance_transform_edt(mask).astype(np.float32)
        jendela = int(2 * np.percentile(d[mask], 95)) | 1
        R = ndimage.maximum_filter(d, size=max(3, jendela))
        R = np.maximum(cv2.GaussianBlur(R, (0, 0), max(1.0, jendela / 4)), d)

        # --- kedalaman dari tampilan samping / atas ---
        samping = self._gabung_samping(tampilan, H)
        D = None if samping is None else samping.shape[1]
        atas = self._gabung_atas(tampilan, W, D)
        if D is None and atas is not None:
            D = atas.shape[0]

        bulat = float(p["bulat"])
        c = np.zeros(besar, np.float32)
        self.sdf_samping = self.sdf_atas = None
        if samping is not None:
            sm = np.zeros((H + 2 * M, D + 2 * M), bool)
            sm[M:-M, M:-M] = samping
            a, b = rentang_per_baris(sm)
            pusat = (a + b) / 2 - (D / 2 + M)
            prof = 1 - bulat * (1 - profil_baris(mask))
            half = ((b - a) / 2)[:, None] * prof
            c = np.repeat(pusat[:, None], W + 2 * M, axis=1).astype(np.float32)
            self.sdf_samping = jarak_bertanda(sm)
        if atas is not None:
            am = np.zeros((D + 2 * M, W + 2 * M), bool)
            am[M:-M, M:-M] = atas
            a, b = rentang_per_baris(am.T)
            half_atas = np.repeat(((b - a) / 2)[None, :], H + 2 * M, axis=0)
            if samping is None:
                prof = 1 - bulat * (1 - profil_baris(mask.T).T)
                half = half_atas * prof
                pusat = (a + b) / 2 - (D / 2 + M)
                c = np.repeat(pusat[None, :], H + 2 * M, axis=0).astype(np.float32)
            self.sdf_atas = jarak_bertanda(am)
        kira = p.get("kira") if datar is None else None
        khusus = None
        if kira and D is None and kira.get("bentuk") in ("putar", "kotak", "pipih"):
            khusus = perkiraan.bentuk_dasar(mask, d, kira["bentuk"], W, H)
        if khusus is not None:
            half = khusus.astype(np.float32)
            D = int(np.ceil(2 * max(half[mask].max(), 2))) + 2
        elif datar is not None:
            tepi_bulat = np.clip(d / max(datar * 0.35, 2.0), 0, 1)
            half = datar * np.sqrt(tepi_bulat * (2 - tepi_bulat)) * mask
            D = int(np.ceil(2 * datar)) + 2
        elif D is None:
            # tanpa foto samping: volume "dipompa", kontur dalam memisahkan bagian
            isi = pindai.pompa(mask, garis, float(p["bagian"]))
            lempeng = np.minimum(d, np.percentile(d[mask], 70)) * 0.8
            half = bulat * 0.95 * isi + (1 - bulat) * lempeng
            D = int(np.ceil(2 * max(half[mask].max(), 2))) + 2
        self.D = D

        tebal = float(p["tebal"])
        half = cv2.GaussianBlur(np.asarray(half, np.float32), (0, 0), 1.0) * tebal
        c = c * tebal

        # --- lekukan permukaan dari pemindaian bayangan ---
        tepi = np.clip(d / (0.05 * max(W, H)), 0, 1)
        tepi = tepi * tepi * (3 - 2 * tepi)
        amp = float(p["kedalaman"]) * 0.045 * min(W, H)
        rel = {"depan": np.zeros(besar, np.float32), "belakang": np.zeros(besar, np.float32)}
        ada = False
        for nama, peta in (relief or {}).items():
            k = cv2.resize(peta, (W, H), interpolation=cv2.INTER_LINEAR)
            if nama == "belakang":
                k = k[:, ::-1]
            penuh = np.zeros(besar, np.float32)
            penuh[M:-M, M:-M] = k
            rel[nama] = cv2.GaussianBlur(penuh, (0, 0), 0.8) * amp * tepi
            ada = True
        self.amp = amp if ada else 0.0

        zf = c + half + rel["depan"]
        zb = c - half - rel["belakang"]
        if kira and self.sdf_samping is None and kira.get("bentuk") == "badan":
            tambah = kira.get("tambah") or {}
            zf, zb = perkiraan.tambah_bentuk(zf, zb, mask, half, tambah, perkiraan.leher_v(mask[M:-M, M:-M]))
        sdf = jarak_bertanda(mask)
        if p["simetris"]:
            zf, zb, sdf = ((x + x[:, ::-1]) / 2 for x in (zf, zb, sdf))
            mask = sdf > 0
        # isi nilai di luar siluet dengan nilai tepi terdekat
        _, (iy, ix) = ndimage.distance_transform_edt(~mask, return_indices=True)
        self.zf = zf[iy, ix].astype(np.float32)
        self.zb = zb[iy, ix].astype(np.float32)
        self.sdf = sdf.astype(np.float32)
        self.mask = mask
        self.zmin = float(min(self.zb[mask].min(), -2))
        self.zmax = float(max(self.zf[mask].max(), 2))
        self.tebal = tebal

    def _gabung_samping(self, t, H):
        daftar = []
        for nama in ("kiri", "kanan"):
            if nama in t:
                a = t[nama][..., 3]
                if nama == "kanan":
                    a = a[:, ::-1]
                daftar.append(a)
        if not daftar:
            return None
        D = max(8, round(np.mean([a.shape[1] * H / a.shape[0] for a in daftar])))
        return np.mean([ubah_ukuran(a, D, H).astype(np.float32) for a in daftar], axis=0) > 127

    def _gabung_atas(self, t, W, D):
        daftar = []
        for nama in ("atas", "bawah"):
            if nama in t:
                a = t[nama][..., 3]
                if nama == "bawah":
                    a = a[::-1]
                daftar.append(a)
        if not daftar:
            return None
        if D is None:
            D = max(8, round(np.mean([a.shape[0] * W / a.shape[1] for a in daftar])))
        return np.mean([ubah_ukuran(a, W, D).astype(np.float32) for a in daftar], axis=0) > 127

    def medan(self, res):
        """Volume F[x,y,z] bernilai positif di dalam objek."""
        W, H = self.W, self.H
        zmin, zmax = self.zmin, self.zmax
        s = max(W, H, zmax - zmin) / res
        xs = np.arange(-W / 2 - 2 * s, W / 2 + 2 * s + 1e-3, s, dtype=np.float32)
        ys = np.arange(-H / 2 - 2 * s, H / 2 + 2 * s + 1e-3, s, dtype=np.float32)
        zs = np.arange(zmin - 2 * s, zmax + 2 * s + 1e-3, s, dtype=np.float32)

        def ambil(peta, kolom, baris):
            mx, my = np.meshgrid(kolom.astype(np.float32), baris.astype(np.float32))
            return cv2.remap(peta, mx, my, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)

        kolom = xs + W / 2 + M - 0.5
        baris = H / 2 - ys + M - 0.5
        sdf = ambil(self.sdf, kolom, baris).T          # [x, y]
        zf = ambil(self.zf, kolom, baris).T
        zb = ambil(self.zb, kolom, baris).T
        kurang = np.maximum(1.6 * s - (zf - zb), 0) / 2  # jaga tebal minimum
        zf, zb = zf + kurang, zb - kurang

        F = np.minimum(zf[:, :, None] - zs, zs - zb[:, :, None])
        np.minimum(F, sdf[:, :, None], out=F)
        kz = zs / self.tebal + self.D / 2 + M - 0.5
        if self.sdf_samping is not None:
            ss = ambil(self.sdf_samping, kz, baris)     # [y, z]
            np.minimum(F, (ss + self.amp + s)[None, :, :], out=F)
        if self.sdf_atas is not None:
            sa = ambil(self.sdf_atas, kolom, kz)        # [z, x]
            np.minimum(F, (sa.T + self.amp + s)[:, None, :], out=F)
        F = ndimage.gaussian_filter(F, 0.55)
        for sumbu in range(3):
            tepi = [slice(None)] * 3
            for i in (0, -1):
                tepi[sumbu] = i
                F[tuple(tepi)] = -s
        return F, np.array([xs[0], ys[0], zs[0]]), s


# ---------------------------------------------------------------- mesh
def _rapikan_voxel(F):
    """Hilangkan voxel yang hanya bersentuhan diagonal (penyebab mesh tidak rapat)."""
    for _ in range(20):
        berubah = False
        for u, v in ((0, 1), (0, 2), (1, 2)):
            g = np.moveaxis(F, (u, v), (0, 1))         # tampilan, bukan salinan
            i = g > 0
            a, b, c, d = i[:-1, :-1], i[1:, :-1], i[:-1, 1:], i[1:, 1:]
            for pola, isi1, isi2 in ((a & d & ~b & ~c, g[1:, :-1], g[:-1, 1:]),
                                     (b & c & ~a & ~d, g[:-1, :-1], g[1:, 1:])):
                if pola.any():
                    isi1[pola] = 1e-3
                    isi2[pola] = 1e-3
                    berubah = True
        if not berubah:
            break
    return F


def surface_nets(F):
    """Ekstraksi permukaan yang menghasilkan QUAD murni dan tertutup rapat."""
    isi = _rapikan_voxel(F) > 0
    sel = tuple(n - 1 for n in F.shape)
    total = sel[0] * sel[1] * sel[2]
    jumlah = np.zeros((total, 3))
    hitung = np.zeros(total)
    quads = []
    for sumbu in range(3):
        a, b = [slice(None)] * 3, [slice(None)] * 3
        a[sumbu], b[sumbu] = slice(0, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        idx = np.nonzero(isi[a] != isi[b])
        fa, fb = F[a][idx].astype(np.float64), F[b][idx].astype(np.float64)
        titik = np.stack(idx, 1).astype(np.float64)
        titik[:, sumbu] += fa / (fa - fb)
        u, v = (sumbu + 1) % 3, (sumbu + 2) % 3
        empat = []
        for du, dv in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
            c = [idx[0].copy(), idx[1].copy(), idx[2].copy()]
            c[u] += du
            c[v] += dv
            nomor = np.ravel_multi_index(c, sel)
            empat.append(nomor)
            hitung += np.bincount(nomor, minlength=total)
            for k in range(3):
                jumlah[:, k] += np.bincount(nomor, weights=titik[:, k], minlength=total)
        q = np.stack(empat, 1)
        balik = ~isi[a][idx]
        q[balik] = q[balik][:, ::-1]
        quads.append(q)
    quads = np.concatenate(quads)
    pakai, quads = np.unique(quads, return_inverse=True)
    quads = quads.reshape(-1, 4)
    return jumlah[pakai] / hitung[pakai, None], quads


def haluskan(v, quads, kali):
    """Penghalusan Taubin: menghilangkan tangga voxel tanpa menyusutkan bentuk."""
    if kali <= 0:
        return v
    i = quads.ravel()
    j = np.roll(quads, -1, axis=1).ravel()
    A = sparse.coo_matrix((np.ones(len(i) * 2), (np.r_[i, j], np.r_[j, i])),
                          shape=(len(v), len(v))).tocsr()
    A.data[:] = 1
    A = sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(int(kali)):
        v = v + 0.5 * (A @ v - v)
        v = v - 0.53 * (A @ v - v)
    return v


def bangun_mesh(bentuk, target_quad, halus, lapor=lambda teks, persen: None):
    res, terbaik = 72.0, None
    for putaran in range(6):
        lapor(f"Membentuk volume 3D (putaran {putaran + 1})...", 30 + putaran * 6)
        F, asal, s = bentuk.medan(res)
        v, q = surface_nets(F)
        if not len(q):
            res *= 1.6
            continue
        selisih = abs(len(q) - target_quad) / target_quad
        if terbaik is None or selisih < terbaik[0]:
            terbaik = (selisih, asal + v * s, q)
        baru = float(np.clip(res * np.sqrt(target_quad / len(q)), 8, 420))
        if selisih < 0.03 or abs(baru - res) < 0.5:
            break
        res = baru
    if terbaik is None:
        raise ValueError("Objek terlalu tipis untuk dijadikan 3D.")
    _, v, q = terbaik
    lapor("Menghaluskan lekukan...", 68)
    return haluskan(v, q, halus), q


def _cocok_siluet(v, q, mask2):
    """Persen kecocokan siluet depan mesh dengan siluet foto (IoU)."""
    pts = np.round(np.c_[v[:, 0], v[:, 1]][q]).astype(np.int32)
    gambar = np.zeros(mask2.shape, np.uint8)
    for empat in pts:
        cv2.fillConvexPoly(gambar, empat, 1)
    g = gambar > 0
    return 100 * np.count_nonzero(g & mask2) / max(np.count_nonzero(g | mask2), 1)


def sempurnakan(bentuk, v, q, putaran, lapor=lambda teks: None):
    """Cocokkan tepi mesh ke siluet foto utama, berulang-ulang.

    Penghalusan menyusutkan bagian tipis (jari, cakar, ujung telinga). Tiap putaran
    menarik verteks tepi kembali ke garis luar foto, lalu meratakan pergeserannya.
    Hasil: (v, dict(awal, akhir, putaran)).
    """
    W, H = bentuk.W, bentuk.H
    mask = bentuk.mask
    besar = cv2.resize(bentuk.sdf, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR) > 0
    ke_peta = lambda v: np.c_[v[:, 0] + W / 2 + M - 0.5, H / 2 - v[:, 1] + M - 0.5]
    skor = lambda v: _cocok_siluet(ke_peta(v) * 2 + 0.5, q, besar)

    kontur, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    kontur = np.concatenate([k[:, 0] for k in kontur]).astype(np.float64)
    halus_sdf = cv2.GaussianBlur(bentuk.sdf, (0, 0), 0.8)
    gy, gx = np.gradient(halus_sdf)

    i = q.ravel()
    j = np.roll(q, -1, axis=1).ravel()
    A = sparse.coo_matrix((np.ones(len(i) * 2), (np.r_[i, j], np.r_[j, i])), shape=(len(v), len(v))).tocsr()
    A.data[:] = 1
    A = sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    tri = segitigakan(v, q)

    awal = skor(v)
    terbaik, v_terbaik, diam, k = awal, v.copy(), 0, 0
    for k in range(1, int(putaran) + 1):
        nor = normal_verteks(v, tri)
        P = ke_peta(v)
        titik = [P[:, 1], P[:, 0]]
        d = ndimage.map_coordinates(halus_sdf, titik, order=1, mode="nearest")
        ax = ndimage.map_coordinates(gx, titik, order=1, mode="nearest")
        ay = ndimage.map_coordinates(gy, titik, order=1, mode="nearest")
        panjang = np.maximum(np.hypot(ax, ay), 1e-6)
        ke_dalam = np.c_[ax / panjang, ay / panjang]

        geser = np.zeros_like(P)
        luar = d < -0.2
        geser[luar] = ke_dalam[luar] * (-d[luar] * 0.8)[:, None]
        tepi = np.flatnonzero((np.abs(nor[:, 2]) < 0.5) & (np.abs(d) < 6))
        if len(tepi):
            geser[tepi] = ke_dalam[tepi] * (-d[tepi] * 0.5)[:, None]
            # arah sebaliknya: tiap titik garis luar menarik verteks tepi terdekat
            jarak, dekat = cKDTree(P[tepi]).query(kontur, distance_upper_bound=12)
            ada = np.isfinite(jarak)
            tarik = np.zeros((len(tepi), 2))
            banyak = np.zeros(len(tepi))
            np.add.at(tarik, dekat[ada], kontur[ada] - P[tepi][dekat[ada]])
            np.add.at(banyak, dekat[ada], 1)
            geser[tepi] += 0.6 * tarik / np.maximum(banyak, 1)[:, None]
        for _ in range(2):                              # ratakan pergeseran ke tetangga
            geser = 0.55 * geser + 0.45 * (A @ geser)
        panjang = np.linalg.norm(geser, axis=1, keepdims=True)
        geser *= np.minimum(1, 1.5 / np.maximum(panjang, 1e-9))
        v = v.copy()
        v[:, 0] += geser[:, 0]
        v[:, 1] -= geser[:, 1]
        lap = A @ v - v                                 # ratakan jarak antar verteks
        nor = normal_verteks(v, tri)
        v += 0.12 * (lap - (lap * nor).sum(1, keepdims=True) * nor)

        if k % 3 == 0 or k == putaran:
            nilai = skor(v)
            lapor(f"Menyempurnakan putaran {k} dari {int(putaran)}: siluet cocok {nilai:.2f}%")
            diam = diam + 1 if nilai < terbaik + 0.02 else 0
            if nilai > terbaik:
                terbaik, v_terbaik = nilai, v.copy()
            if diam >= 3:                               # sudah tidak membaik lagi
                break
        else:
            lapor(f"Menyempurnakan putaran {k} dari {int(putaran)}...")
    return v_terbaik, dict(awal=round(float(awal), 2), akhir=round(float(terbaik), 2), putaran=k)


def segitigakan(v, q):
    """Belah tiap quad pada diagonal yang lebih pendek."""
    d02 = np.sum((v[q[:, 0]] - v[q[:, 2]]) ** 2, 1)
    d13 = np.sum((v[q[:, 1]] - v[q[:, 3]]) ** 2, 1)
    a = np.where((d02 <= d13)[:, None, None],
                 q[:, [[0, 1, 2], [0, 2, 3]]], q[:, [[0, 1, 3], [1, 2, 3]]])
    return a.reshape(-1, 3)


def normal_verteks(v, tri):
    n = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])
    hasil = np.zeros_like(v)
    for k in range(3):
        for sudut in range(3):
            hasil[:, k] += np.bincount(tri[:, sudut], weights=n[:, k], minlength=len(v))
    return hasil / np.maximum(np.linalg.norm(hasil, axis=1, keepdims=True), 1e-12)


# ---------------------------------------------------------------- tekstur
# urutan petak di atlas 3 x 2
SISI = ["depan", "belakang", "kiri", "kanan", "atas", "bawah"]
ARAH = np.array([[0, 0, 1], [0, 0, -1], [-1, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0]])


def _peta_normal(rgb, kuat):
    T = rgb.shape[0]
    abu = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    tinggi = (abu - cv2.GaussianBlur(abu, (0, 0), T / 220)) / 255 * 5 * kuat
    tinggi = cv2.GaussianBlur(tinggi, (0, 0), 0.8)
    dx = cv2.Sobel(tinggi, cv2.CV_32F, 1, 0, scale=1 / 8)
    dy = cv2.Sobel(tinggi, cv2.CV_32F, 0, 1, scale=1 / 8)
    n = np.dstack([-dx, dy, np.ones_like(dx)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return (n * 127.5 + 127.5).round().astype(np.uint8)


def buat_atlas(tampilan, p):
    T = int(p["tekstur"])
    pad = 4
    isi = T - 2 * pad
    warna, alpha = {}, {}
    for nama, img in tampilan.items():
        warna[nama] = ubah_ukuran(rembes(img), isi, isi)
        alpha[nama] = ubah_ukuran(img[..., 3], isi, isi) > 127
    F, mf = warna["depan"], alpha["depan"]
    kira = p.get("kira")
    mode = p["belakang"]
    if mode == "kira":
        mode = kira["isi"] if kira else "perkiraan"
    dx = dy = serat = None
    v_leher = 0.0
    if kira:
        v_leher = perkiraan.leher_v(mf) if kira.get("bentuk") == "badan" else 0.0
        dx, dy, serat = perkiraan.detail(F, mf, kira, tampilan["depan"].shape[:2], v_leher)
    if serat is None:
        serat = np.zeros(mf.shape, np.float32)
    if "belakang" in warna:
        B = warna["belakang"]
    elif mode == "perkiraan":
        B = perkiraan.belakang(F, mf, kira or dict(tambah={}), v_leher, serat)[:, ::-1]
    elif mode == "perut":
        B = perkiraan.perut(F, mf, serat)[:, ::-1]
    else:
        B = F[:, ::-1].copy()
        if mode == "samar":
            B = cv2.GaussianBlur(B, (0, 0), isi / 70)
            B = (B * 0.82).astype(np.uint8)
        if mode == "polos":
            dasar = np.median(F[mf], axis=0)
            B = (ubah_ukuran(ubah_ukuran(B, 12, 12), isi, isi) * 0.35 + dasar * 0.65).astype(np.uint8)

    atlas = np.zeros((2 * T, 3 * T, 3), np.uint8)
    normal = np.zeros_like(atlas)
    for k, sisi in enumerate(SISI):
        asli = sisi in warna
        pasangan = {"kiri": "kanan", "kanan": "kiri"}.get(sisi)
        if asli:
            petak = warna[sisi]
        elif sisi == "belakang":
            petak = B
        elif pasangan in warna:                 # satu sisi difoto: cerminkan
            petak = warna[pasangan][:, ::-1]
        else:
            petak = np.full((isi, isi, 3), 128, np.uint8)   # tidak dipakai
        if asli:
            nm = _peta_normal(petak, float(p["relief"]))
        elif sisi == "belakang" and mode == "cermin":
            nm = _peta_normal(petak, float(p["relief"]) * 0.5)
        else:
            nm = np.full((isi, isi, 3), (128, 128, 255), np.uint8)
        if dx is not None:                  # corak bahan (pori, serat, sisik, dst.)
            balik = sisi == "belakang"
            nm = perkiraan.gabung_normal(nm, -dx[:, ::-1] if balik else dx, dy[:, ::-1] if balik else dy)
        y, x = (k // 3) * T, (k % 3) * T
        for tujuan, sumber in ((atlas, petak), (normal, nm)):
            tujuan[y:y + T, x:x + T] = cv2.copyMakeBorder(
                sumber, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    return atlas, normal


def _deret_per_baris(mask):
    """Titik tengah dan setengah lebar deretan objek untuk tiap piksel."""
    idx = np.broadcast_to(np.arange(mask.shape[1]), mask.shape)
    awal = np.maximum.accumulate(np.where(mask, -1, idx), axis=1) + 1
    akhir = mask.shape[1] - 2 - np.maximum.accumulate(
        np.where(mask[:, ::-1], -1, idx), axis=1)[:, ::-1]
    pusat, setengah = (awal + akhir) / 2, (akhir - awal + 1) / 2
    _, (iy, ix) = ndimage.distance_transform_edt(~mask, return_indices=True)
    return (pusat[iy, ix].astype(np.float32),
            cv2.GaussianBlur(setengah[iy, ix].astype(np.float32), (1, 7), 2))


def _terlihat(pusat, sumbu, tanda, sel):
    """Quad yang tidak tertutup bagian lain jika dilihat dari satu arah."""
    u, v = [k for k in range(3) if k != sumbu]
    iu = ((pusat[:, u] - pusat[:, u].min()) / sel).astype(int)
    iv = ((pusat[:, v] - pusat[:, v].min()) / sel).astype(int)
    tinggi = pusat[:, sumbu] * tanda
    buffer = np.full((iu.max() + 1, iv.max() + 1), -np.inf)
    np.maximum.at(buffer, (iu, iv), tinggi)
    return tinggi >= buffer[iu, iv] - 3 * sel


def petakan_uv(v, q, bentuk, ada, p):
    """Pilih sisi foto untuk tiap quad, lalu hitung UV per sudut."""
    n = np.cross(v[q[:, 2]] - v[q[:, 0]], v[q[:, 3]] - v[q[:, 1]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    W, H = bentuk.W, bentuk.H
    x, y, z = (v[q][..., k] for k in range(3))

    # posisi di peta depan, lalu tarik titik tepi sedikit ke dalam siluet
    kolom = np.clip(x + W / 2 + M - 0.5, 0, bentuk.sdf.shape[1] - 1)
    baris = np.clip(H / 2 - y + M - 0.5, 0, bentuk.sdf.shape[0] - 1)
    gy, gx = np.gradient(cv2.GaussianBlur(bentuk.sdf, (0, 0), 1.5))
    # Pinggiran "digulung": di luar 45 derajat dari depan, warna diambil lebih ke
    # dalam bagian tubuh itu sehingga tidak tertarik menjadi garis-garis.
    tengah_peta = (bentuk.zf + bentuk.zb) / 2
    pusat_x, lebar_x = _deret_per_baris(bentuk.mask)
    titik = [baris, kolom]
    cx = ndimage.map_coordinates(pusat_x, titik, order=0)
    setengah = ndimage.map_coordinates(lebar_x, titik, order=1)
    dz = np.abs(z - ndimage.map_coordinates(tengah_peta, titik, order=1)) / bentuk.tebal
    dx = kolom - cx
    sudut = np.arctan2(np.abs(dx), dz)
    gulung = np.minimum(sudut, PI4) + np.maximum(sudut - PI4, 0) * 0.3
    baru = cx + np.sign(dx) * np.minimum(np.hypot(dx, dz) * np.sin(gulung),
                                         np.maximum(setengah - 4, 0))
    xi = np.where(sudut > PI4, baru, kolom)
    yi = baris.copy()
    for _ in range(4):
        titik = [yi, xi]
        kurang = np.clip(4.0 - ndimage.map_coordinates(bentuk.sdf, titik, order=1), 0, 3)
        ax = ndimage.map_coordinates(gx, titik, order=1)
        ay = ndimage.map_coordinates(gy, titik, order=1)
        panjang = np.maximum(np.hypot(ax, ay), 1e-6)
        xi += kurang * ax / panjang
        yi += kurang * ay / panjang
    fx, fy = x + (xi - kolom), y - (yi - baris)

    # sisi depan atau belakang: menurut arah normal, atau posisi untuk dinding samping
    pusat = v[q].mean(axis=1)
    tengah = ndimage.map_coordinates(tengah_peta,
                                     [baris.mean(1), kolom.mean(1)], order=1)
    depan = n[:, 2] + 0.35 * np.sign(pusat[:, 2] - tengah) > 0
    sisi = np.where(depan, 0, 1)

    # sisi lain hanya dipakai jika benar-benar difoto (atau cermin kiri/kanan)
    sel = 1.5 * np.linalg.norm(v[q[:, 1]] - v[q[:, 0]], axis=1).mean()
    skor = np.where(depan, n[:, 2], -n[:, 2]) * 1.4
    samping = bool({"kiri", "kanan"} & ada)
    for nomor, nama, sumbu, tanda in ((2, "kiri", 0, -1), (3, "kanan", 0, 1),
                                      (4, "atas", 1, 1), (5, "bawah", 1, -1)):
        if not (nama in ada or (samping and sumbu == 0)):
            continue
        nilai = n[:, sumbu] * tanda
        pilih = (nilai > skor) & (nilai > 0.7) & _terlihat(pusat, sumbu, tanda, sel)
        sisi[pilih], skor[pilih] = nomor, nilai[pilih]

    zmin, zmax = v[:, 2].min(), v[:, 2].max()
    Dz = max(zmax - zmin, 1e-6)
    atas_y = (H / 2 - y) / H
    foto_y = (H / 2 - fy) / H
    u = np.stack([(fx + W / 2) / W, (W / 2 - fx) / W, (z - zmin) / Dz,
                  (zmax - z) / Dz, (x + W / 2) / W, (x + W / 2) / W])
    w = np.stack([foto_y, foto_y, atas_y, atas_y, (z - zmin) / Dz, (zmax - z) / Dz])
    nomor_quad = np.arange(len(q))
    u = np.clip(u[sisi, nomor_quad], 0, 1)
    w = np.clip(w[sisi, nomor_quad], 0, 1)

    T, pad = int(p["tekstur"]), 4
    au = ((sisi % 3)[:, None] * T + pad + u * (T - 2 * pad)) / (3 * T)
    av = ((sisi // 3)[:, None] * T + pad + w * (T - 2 * pad)) / (2 * T)
    return np.stack([au, av], axis=-1), sisi          # (quad, 4, 2)


