"""Unduhan per pose: GLB hanya berisi pose terpilih, atau model diam pada satu pose."""

import io
import zipfile

import numpy as np
from scipy.spatial.transform import Rotation

import export
import mesher


def saring(m, nama):
    """Salinan model yang hanya membawa animasi bernama `nama`."""
    rig = m.get("rig")
    if not rig or nama is None:
        return m
    return dict(m, rig=dict(rig, klip=[k for k in rig["klip"] if k["nama"] in nama]))


def _matriks(t, q, s=(1, 1, 1)):
    M = np.eye(4)
    M[:3, :3] = Rotation.from_quat(q).as_matrix() * np.asarray(s, float)
    M[:3, 3] = t
    return M


def bekukan(m, nama, saat=0.5):
    """Model diam pada pose `nama`, pada bagian ke-`saat` (0..1) dari gerakannya.

    Hasil: (model tanpa rangka, daftar benda pendukung [(v, tri, warna)]).
    """
    rig = m["rig"]
    klip = next(k for k in rig["klip"] if k["nama"] == nama)
    i = int(round(np.clip(saat, 0, 1) * (len(klip["waktu"]) - 1)))
    pos, induk = rig["pos"], rig["induk"]
    J = len(induk)
    G = [None] * J

    def global_(j):
        if G[j] is None:
            s = klip["skala"][i, j] if klip.get("skala") is not None else (1, 1, 1)
            lokal = _matriks(klip["geser"][i, j], klip["rot"][i, j], s)
            G[j] = lokal if induk[j] < 0 else global_(induk[j]) @ lokal
        return G[j]

    kulit = np.array([global_(j) @ _matriks(-pos[j], (0, 0, 0, 1)) for j in range(J)])
    h = np.c_[m["v"], np.ones(len(m["v"]))]
    v = np.zeros((len(h), 3))
    for c in range(4):
        v += rig["bobot"][:, c, None] * np.einsum("nij,nj->ni", kulit[rig["idx"][:, c]], h)[:, :3]

    benda = []
    for nama_benda, b in rig["properti"].items():
        if nama_benda not in klip["properti"]:
            continue
        T = np.eye(4)
        if "induk" in b:
            T = global_(b["induk"]) @ _matriks(b["t"], b["q"])
        for bv, tri, warna, _, _ in b["bagian"]:
            benda.append((bv @ T[:3, :3].T + T[:3, 3], np.asarray(tri), warna))

    muka = m["muka"]
    tri = muka if muka.shape[1] == 3 else mesher.segitigakan(v, muka)
    return dict(m, v=v, normal=mesher.normal_verteks(v, tri), rig=None), benda


def _obj(m, benda):
    isi = {}
    with zipfile.ZipFile(io.BytesIO(export.obj_zip(m))) as z:
        isi = {n: z.read(n) for n in z.namelist()}
    teks = isi["model.obj"].decode()
    mtl = isi["model.mtl"].decode()
    dasar, nt, nn = len(m["v"]), m["uv"].shape[0] * m["uv"].shape[1], len(m["v"])
    for k, (v, tri, warna) in enumerate(benda):
        mtl += f"newmtl benda{k}\nKd {warna[0]:.3f} {warna[1]:.3f} {warna[2]:.3f}\n"
        teks += f"o benda{k}\nusemtl benda{k}\n"
        teks += "".join("v %.6f %.6f %.6f\n" % tuple(a) for a in v)
        teks += "".join("f %d %d %d\n" % tuple(a + dasar + 1) for a in tri)
        dasar += len(v)
    isi["model.obj"], isi["model.mtl"] = teks.encode(), mtl.encode()
    return isi


def _gabung_segitiga(m, benda):
    """Satu mesh segitiga berisi badan dan benda pendukung (untuk STL dan PLY)."""
    tri, _ = export._segitiga(m)
    atlas, f = m["atlas"], m["muka"]
    _, pertama = np.unique(f.ravel(), return_index=True)
    uv = m["uv"].reshape(-1, 2)[pertama]
    x = np.clip((uv[:, 0] * atlas.shape[1]).astype(int), 0, atlas.shape[1] - 1)
    y = np.clip((uv[:, 1] * atlas.shape[0]).astype(int), 0, atlas.shape[0] - 1)
    v, t, c, geser = [m["v"]], [tri], [atlas[y, x]], len(m["v"])
    for bv, btri, warna in benda:
        v.append(bv)
        t.append(btri + geser)
        c.append(np.tile((np.clip(warna, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8), (len(bv), 1)))
        geser += len(bv)
    return np.concatenate(v), np.concatenate(t), np.concatenate(c)


def _stl(m, benda):
    v, tri, _ = _gabung_segitiga(m, benda)
    return export.stl(dict(m, v=v, muka=tri, uv=np.zeros((len(tri), 3, 2))))


def _ply(m, benda):
    if not benda:
        return export.ply(m)                  # tetap menyimpan quad asli
    v, tri, warna = _gabung_segitiga(m, benda)
    titik = np.zeros(len(v), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    titik["p"], titik["c"] = v, warna
    muka = np.zeros(len(tri), dtype=[("n", "u1"), ("i", "<i4", 3)])
    muka["n"], muka["i"] = 3, tri
    kepala = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        f"element face {len(tri)}\nproperty list uchar int vertex_indices\nend_header\n")
    return kepala.encode() + titik.tobytes() + muka.tobytes()


def unduhan(m, jenis, nama, saat):
    """jenis: glb/obj/stl/ply. nama: daftar pose terpilih. saat: {pose: 0..1}.

    Hasil: (isi file, akhiran nama file).
    """
    if jenis == "glb":
        return export.glb(saring(m, nama)), "glb"
    if not m.get("rig") or not nama:
        fungsi = dict(obj=export.obj_zip, stl=export.stl, ply=export.ply)[jenis]
        return fungsi(m), "zip" if jenis == "obj" else jenis
    wadah = io.BytesIO()
    with zipfile.ZipFile(wadah, "w", zipfile.ZIP_DEFLATED) as z:
        for n in nama:
            diam, benda = bekukan(m, n, saat.get(n, 0.5))
            if jenis == "obj":
                for berkas, data in _obj(diam, benda).items():
                    z.writestr(f"{n}/{berkas}" if len(nama) > 1 else berkas, data)
                continue
            data = (_stl if jenis == "stl" else _ply)(diam, benda)
            if len(nama) == 1:
                return data, f"{n}.{jenis}"
            z.writestr(f"{n}.{jenis}", data)
    return wadah.getvalue(), (f"{nama[0]}.zip" if len(nama) == 1 else "pose.zip")
