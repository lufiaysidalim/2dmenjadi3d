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


def _vektor_transformasi(nilai, panjang, nama):
    """Validasi vektor transformasi sebelum konversi ke float64."""
    a = np.asarray(nilai)
    if not (np.issubdtype(a.dtype, np.integer) or
            np.issubdtype(a.dtype, np.floating)):
        raise ValueError(f"{nama} harus berupa vektor numerik real.")
    if a.shape != (panjang,):
        raise ValueError(f"{nama} harus memiliki {panjang} elemen.")
    # Pemeriksaan pada dtype asal mencegah konversi kompleks/object diam-diam.
    if not np.isfinite(a).all():
        raise ValueError(f"{nama} harus berisi nilai finite.")
    try:
        hasil = a.astype(np.float64, copy=False)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{nama} berada di luar rentang float64.") from exc
    if not np.isfinite(hasil).all():
        raise ValueError(f"{nama} berada di luar rentang float64.")
    return hasil


def _validasi_hierarki(induk):
    """Validasi indeks parent rangka dan pastikan grafnya bebas siklus."""
    raw = np.asarray(induk)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError("hierarki rangka harus berupa vektor parent yang tidak kosong.")
    if not (np.issubdtype(raw.dtype, np.integer) or
            np.issubdtype(raw.dtype, np.floating)):
        raise ValueError("indeks parent rangka harus numerik real.")
    if not np.isfinite(raw).all():
        raise ValueError("indeks parent rangka harus finite.")
    if np.issubdtype(raw.dtype, np.floating) and not np.equal(raw, np.floor(raw)).all():
        raise ValueError("indeks parent rangka harus bilangan bulat.")
    # Periksa rentang pada tipe asal sebelum cast untuk menghindari overflow.
    n = len(raw)
    if np.any(raw < -1) or np.any(raw >= n):
        raise ValueError("indeks parent rangka berada di luar rentang.")
    parent = raw.astype(np.int64, copy=False)
    if np.any(parent == np.arange(n)):
        raise ValueError("sendi tidak boleh menjadi parent bagi dirinya sendiri.")

    # Status 0=belum dikunjungi, 1=sedang di jalur, 2=sudah selesai.
    status = np.zeros(n, dtype=np.uint8)
    for awal in range(n):
        if status[awal] == 2:
            continue
        jalur = []
        j = awal
        while j >= 0 and status[j] == 0:
            status[j] = 1
            jalur.append(j)
            j = int(parent[j])
        if j >= 0 and status[j] == 1:
            raise ValueError("hierarki rangka mengandung siklus.")
        for simpul in jalur:
            status[simpul] = 2
    return parent


def _matriks(t, q, s=(1, 1, 1)):
    """Bangun transformasi affine setelah validasi translasi, quaternion, dan skala."""
    t = _vektor_transformasi(t, 3, "translasi")
    q = _vektor_transformasi(q, 4, "quaternion")
    s = _vektor_transformasi(s, 3, "skala")
    # Norm dihitung setelah penskalaan agar tidak overflow pada quaternion besar.
    q_max = float(np.max(np.abs(q)))
    if q_max == 0.0:
        raise ValueError("quaternion tidak boleh bernilai nol.")
    q_stabil = q / q_max
    q_norm = float(np.linalg.norm(q_stabil))
    if not np.isfinite(q_norm) or q_norm == 0.0:
        raise ValueError("quaternion tidak valid.")
    q = q_stabil / q_norm
    if np.any(s == 0.0):
        raise ValueError("skala transformasi tidak boleh nol pada sumbu mana pun.")
    M = np.eye(4)
    M[:3, :3] = Rotation.from_quat(q).as_matrix() * s
    M[:3, 3] = t
    if not np.isfinite(M).all():
        raise ValueError("matriks transformasi menghasilkan nilai non-finite.")
    return M


def bekukan(m, nama, saat=0.5):
    """Model diam pada pose `nama`, pada bagian ke-`saat` (0..1) dari gerakannya.

    Hasil: (model tanpa rangka, daftar benda pendukung [(v, tri, warna)]).
    """
    rig = m["rig"]
    klip = next(k for k in rig["klip"] if k["nama"] == nama)
    i = int(round(np.clip(saat, 0, 1) * (len(klip["waktu"]) - 1)))
    pos = np.asarray(rig["pos"])
    induk = _validasi_hierarki(rig["induk"])
    J = len(induk)
    if pos.shape != (J, 3):
        raise ValueError("posisi sendi harus berbentuk (jumlah_sendi, 3).")
    if not np.issubdtype(pos.dtype, np.number) or np.iscomplexobj(pos) or not np.isfinite(pos).all():
        raise ValueError("posisi sendi harus numerik real dan finite.")
    G = [None] * J

    def global_(j):
        if G[j] is None:
            s = klip["skala"][i, j] if klip.get("skala") is not None else (1, 1, 1)
            lokal = _matriks(klip["geser"][i, j], klip["rot"][i, j], s)
            G[j] = lokal if induk[j] < 0 else global_(induk[j]) @ lokal
            if not np.isfinite(G[j]).all():
                raise ValueError("komposisi transformasi rangka berada di luar rentang numerik.")
        return G[j]

    kulit = np.array([global_(j) @ _matriks(-pos[j], (0, 0, 0, 1)) for j in range(J)])
    h = np.c_[m["v"], np.ones(len(m["v"]))]
    v = np.zeros((len(h), 3))
    for c in range(4):
        v += rig["bobot"][:, c, None] * np.einsum("nij,nj->ni", kulit[rig["idx"][:, c]], h)[:, :3]
    if not np.isfinite(v).all():
        raise ValueError("deformasi pose menghasilkan koordinat non-finite.")

    benda = []
    for nama_benda, b in rig["properti"].items():
        if nama_benda not in klip["properti"]:
            continue
        T = np.eye(4)
        if "induk" in b:
            T = global_(b["induk"]) @ _matriks(b["t"], b["q"])
        for bv, tri, warna, _, _ in b["bagian"]:
            bv_world = bv @ T[:3, :3].T + T[:3, 3]
            if not np.isfinite(T).all() or not np.isfinite(bv_world).all():
                raise ValueError(f"transformasi benda pendukung {nama_benda!r} tidak valid.")
            benda.append((bv_world, np.asarray(tri), warna))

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
