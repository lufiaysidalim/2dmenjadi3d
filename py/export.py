"""Ekspor GLB, OBJ (quad asli), STL (cetak 3D) dan PLY (warna verteks)."""

import io
import json
import struct
import zipfile

import cv2
import numpy as np


def _gambar(rgb, ekstensi, opsi=()):
    ok, data = cv2.imencode(ekstensi, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), list(opsi))
    if not ok:
        raise ValueError("Gagal menyimpan tekstur.")
    return data.tobytes()


def _pilih_diagonal_quad(vertices, muka):
    """Pilih diagonal quad berdasarkan validitas dua segitiga, bukan panjang saja.

    Untuk quad cekung, diagonal terpendek dapat berada di luar poligon dan
    menghasilkan segitiga terbalik. Kandidat dinilai dari luas minimum,
    konsistensi normal, dan panjang diagonal. Bila keduanya terlipat (mis.
    quad silang/non-planar ekstrem), pilih kandidat paling stabil; audit mesh
    tetap menjadi sumber peringatan dan tidak dihapus oleh fungsi ini.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(muka, dtype=np.int64)
    p = v[f]  # (N,4,3)
    pola02 = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    pola13 = np.array([[0, 1, 3], [1, 2, 3]], dtype=np.int64)
    hasil = np.zeros(len(f), dtype=bool)  # True = diagonal 1-3
    skala = np.maximum(np.max(np.linalg.norm(
        p[:, :, None, :] - p[:, None, :, :], axis=-1), axis=(1, 2)), 1e-15)
    for pilih, pola in ((False, pola02), (True, pola13)):
        tri = p[:, pola, :]
        n = np.cross(tri[:, :, 1] - tri[:, :, 0],
                     tri[:, :, 2] - tri[:, :, 0])
        area2 = np.linalg.norm(n, axis=-1)
        cosine = np.sum(n[:, 0] * n[:, 1], axis=-1) / np.maximum(
            area2[:, 0] * area2[:, 1], 1e-30)
        valid = (np.all(area2 > (skala[:, None] ** 2 * 1e-12), axis=1)
                 & (cosine >= -1e-6))
        score = (np.minimum(area2[:, 0], area2[:, 1]) / (skala ** 2)
                 + np.clip(cosine, -1, 1) * 0.25)
        if not pilih:
            skor02, valid02 = score, valid
        else:
            # Diagonal 1-3 dipilih jika satu-satunya kandidat valid, atau
            # jika kedua kandidat valid/tidak valid tetapi skornya lebih baik.
            hasil = np.where(valid & ~valid02, True,
                             np.where(valid02 & ~valid, False, score > skor02))
    return hasil


def _segitiga(m):
    """Kembalikan (indeks verteks, uv per sudut) dengan diagonal quad tervalidasi."""
    muka, uv = m["muka"], m["uv"]
    if muka.shape[1] == 3:
        return muka, uv
    pilih13 = _pilih_diagonal_quad(m["v"], muka)
    pola = np.where(pilih13[:, None, None],
                    np.array([[0, 1, 3], [1, 2, 3]]),
                    np.array([[0, 1, 2], [0, 2, 3]]))
    i = np.arange(len(muka))[:, None, None]
    return muka[i, pola].reshape(-1, 3), uv[i, pola].reshape(-1, 3, 2)


def _normal_sudut(m):
    """Normal per sudut segitiga dari m["normal_sudut"], mengikuti pembelahan quad yang sama."""
    ns = m.get("normal_sudut")
    if ns is None:
        return None
    if m["muka"].shape[1] == 3:
        return ns.reshape(-1, 3)
    pola = np.where(_pilih_diagonal_quad(m["v"], m["muka"])[:, None, None],
                    np.array([[0, 1, 3], [1, 2, 3]]), np.array([[0, 1, 2], [0, 2, 3]]))
    return ns[np.arange(len(ns))[:, None, None], pola].reshape(-1, 3)


def glb(m):
    tri, uv = _segitiga(m)
    sisi = m["sisi"] if m["muka"].shape[1] == 3 else np.repeat(m["sisi"], 2)
    # verteks dipisah hanya di sambungan tekstur (petak atau koordinat UV berbeda)
    kunci = np.c_[tri.ravel(), np.repeat(sisi, 3), np.round(uv.reshape(-1, 2) * 65535)].astype(np.int64)
    sudut = _normal_sudut(m)                         # opsional: tepi tajam per muka
    if sudut is not None:
        kunci = np.c_[kunci, np.round(sudut * 511).astype(np.int64)]
    _, pertama, indeks = np.unique(kunci, axis=0, return_index=True, return_inverse=True)
    asal = tri.ravel()[pertama]
    pos = m["v"][asal].astype("<f4")
    nor = (m["normal"][asal] if sudut is None else sudut[pertama]).astype("<f4")
    tex = uv.reshape(-1, 2)[pertama].astype("<f4")
    idx = indeks.ravel().astype("<u4")
    # tepi polygon dalam nomor verteks GLB (untuk tampilan garis)
    peta = np.zeros(len(m["v"]), np.uint32)
    peta[asal] = np.arange(len(asal), dtype=np.uint32)
    m["garis_glb"] = peta[m["tepi"]].ravel().astype("<u4")

    blob, views = bytearray(), []

    def tambah(data, target=None):
        while len(blob) % 4:
            blob.append(0)
        view = dict(buffer=0, byteOffset=len(blob), byteLength=len(data))
        if target:
            view["target"] = target
        views.append(view)
        blob.extend(data)
        return len(views) - 1

    akses = [
        dict(bufferView=tambah(pos.tobytes(), 34962), componentType=5126, count=len(pos),
             type="VEC3", min=pos.min(0).tolist(), max=pos.max(0).tolist()),
        dict(bufferView=tambah(nor.tobytes(), 34962), componentType=5126, count=len(nor), type="VEC3"),
        dict(bufferView=tambah(tex.tobytes(), 34962), componentType=5126, count=len(tex), type="VEC2"),
        dict(bufferView=tambah(idx.tobytes(), 34963), componentType=5125, count=len(idx), type="SCALAR"),
    ]
    dasar = tambah(_gambar(m["atlas"], ".jpg", (cv2.IMWRITE_JPEG_QUALITY, 93)))
    relief = tambah(_gambar(m["peta_normal"], ".png"))

    rig = m.get("rig")
    if rig:
        sambungan = tambah(rig["idx"][asal].astype("u1").tobytes(), 34962)
        assert len(rig["nama"]) <= 256
        berat = tambah(rig["bobot"][asal].astype("<f4").tobytes(), 34962)
        akses += [dict(bufferView=sambungan, componentType=5121, count=len(pos), type="VEC4"),
                  dict(bufferView=berat, componentType=5126, count=len(pos), type="VEC4")]

    p = m["param"]
    bahan = dict(
        name="bahan",
        pbrMetallicRoughness=dict(baseColorTexture=dict(index=0),
                                  metallicFactor=float(p["metal"]),
                                  roughnessFactor=float(p["kasar"])),
        normalTexture=dict(index=1))
    if p["tembus"]:
        bahan["alphaMode"] = "BLEND"
        bahan["pbrMetallicRoughness"]["baseColorFactor"] = [1, 1, 1, 0.5]
    gltf = dict(
        asset=dict(version="2.0", generator="Gambar3D"),
        scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0, name="model")],
        meshes=[dict(primitives=[dict(attributes=dict(POSITION=0, NORMAL=1, TEXCOORD_0=2),
                                      indices=3, material=0)])],
        materials=[bahan],
        textures=[dict(source=0, sampler=0), dict(source=1, sampler=0)],
        images=[dict(bufferView=dasar, mimeType="image/jpeg"),
                dict(bufferView=relief, mimeType="image/png")],
        samplers=[dict(magFilter=9729, minFilter=9729 if m.get("tanpa_mip") else 9987,
                       wrapS=33071, wrapT=33071)],
        accessors=akses, bufferViews=views, buffers=[dict(byteLength=0)])
    if m.get("helai"):
        _tambah_helai(gltf, m["helai"], rig, tambah)
    if rig:
        _tambah_rig(gltf, rig, tambah)
    while len(blob) % 4:
        blob.append(0)
    gltf["buffers"][0]["byteLength"] = len(blob)
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    return b"".join([
        struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(blob)),
        struct.pack("<I4s", len(js), b"JSON"), js,
        struct.pack("<I4s", len(blob), b"BIN\x00"), bytes(blob)])


def _tambah_helai(gltf, h, rig, tambah):
    """Bulu 3D sebagai bagian kedua dari mesh yang sama (bahan sama, warna verteks untuk gradasi)."""
    akses = gltf["accessors"]

    def data(a, tipe, jenis=5126, target=34962, batas=False):
        d = dict(bufferView=tambah(np.ascontiguousarray(a).tobytes(), target), componentType=jenis,
                 count=a.size if tipe == "SCALAR" else len(a), type=tipe)
        if batas:
            d.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        akses.append(d)
        return len(akses) - 1

    atribut = dict(POSITION=data(h["v"].astype("<f4"), "VEC3", batas=True),
                   NORMAL=data(h["normal"].astype("<f4"), "VEC3"),
                   TEXCOORD_0=data(h["uv"].astype("<f4"), "VEC2"),
                   COLOR_0=data(h["warna"].astype("<f4"), "VEC3"))
    if rig:
        atribut.update(JOINTS_0=data(h["idx"].astype("u1"), "VEC4", 5121),
                       WEIGHTS_0=data(h["bobot"].astype("<f4"), "VEC4"))
    gltf["meshes"][0]["primitives"].append(dict(
        attributes=atribut, material=0, indices=data(h["muka"].ravel().astype("<u4"), "SCALAR", 5125, 34963)))


def _tambah_rig(gltf, rig, tambah):
    akses, nodes = gltf["accessors"], gltf["nodes"]

    def data(a, tipe, batas=False, target=None, jenis=5126):
        a = np.ascontiguousarray(a, "<f4" if jenis == 5126 else "<u4")
        d = dict(bufferView=tambah(a.tobytes(), target), componentType=jenis,
                 count=len(a) if tipe != "SCALAR" else a.size, type=tipe)
        if batas:
            d["min"] = np.atleast_1d(a.min(0)).tolist()
            d["max"] = np.atleast_1d(a.max(0)).tolist()
        akses.append(d)
        return len(akses) - 1

    pos, nama, induk = rig["pos"], rig["nama"], rig["induk"]
    J = len(nama)
    node = []
    for k in range(J):
        t = pos[k] - (pos[induk[k]] if induk[k] >= 0 else 0)
        node.append(len(nodes))
        nodes.append(dict(name=nama[k], translation=t.tolist()))
        if induk[k] >= 0:
            nodes[node[induk[k]]].setdefault("children", []).append(node[k])
    gltf["scenes"][0]["nodes"] += [node[k] for k in range(J) if induk[k] < 0]

    balik = np.tile(np.eye(4), (J, 1, 1))
    balik[:, 3, :3] = -pos                          # kolom-utama (column-major)
    gltf["skins"] = [dict(joints=node, skeleton=node[0],
                          inverseBindMatrices=data(balik.reshape(J, 16), "MAT4"))]
    nodes[0]["skin"] = 0
    prim = gltf["meshes"][0]["primitives"][0]
    prim["attributes"].update(JOINTS_0=4, WEIGHTS_0=5)

    node_benda = {}
    for nama, b in rig["properti"].items():
        prims = []
        for v, tri, warna, logam, kasar in b["bagian"]:
            n = np.zeros_like(v)
            fn = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])
            for s in range(3):
                np.add.at(n, tri[:, s], fn)
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            gltf["materials"].append(dict(
                name=nama, doubleSided=True,
                pbrMetallicRoughness=dict(baseColorFactor=[*warna, 1], metallicFactor=logam,
                                          roughnessFactor=kasar)))
            prims.append(dict(
                attributes=dict(POSITION=data(v, "VEC3", True, 34962),
                                NORMAL=data(n, "VEC3", target=34962)),
                indices=data(tri.ravel(), "SCALAR", target=34963, jenis=5125),
                material=len(gltf["materials"]) - 1))
        gltf["meshes"].append(dict(name=nama, primitives=prims))
        d = dict(name=nama, mesh=len(gltf["meshes"]) - 1, scale=[0, 0, 0])   # tersembunyi
        if "induk" in b:
            d.update(translation=b["t"].tolist(), rotation=b["q"].tolist())
        node_benda[nama] = len(nodes)
        nodes.append(d)
        if "induk" in b:
            nodes[node[b["induk"]]].setdefault("children", []).append(node_benda[nama])
        else:
            gltf["scenes"][0]["nodes"].append(node_benda[nama])

    rig["diskala"] = {k for c in rig["klip"] if c["skala"] is not None
                      for k in range(J) if np.abs(c["skala"][:, k] - 1).max() > 1e-6}
    gltf["animations"] = []
    for klip in rig["klip"]:
        waktu = data(klip["waktu"], "SCALAR", True)
        ujung = data(klip["waktu"][[0, -1]], "SCALAR", True)
        samplers, channels = [], []

        def saluran(nd, jalur, masuk, keluar):
            channels.append(dict(sampler=len(samplers), target=dict(node=nd, path=jalur)))
            samplers.append(dict(input=masuk, output=keluar, interpolation="LINEAR"))

        for k in range(J):
            saluran(node[k], "rotation", waktu, data(klip["rot"][:, k], "VEC4"))
            # geser dan skala hanya disimpan untuk sendi yang memang berubah
            istirahat = pos[k] - (pos[induk[k]] if induk[k] >= 0 else 0)
            geser = klip["geser"][:, k]
            if k == 0 or np.abs(geser - istirahat).max() > 1e-6:
                saluran(node[k], "translation", waktu, data(geser, "VEC3"))
            if k in rig["diskala"]:
                sk = np.ones((len(klip["waktu"]), 3)) if klip["skala"] is None else klip["skala"][:, k]
                saluran(node[k], "scale", waktu, data(sk, "VEC3"))
        for nama, nd in node_benda.items():
            skala = 1.0 if nama in klip["properti"] else 0.0
            saluran(nd, "scale", ujung, data(np.full((2, 3), skala), "VEC3"))
        gltf["animations"].append(dict(name=klip["nama"], samplers=samplers, channels=channels))


def obj_zip(m):
    f, v, vn = m["muka"], m["v"], m["normal"]
    n = f.shape[1]
    uv = m["uv"].reshape(-1, 2)
    teks = io.StringIO()
    teks.write("mtllib model.mtl\no model\n")
    np.savetxt(teks, v, fmt="v %.6f %.6f %.6f")
    np.savetxt(teks, np.c_[uv[:, 0], 1 - uv[:, 1]], fmt="vt %.6f %.6f")
    np.savetxt(teks, vn, fmt="vn %.4f %.4f %.4f")
    teks.write("usemtl bahan\n")
    vt = np.arange(f.size).reshape(f.shape)
    baris = np.stack([f + 1, vt + 1, f + 1], axis=-1).reshape(len(f), -1)
    np.savetxt(teks, baris, fmt="f " + " ".join(["%d/%d/%d"] * n))
    wadah = io.BytesIO()
    with zipfile.ZipFile(wadah, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("model.obj", teks.getvalue())
        z.writestr("model.mtl", "newmtl bahan\nKd 1 1 1\nmap_Kd tekstur.jpg\nnorm normal.png\n")
        z.writestr("tekstur.jpg", _gambar(m["atlas"], ".jpg", (cv2.IMWRITE_JPEG_QUALITY, 93)))
        z.writestr("normal.png", _gambar(m["peta_normal"], ".png"))
    return wadah.getvalue()


def stl(m):
    """STL biner dalam milimeter, sumbu Z ke atas (standar slicer)."""
    tri, _ = _segitiga(m)
    v = m["v"][:, [0, 2, 1]] * [1000, -1000, 1000]
    t = v[tri]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    data = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    data["n"], data["v"] = n, t
    return b"\0" * 80 + struct.pack("<I", len(tri)) + data.tobytes()


def ply(m):
    f, v = m["muka"], m["v"]
    atlas = m["atlas"]
    _, pertama = np.unique(f.ravel(), return_index=True)
    uv = m["uv"].reshape(-1, 2)[pertama]
    x = np.clip((uv[:, 0] * atlas.shape[1]).astype(int), 0, atlas.shape[1] - 1)
    y = np.clip((uv[:, 1] * atlas.shape[0]).astype(int), 0, atlas.shape[0] - 1)
    titik = np.zeros(len(v), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    titik["p"], titik["c"] = v, atlas[y, x]
    muka = np.zeros(len(f), dtype=[("n", "u1"), ("i", "<i4", f.shape[1])])
    muka["n"], muka["i"] = f.shape[1], f
    kepala = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        f"element face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n")
    return kepala.encode() + titik.tobytes() + muka.tobytes()
