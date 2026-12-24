"""Penghubung antara JavaScript (Pyodide) dan modul Python."""

import json

import numpy as np

import alur
import ekspor_pose
import export
import pindai
import views


def _larik(buf, *bentuk):
    return np.frombuffer(bytes(buf.to_py()), np.uint8).reshape(*bentuk).copy()


def latar(buf, w, h, isi_celah, metode):
    """Alpha objek. metode: otomatis / polos / rumit. None jika gagal."""
    rgba = _larik(buf, h, w, 4)
    alpha = None if metode == "rumit" else views.latar_polos(rgba, isi_celah)
    cara = "polos"
    if alpha is None and metode != "polos":
        alpha, cara = pindai.grabcut(rgba, isi_celah), "rumit"
    return None if alpha is None else dict(alpha=alpha.tobytes(), cara=cara)


def rapikan(buf, w, h, alpha, kuas, isi_celah):
    """Koreksi pemisahan latar dengan coretan pengguna (GrabCut diulang)."""
    hasil = pindai.grabcut(_larik(buf, h, w, 4), isi_celah, awal=_larik(alpha, h, w), kuas=_larik(kuas, h, w))
    return None if hasil is None else hasil.tobytes()


def pisahkan(buf, w, h, satukan=False):
    kotak = views.deteksi(_larik(buf, h, w), satukan)
    return [dict(x=k[0], y=k[1], w=k[2], h=k[3], nama=n)
            for k, n in zip(kotak, views.tebak_label(kotak))]


def titik(buf, w, h, param_json):
    return json.dumps(alur.titik_editor(_larik(buf, h, w, 4), json.loads(param_json)))


def peta(buf, w, h):
    return [dict(nama=n, png=data) for n, data in pindai.peta_pindai(_larik(buf, h, w, 4))]


SIMPAN = {}             # nomor versi -> model, untuk unduhan pose terpilih
MAKS_SIMPAN = 6


def ekspor(nomor, jenis, nama_json, saat_json):
    if nomor not in SIMPAN:
        return None
    data, akhiran = ekspor_pose.unduhan(SIMPAN[nomor], jenis, json.loads(nama_json), json.loads(saat_json))
    return dict(data=data, akhiran=akhiran)


def bangun(daftar, param_json, lapor):
    tampilan = {}
    for d in (daftar.to_py() if hasattr(daftar, "to_py") else daftar):
        tampilan[d["nama"]] = np.frombuffer(bytes(d["rgba"]), np.uint8).reshape(d["h"], d["w"], 4).copy()
    m = alur.bangun(tampilan, json.loads(param_json), lapor)
    lapor("Menyimpan GLB...", 92)
    glb = export.glb(m)
    nomor = max(SIMPAN, default=0) + 1
    SIMPAN[nomor] = m
    for lama in sorted(SIMPAN)[:-MAKS_SIMPAN]:
        del SIMPAN[lama]
    return dict(glb=glb, nomor=nomor, garis=m["garis_glb"].tobytes(), statistik=m["statistik"])
