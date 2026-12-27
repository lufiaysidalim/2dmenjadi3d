"""Arsip checkpoint geometri portabel (tanpa objek Python/pickle)."""
import io
import json
import hashlib
import zipfile
import numpy as np

FORMAT = "gambar3d-geometry-checkpoint"
VERSION = 1
ARRAY_FIELDS = ("v", "muka", "uv", "normal", "atlas", "peta_normal", "tepi", "sisi")
MAX_ARCHIVE_BYTES = 512 * 1024 * 1024
MAX_MEMBER_BYTES = 512 * 1024 * 1024
MAX_VERTICES = 20_000_000
MAX_FACES = 40_000_000
MAX_ARRAY_ELEMENTS = 300_000_000
MAX_EXPANDED_BYTES = 1_000_000_000


def ekspor_checkpoint(model):
    """Serialisasi array geometri dan statistik menjadi ZIP aman tanpa pickle."""
    arrays = {}
    for key in ARRAY_FIELDS:
        value = model.get(key)
        if value is not None:
            arr = np.asarray(value)
            if arr.dtype.hasobject or not (np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_)):
                raise ValueError(f"Array {key} harus bertipe numerik atau boolean.")
            if arr.size > MAX_ARRAY_ELEMENTS:
                raise ValueError(f"Array {key} melebihi batas jumlah elemen.")
            if arr.size == 0:
                arrays[key] = arr
            elif np.issubdtype(arr.dtype, np.number) and not np.isfinite(arr).all():
                raise ValueError(f"Array {key} mengandung nilai non-finite.")
            else:
                arrays[key] = arr
    if not {"v", "muka"}.issubset(arrays):
        raise ValueError("Checkpoint minimal membutuhkan array verteks (v) dan muka.")
    metadata = {
        "format": FORMAT,
        "version": VERSION,
        "fields": sorted(arrays),
        "statistik": model.get("statistik", {}),
        "param": model.get("param", {}),
        "catatan": "Arsip geometri dan parameter material; rig, klip animasi, parameter sumber, dan foto acuan tidak disimpan.",
    }
    array_buffer = io.BytesIO()
    np.savez_compressed(array_buffer, **arrays)
    geometry_bytes = array_buffer.getvalue()
    metadata["geometry_sha256"] = hashlib.sha256(geometry_bytes).hexdigest()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(metadata, ensure_ascii=False, allow_nan=False))
        archive.writestr("geometry.npz", geometry_bytes)
    return buffer.getvalue()


def baca_checkpoint(data):
    """Baca arsip geometri dengan batas ukuran dan validasi struktur ketat."""
    raw = bytes(data)
    if len(raw) > MAX_ARCHIVE_BYTES:
        raise ValueError("Ukuran checkpoint melebihi batas aman 512 MB.")
    try:
        with zipfile.ZipFile(io.BytesIO(raw), "r") as archive:
            infos = archive.infolist()
            if {item.filename for item in infos} != {"manifest.json", "geometry.npz"} or len(infos) != 2:
                raise ValueError("Isi arsip checkpoint tidak sesuai.")
            if any(item.file_size > MAX_MEMBER_BYTES for item in infos):
                raise ValueError("Komponen checkpoint melebihi batas ukuran aman.")
            if sum(item.file_size for item in infos) > MAX_EXPANDED_BYTES:
                raise ValueError("Total isi checkpoint setelah ekstraksi melebihi batas aman.")
            if any(item.file_size > 1_000_000 and item.compress_size and item.file_size / item.compress_size > 250 for item in infos):
                raise ValueError("Rasio kompresi checkpoint tidak wajar.")
            manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
            if not isinstance(manifest, dict) or manifest.get("format") != FORMAT or manifest.get("version") != VERSION:
                raise ValueError("Format atau versi checkpoint tidak didukung.")
            fields = manifest.get("fields")
            if not isinstance(fields, list) or not fields or len(fields) != len(set(fields)) or not set(fields).issubset(ARRAY_FIELDS):
                raise ValueError("Daftar field checkpoint tidak valid.")
            if not isinstance(manifest.get("statistik", {}), dict):
                raise ValueError("Metadata statistik checkpoint tidak valid.")
            if not isinstance(manifest.get("param", {}), dict):
                raise ValueError("Metadata parameter material checkpoint tidak valid.")
            geometry_bytes = archive.read("geometry.npz")
            checksum = manifest.get("geometry_sha256")
            if checksum is not None and (not isinstance(checksum, str) or len(checksum) != 64 or hashlib.sha256(geometry_bytes).hexdigest() != checksum):
                raise ValueError("Checksum geometri tidak cocok; checkpoint mungkin berubah atau rusak.")
            with np.load(io.BytesIO(geometry_bytes), allow_pickle=False) as loaded:
                if sorted(loaded.files) != sorted(fields):
                    raise ValueError("Daftar array tidak cocok dengan manifest.")
                arrays = {key: loaded[key].copy() for key in loaded.files}
    except (zipfile.BadZipFile, KeyError, json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise ValueError("File checkpoint rusak atau tidak valid.") from exc
    if not {"v", "muka"}.issubset(arrays):
        raise ValueError("Checkpoint tidak memiliki verteks atau muka.")
    if arrays["v"].ndim != 2 or arrays["v"].shape[1] != 3 or len(arrays["v"]) > MAX_VERTICES:
        raise ValueError("Bentuk atau jumlah verteks tidak valid.")
    if arrays["muka"].ndim != 2 or arrays["muka"].shape[1] not in (3, 4) or len(arrays["muka"]) > MAX_FACES:
        raise ValueError("Bentuk atau jumlah muka tidak valid.")
    if not np.issubdtype(arrays["muka"].dtype, np.integer):
        raise ValueError("Indeks muka harus berupa bilangan bulat.")
    if arrays["muka"].size and (arrays["muka"].min() < 0 or arrays["muka"].max() >= len(arrays["v"])):
        raise ValueError("Indeks muka berada di luar rentang verteks.")
    for key, arr in arrays.items():
        if arr.dtype.hasobject or not (np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_)):
            raise ValueError(f"Array {key} mengandung tipe yang tidak diizinkan.")
        if arr.size > MAX_ARRAY_ELEMENTS:
            raise ValueError(f"Array {key} melebihi batas jumlah elemen.")
        if np.issubdtype(arr.dtype, np.number) and arr.size and not np.isfinite(arr).all():
            raise ValueError(f"Array {key} mengandung nilai non-finite.")
    sudut_muka = arrays["muka"].shape[:2] + (2,)
    uv_per_sudut = "uv" in arrays and arrays["uv"].shape == sudut_muka
    if "uv" in arrays and not uv_per_sudut and (arrays["uv"].ndim != 2 or arrays["uv"].shape[1] != 2):
        raise ValueError("Bentuk koordinat UV tidak valid.")
    if "normal" in arrays and (arrays["normal"].ndim != 2 or arrays["normal"].shape[1] != 3):
        raise ValueError("Bentuk normal geometri tidak valid.")
    if "uv" in arrays and not uv_per_sudut and len(arrays["uv"]) not in (len(arrays["v"]), len(arrays["muka"]) * arrays["muka"].shape[1]):
        raise ValueError("Jumlah koordinat UV tidak konsisten dengan geometri.")
    if "normal" in arrays and len(arrays["normal"]) not in (len(arrays["v"]), len(arrays["muka"]) * arrays["muka"].shape[1]):
        raise ValueError("Jumlah normal tidak konsisten dengan geometri.")
    for key in ("atlas", "peta_normal"):
        if key in arrays and arrays[key].ndim not in (2, 3):
            raise ValueError(f"Dimensi {key} tidak valid.")
    return {"arrays": arrays, "metadata": manifest}


def model_dari_checkpoint(data):
    """Bangun kembali dictionary model untuk ekspor/render dari checkpoint lengkap."""
    hasil = baca_checkpoint(data)
    model = dict(hasil["arrays"])
    wajib = {"v", "muka", "uv", "normal", "atlas", "peta_normal", "tepi", "sisi"}
    hilang = sorted(wajib - set(model))
    if hilang:
        raise ValueError("Checkpoint belum lengkap untuk pemulihan viewer: " + ", ".join(hilang))
    model["param"] = hasil["metadata"].get("param") or {"metal": 0.0, "kasar": 0.8, "tembus": False}
    model["statistik"] = hasil["metadata"].get("statistik", {})
    return model
