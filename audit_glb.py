"""Audit struktural GLB 2.0 tanpa dependensi eksternal.

Memeriksa kontainer GLB, chunk JSON/BIN, rentang bufferView/accessor,
referensi mesh/material/tekstur/skin/animasi, dan menghitung segitiga
berdasarkan accessor indeks. Tidak menilai kualitas visual atau anatomi.
"""
from __future__ import annotations
import json
import os
import struct
from audit_mesh import audit_mesh

_MAGIC = b"glTF"
_JSON_CHUNK = 0x4E4F534A
_BIN_CHUNK = 0x004E4942


def audit_glb(source):
    """Audit path atau bytes GLB; kembalikan laporan deterministik."""
    if isinstance(source, (str, os.PathLike)):
        with open(source, "rb") as handle:
            data = handle.read()
        source_name = os.path.basename(os.fspath(source))
    elif isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
        source_name = None
    else:
        raise TypeError("source harus berupa path atau bytes GLB.")

    errors, warnings = [], []
    report = {"format": "glb", "source": source_name, "valid": False,
              "errors": errors, "warnings": warnings, "counts": {},
              "metrics": {}}
    if len(data) < 12:
        errors.append("Header GLB terpotong.")
        return report
    magic, version, declared_length = struct.unpack_from("<4sII", data, 0)
    report["metrics"].update({"file_bytes": len(data), "declared_bytes": declared_length,
                              "version": version})
    if magic != _MAGIC:
        errors.append("Magic header bukan glTF.")
    if version != 2:
        errors.append(f"Versi GLB harus 2, ditemukan {version}.")
    if declared_length != len(data):
        errors.append("Panjang pada header tidak sama dengan ukuran file.")

    offset, json_chunk, bin_chunks, chunk_types = 12, None, [], []
    while offset + 8 <= len(data):
        chunk_length, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        end = offset + chunk_length
        if end > len(data):
            errors.append("Chunk melampaui batas file.")
            break
        chunk = data[offset:end]
        offset = end
        chunk_types.append(chunk_type)
        if chunk_type == _JSON_CHUNK:
            if json_chunk is not None:
                errors.append("Chunk JSON duplikat.")
            else:
                try:
                    json_chunk = json.loads(chunk.decode("utf-8").rstrip(" \t\r\n\0"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    errors.append(f"Chunk JSON tidak valid: {exc}.")
        elif chunk_type == _BIN_CHUNK:
            bin_chunks.append(chunk)
        elif len(chunk_types) == 1:
            errors.append("Chunk pertama GLB harus JSON.")
    if offset != len(data):
        errors.append("Terdapat byte sisa atau header chunk tidak lengkap.")
    if json_chunk is None:
        errors.append("Chunk JSON tidak ditemukan atau tidak dapat dibaca.")
        return report
    if not isinstance(json_chunk, dict):
        errors.append("Root JSON glTF harus objek.")
        return report

    doc = json_chunk
    arrays = ("nodes", "meshes", "materials", "textures", "images", "accessors",
              "bufferViews", "buffers", "skins", "animations", "scenes")
    report["counts"] = {key: len(doc.get(key, [])) for key in arrays}
    buffers = doc.get("buffers", [])
    if len(buffers) > 1:
        warnings.append("GLB inti umumnya memakai satu buffer BIN; ditemukan lebih dari satu buffer.")
    if buffers:
        declared_buffer = buffers[0].get("byteLength", 0)
        actual_bin = len(bin_chunks[0]) if bin_chunks else 0
        report["metrics"].update({"buffer_declared_bytes": declared_buffer,
                                  "bin_chunk_bytes": actual_bin})
        if declared_buffer > actual_bin:
            errors.append("byteLength buffer melebihi ukuran chunk BIN.")
        if len(bin_chunks) > 1:
            errors.append("Ditemukan lebih dari satu chunk BIN.")
    elif bin_chunks:
        errors.append("Chunk BIN tersedia tetapi buffer tidak dideklarasikan.")

    views = doc.get("bufferViews", [])
    for i, view in enumerate(views):
        bi = view.get("buffer", 0)
        if not isinstance(bi, int) or bi < 0 or bi >= len(buffers):
            errors.append(f"bufferView[{i}] merujuk buffer yang tidak ada.")
            continue
        start, length = view.get("byteOffset", 0), view.get("byteLength")
        if not isinstance(start, int) or not isinstance(length, int) or start < 0 or length < 0:
            errors.append(f"bufferView[{i}] memiliki offset/panjang tidak valid.")
        elif start + length > buffers[bi].get("byteLength", 0):
            errors.append(f"bufferView[{i}] melampaui byteLength buffer.")

    accessors = doc.get("accessors", [])
    for i, accessor in enumerate(accessors):
        vi = accessor.get("bufferView")
        if vi is not None and (not isinstance(vi, int) or vi < 0 or vi >= len(views)):
            errors.append(f"accessor[{i}] merujuk bufferView yang tidak ada.")
        count = accessor.get("count")
        if not isinstance(count, int) or count < 0:
            errors.append(f"accessor[{i}] memiliki count tidak valid.")

    triangle_count = 0
    primitive_count = 0
    for mi, mesh in enumerate(doc.get("meshes", [])):
        for pi, primitive in enumerate(mesh.get("primitives", [])):
            primitive_count += 1
            mode = primitive.get("mode", 4)
            if mode == 4:
                index = primitive.get("indices")
                if index is not None and isinstance(index, int) and 0 <= index < len(accessors):
                    triangle_count += accessors[index].get("count", 0) // 3
                elif index is None:
                    pos = primitive.get("attributes", {}).get("POSITION")
                    if isinstance(pos, int) and 0 <= pos < len(accessors):
                        triangle_count += accessors[pos].get("count", 0) // 3
                else:
                    errors.append(f"mesh[{mi}].primitive[{pi}] memiliki accessor indeks tidak valid.")
            else:
                warnings.append(f"mesh[{mi}].primitive[{pi}] memakai mode {mode}; tidak dihitung sebagai segitiga biasa.")
            mat = primitive.get("material")
            if mat is not None and (not isinstance(mat, int) or mat < 0 or mat >= len(doc.get("materials", []))):
                errors.append(f"mesh[{mi}].primitive[{pi}] merujuk material yang tidak ada.")
            for semantic, ai in primitive.get("attributes", {}).items():
                if not isinstance(ai, int) or ai < 0 or ai >= len(accessors):
                    errors.append(f"mesh[{mi}].primitive[{pi}] atribut {semantic} tidak valid.")
    report["counts"]["primitives"] = primitive_count
    report["metrics"]["triangle_count_estimate"] = triangle_count

    node_count = len(doc.get("nodes", []))
    for i, node in enumerate(doc.get("nodes", [])):
        for child in node.get("children", []):
            if not isinstance(child, int) or child < 0 or child >= node_count:
                errors.append(f"node[{i}] memiliki child index tidak valid.")
        mesh = node.get("mesh")
        if mesh is not None and (not isinstance(mesh, int) or mesh < 0 or mesh >= len(doc.get("meshes", []))):
            errors.append(f"node[{i}] merujuk mesh yang tidak ada.")
        skin = node.get("skin")
        if skin is not None and (not isinstance(skin, int) or skin < 0 or skin >= len(doc.get("skins", []))):
            errors.append(f"node[{i}] merujuk skin yang tidak ada.")
    for si, skin in enumerate(doc.get("skins", [])):
        for joint in skin.get("joints", []):
            if not isinstance(joint, int) or joint < 0 or joint >= node_count:
                errors.append(f"skin[{si}] memiliki joint node tidak valid.")
    for ai, animation in enumerate(doc.get("animations", [])):
        for ci, channel in enumerate(animation.get("channels", [])):
            sampler = channel.get("sampler")
            if not isinstance(sampler, int) or sampler < 0 or sampler >= len(animation.get("samplers", [])):
                errors.append(f"animation[{ai}].channel[{ci}] merujuk sampler tidak valid.")
            target = channel.get("target", {}).get("node")
            if target is not None and (not isinstance(target, int) or target < 0 or target >= node_count):
                errors.append(f"animation[{ai}].channel[{ci}] merujuk node tidak valid.")
    for ti, texture in enumerate(doc.get("textures", [])):
        source_index = texture.get("source")
        if source_index is not None and (not isinstance(source_index, int) or source_index < 0 or source_index >= len(doc.get("images", []))):
            errors.append(f"texture[{ti}] merujuk image yang tidak ada.")

    # Audit geometri aktual dari chunk BIN; dipisahkan dari validitas kontainer.
    if bin_chunks and isinstance(doc.get("meshes", []), list):
        mesh_report = audit_mesh(doc, bin_chunks[0])
        report["mesh_audit"] = mesh_report
        if mesh_report["issues"]:
            warnings.extend(mesh_report["issues"])
        report["metrics"].update({
            "mesh_boundary_edges": mesh_report["totals"]["boundary_edges"],
            "mesh_nonmanifold_edges": mesh_report["totals"]["nonmanifold_edges"],
            "mesh_degenerate_triangles": mesh_report["totals"]["degenerate_triangles"],
            "mesh_inconsistent_winding_edges": mesh_report["totals"]["inconsistent_winding_edges"],
            "mesh_invalid_positions": mesh_report["totals"]["invalid_positions"],
            "mesh_invalid_normals": mesh_report["totals"]["invalid_normals"],
            "mesh_nonunit_normals": mesh_report["totals"]["nonunit_normals"],
        })
    report["valid"] = not errors
    return report
