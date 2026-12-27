"""Validasi semantik berbantuan prediksi dan konsistensi lintas tampilan.

Modul ini TIDAK mengklasifikasikan gambar sendiri. Ia memeriksa hasil prediksi
dari classifier eksternal (jika tersedia), label panel, confidence, dan audit
mask teknis. Tanpa prediksi, status semantik adalah belum_dinilai.
"""
from __future__ import annotations

import math
import numpy as np
import registrasi_tampilan

PANEL_EXPECTED = {
    "depan": {"depan", "tampak_depan", "front", "full_body_front"},
    "belakang": {"belakang", "tampak_belakang", "back", "full_body_back"},
    "atas": {"atas", "tampak_atas", "top"},
    "kiri": {"kiri", "samping_kiri", "left", "side_left", "side_view"},
    "kanan": {"kanan", "samping_kanan", "right", "side_right", "side_view"},
    "bawah": {"bawah", "tampak_bawah", "bottom"},
    "wajah_depan": {"wajah_depan", "kepala_depan", "face_front", "head_front"},
    "wajah_kiri": {"wajah_samping", "wajah_kiri", "kepala_samping", "face_side", "head_side"},
    "kulit": {"kulit", "skin", "surface", "skin_detail"},
    "bahan": {"bahan", "tekstur", "material", "texture", "material_detail"},
    "pose_kiri": {"pose_3_4", "pose_kiri", "three_quarter_left", "3_4_left"},
    "pose_kanan": {"pose_3_4", "pose_kanan", "three_quarter_right", "3_4_right"},
}
MAIN_VIEWS = ("depan", "belakang", "atas", "kiri", "kanan", "bawah")


def _norm_label(value):
    return str(value).strip().lower().replace("-", "_").replace(" ", "_")


def audit_prediksi_panel(prediksi, ambang_yakin=0.80, ambang_review=0.55):
    """Audit hasil classifier eksternal per panel.

    `prediksi` berbentuk {nama_panel: {"label": "...", "confidence": 0..1}}.
    Confidence adalah keluaran model eksternal, bukan probabilitas terkalibrasi
    kecuali classifier sumber memang menjaminnya.
    """
    for name, value in (("ambang_yakin", ambang_yakin), ("ambang_review", ambang_review)):
        if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
            raise ValueError(f"{name} harus skalar numerik.")
        if not np.isfinite(value) or not 0 <= float(value) <= 1:
            raise ValueError(f"{name} harus antara 0 dan 1.")
    if ambang_review > ambang_yakin:
        raise ValueError("ambang_review tidak boleh melebihi ambang_yakin.")
    if prediksi is None:
        prediksi = {}
    if not isinstance(prediksi, dict):
        raise ValueError("prediksi harus dictionary.")
    hasil, warnings, rejected = {}, [], []
    for panel, expected in PANEL_EXPECTED.items():
        item = prediksi.get(panel)
        if item is None:
            hasil[panel] = {
                "status": "belum_dinilai",
                "alasan": "Belum ada prediksi classifier eksternal; kecocokan semantik belum dapat dipastikan."
            }
            continue
        if not isinstance(item, dict) or "label" not in item or "confidence" not in item:
            raise ValueError(f"Prediksi panel {panel} harus memiliki label dan confidence.")
        label = _norm_label(item["label"])
        confidence = item["confidence"]
        if isinstance(confidence, (bool, np.bool_)) or not np.isscalar(confidence):
            raise ValueError(f"Confidence panel {panel} harus numerik.")
        confidence = float(confidence)
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError(f"Confidence panel {panel} harus finite dan antara 0 dan 1.")
        match = label in expected
        if not match:
            status = "label_tidak_sesuai" if confidence >= ambang_review else "perlu_konfirmasi"
            reason = (
                f"Prediksi '{label}' tidak termasuk label yang diharapkan untuk panel {panel}."
                if confidence >= ambang_review else
                "Prediksi label berbeda tetapi confidence rendah; perlu konfirmasi manual."
            )
            if status == "label_tidak_sesuai":
                rejected.append(panel)
            warnings.append(panel)
        elif confidence < ambang_review:
            status = "confidence_rendah"
            reason = "Label cocok, tetapi confidence terlalu rendah untuk disetujui otomatis."
            warnings.append(panel)
        elif confidence < ambang_yakin:
            status = "perlu_konfirmasi"
            reason = "Label cocok, tetapi confidence berada pada rentang tinjau manual."
            warnings.append(panel)
        else:
            status = "lulus_semantik"
            reason = "Label prediksi cocok dengan kategori panel dan melewati ambang keyakinan."
        hasil[panel] = {
            "status": status, "predicted_label": label,
            "confidence": confidence, "expected_labels": sorted(expected),
            "alasan": reason,
        }
    missing = [k for k, v in hasil.items() if v["status"] == "belum_dinilai"]
    overall = ("ditolak" if rejected else
               ("perlu_tinjauan" if warnings else
                ("belum_dinilai" if missing else "lulus")))
    return {
        "status": overall,
        "panels": hasil, "jumlah_dinilai": sum(x.get("status") != "belum_dinilai" for x in hasil.values()),
        "panel_belum_dinilai": [k for k, v in hasil.items() if v["status"] == "belum_dinilai"],
        "panel_peringatan": warnings, "panel_label_tidak_sesuai": rejected,
        "metode": "external_classifier_prediction_rule_audit",
        "batasan": "Bukan classifier; hanya mengaudit label dan confidence yang diberikan sistem eksternal.",
    }


def audit_konsistensi_enam_tampilan(masks, toleransi_pusat=0.12,
                                     toleransi_skala=0.25,
                                     area_minimum=0.002):
    """Gabungkan audit registrasi dan peringatan kualitas mask.

    Perbedaan bentuk antar-view bukan otomatis kesalahan anatomi. Hasil bersifat
    preflight dan tidak mengubah mask.
    """
    report = registrasi_tampilan.audit_registrasi_enam_tampilan(
        masks, toleransi_pusat=toleransi_pusat,
        toleransi_skala=toleransi_skala, area_minimum=area_minimum
    )
    warnings = list(report["peringatan"])
    view_warnings = {}
    for view in MAIN_VIEWS:
        item = report["tampilan"].get(view, {})
        issues = list(item.get("peringatan", []))
        if item.get("status") in ("belum_tersedia", "kosong"):
            issues.append("tampilan belum tersedia atau kosong")
        view_warnings[view] = issues
    return {
        "status": "perlu_tinjauan" if warnings or any(view_warnings.values()) else "lulus_teknis",
        "registration_report": report,
        "per_view_warnings": view_warnings,
        "peringatan": warnings,
        "automatic_mask_correction": False,
        "batasan": (
            "Bounding box dan framing tidak membuktikan identitas objek atau anatomi. "
            "Tampak depan/belakang dan kiri/kanan dapat berbeda secara sah."
        ),
    }


def preflight_rekonstruksi(masks, prediksi_semantik=None,
                           ambang_yakin=0.80, ambang_review=0.55,
                           embedding_identitas=None, pasangan_identitas=None):
    """Gate gabungan sebelum rekonstruksi; tidak menjalankan rekonstruksi."""
    semantic = audit_prediksi_panel(
        prediksi_semantik, ambang_yakin=ambang_yakin,
        ambang_review=ambang_review
    )
    consistency = audit_konsistensi_enam_tampilan(masks)
    identity = None
    if embedding_identitas is not None or pasangan_identitas is not None:
        if embedding_identitas is None or pasangan_identitas is None:
            raise ValueError("embedding_identitas dan pasangan_identitas harus diberikan bersama.")
        identity = audit_identitas_lintas_gambar(
            embedding_identitas, pasangan_identitas
        )
    if semantic["status"] == "ditolak":
        status = "ditolak"
    elif (semantic["status"] == "perlu_tinjauan"
          or consistency["status"] != "lulus_teknis"
          or (identity is not None and identity["status"] == "perlu_tinjauan")):
        status = "perlu_tinjauan"
    elif semantic["status"] == "lulus":
        status = "lulus_dengan_prediksi_semantik"
    else:
        status = "belum_dapat_disetujui_semantik"
    return {
        "status": status,
        "semantic_audit": semantic,
        "cross_view_audit": consistency,
        "identity_audit": identity,
        "reconstruction_allowed": status in ("lulus_dengan_prediksi_semantik",),
        "manual_confirmation_required": status != "lulus_dengan_prediksi_semantik",
        "note": (
            "Gate ini hanya memberi keputusan preflight. Tidak mengubah gambar, "
            "tidak mengklasifikasikan gambar sendiri, dan tidak membuktikan anatomi."
        ),
    }


def adaptasi_output_classifier(output_model, label_map=None):
    """Normalisasi output classifier top-k menjadi format audit_prediksi_panel.

    Input: {panel: [{"label": "face_side", "score": 0.91}, ...]} atau
    {panel: {"label": "...", "score": 0.91}}. Nilai score dipertahankan apa adanya;
    tidak dianggap probabilitas terkalibrasi.
    """
    if output_model is None:
        return {}
    if not isinstance(output_model, dict):
        raise ValueError("output_model harus dictionary per panel.")
    label_map = label_map or {}
    if not isinstance(label_map, dict):
        raise ValueError("label_map harus dictionary.")
    adapted = {}
    for panel, raw in output_model.items():
        if panel not in PANEL_EXPECTED:
            raise ValueError(f"Panel tidak dikenal: {panel}")
        candidate = raw
        if isinstance(raw, (list, tuple)):
            if not raw:
                continue
            candidate = max(raw, key=lambda x: float(x.get("score", x.get("confidence", -1))))
        if not isinstance(candidate, dict):
            raise ValueError(f"Output classifier untuk {panel} harus dictionary/list.")
        if "label" not in candidate:
            raise ValueError(f"Output classifier untuk {panel} tidak memiliki label.")
        score = candidate.get("score", candidate.get("confidence"))
        if score is None:
            raise ValueError(f"Output classifier untuk {panel} tidak memiliki score/confidence.")
        label = str(candidate["label"])
        label = label_map.get(label, label)
        adapted[panel] = {"label": label, "confidence": score}
    return adapted


def audit_identitas_lintas_gambar(embeddings, pasangan, ambang_kemiripan=0.72):
    """Audit kemiripan embedding antar-crop untuk membantu cek objek yang sama.

    Embedding harus berasal dari model dan preprocessing yang sama. Kemiripan
    cosine rendah hanya memicu tinjauan, bukan bukti bahwa objek berbeda.
    """
    if not np.isscalar(ambang_kemiripan) or isinstance(ambang_kemiripan, (bool, np.bool_)):
        raise ValueError("ambang_kemiripan harus numerik.")
    threshold = float(ambang_kemiripan)
    if not math.isfinite(threshold) or not -1 <= threshold <= 1:
        raise ValueError("ambang_kemiripan harus antara -1 dan 1.")
    if not isinstance(embeddings, dict) or not isinstance(pasangan, (list, tuple)):
        raise ValueError("embeddings harus dictionary dan pasangan harus list/tuple.")
    vectors = {}
    for name, value in embeddings.items():
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim != 1 or arr.size < 2 or not np.isfinite(arr).all():
            raise ValueError(f"Embedding {name} harus vektor 1D finite minimal 2 elemen.")
        norm = float(np.linalg.norm(arr))
        if norm <= 1e-12:
            raise ValueError(f"Embedding {name} tidak boleh vektor nol.")
        vectors[name] = arr / norm
    results = []
    for pair in pasangan:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Setiap pasangan harus berisi dua nama panel.")
        a, b = pair
        if a not in vectors or b not in vectors:
            results.append({"pasangan": [a, b], "status": "belum_dapat_dibandingkan"})
            continue
        if vectors[a].shape != vectors[b].shape:
            raise ValueError(f"Dimensi embedding pasangan {a}/{b} berbeda.")
        similarity = float(np.clip(np.dot(vectors[a], vectors[b]), -1.0, 1.0))
        results.append({
            "pasangan": [a, b], "cosine_similarity": round(similarity, 6),
            "status": "kemiripan_memadai" if similarity >= threshold else "perlu_tinjauan_identitas",
            "alasan": (
                "Kemiripan embedding melewati ambang; ini mendukung, tetapi tidak membuktikan, identitas objek yang sama."
                if similarity >= threshold else
                "Kemiripan embedding di bawah ambang; periksa apakah crop berasal dari objek yang sama."
            ),
        })
    flagged = [x for x in results if x["status"] == "perlu_tinjauan_identitas"]
    return {
        "status": "perlu_tinjauan" if flagged else "tidak_ada_peringatan_terukur",
        "comparisons": results, "flagged_pairs": len(flagged),
        "method": "cosine_similarity_external_image_embeddings",
        "limitations": [
            "Embedding harus berasal dari model dan preprocessing yang sama.",
            "Perbedaan sudut pandang atau crop dapat menurunkan similarity walau objek sama.",
            "Similarity tinggi tidak membuktikan identitas objek yang sama.",
            "Tidak ada classifier atau embedding model yang dijalankan oleh fungsi ini."
        ],
    }
