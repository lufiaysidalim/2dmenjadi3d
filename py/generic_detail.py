"""Kontrak generik untuk keluarga geometri detail yang dapat diperluas.

Modul ini tidak mengasumsikan daftar jenis objek tetap dan tidak menghasilkan
mesh akhir. Ia memvalidasi definisi keluarga detail berbasis skema parameter,
kontrak input/output, dependensi, serta instance parameternya.
"""
from __future__ import annotations
from copy import deepcopy
import math
import re

_ID_RE = re.compile(r"^[a-z][a-z0-9_.-]{1,95}$")
_TYPES = {"number", "integer", "boolean", "string", "enum", "vector3"}


def _finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _validate_parameter_schema(name, schema):
    if not isinstance(name, str) or not _ID_RE.fullmatch(name):
        raise ValueError("Nama parameter harus berupa slug lowercase.")
    if not isinstance(schema, dict):
        raise ValueError(f"Skema parameter {name} harus dictionary.")
    typ = schema.get("type")
    if typ not in _TYPES:
        raise ValueError(f"Tipe parameter {name} tidak didukung.")
    if "default" in schema:
        _validate_value(name, schema, schema["default"])
    if typ in ("number", "integer"):
        for bound in ("min", "max"):
            if bound in schema and not _finite_number(schema[bound]):
                raise ValueError(f"Batas {bound} parameter {name} harus angka finite.")
        if "min" in schema and "max" in schema and schema["min"] > schema["max"]:
            raise ValueError(f"Rentang parameter {name} terbalik.")
    if typ == "enum":
        choices = schema.get("choices")
        if not isinstance(choices, list) or not choices or len(set(map(repr, choices))) != len(choices):
            raise ValueError(f"Parameter enum {name} harus memiliki choices unik.")
    return deepcopy(schema)


def _validate_value(name, schema, value):
    typ = schema["type"]
    ok = True
    if typ == "number":
        ok = _finite_number(value)
    elif typ == "integer":
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif typ == "boolean":
        ok = isinstance(value, bool)
    elif typ == "string":
        ok = isinstance(value, str)
    elif typ == "enum":
        ok = value in schema.get("choices", [])
    elif typ == "vector3":
        ok = (isinstance(value, (list, tuple)) and len(value) == 3
              and all(_finite_number(x) for x in value))
    if not ok:
        raise ValueError(f"Nilai parameter {name} tidak sesuai tipe {typ}.")
    if typ in ("number", "integer"):
        if "min" in schema and value < schema["min"]:
            raise ValueError(f"Parameter {name} di bawah batas minimum.")
        if "max" in schema and value > schema["max"]:
            raise ValueError(f"Parameter {name} melebihi batas maksimum.")
    return value


def validasi_spesifikasi_detail(spec):
    """Validasi kontrak keluarga detail; metadata disalin agar aman dari mutasi."""
    if not isinstance(spec, dict):
        raise ValueError("Spesifikasi detail harus dictionary.")
    required = ("id", "name", "family", "description", "inputs", "outputs", "parameters")
    missing = [key for key in required if key not in spec]
    if missing:
        raise ValueError(f"Field spesifikasi belum lengkap: {missing}")
    if not isinstance(spec["id"], str) or not _ID_RE.fullmatch(spec["id"]):
        raise ValueError("id harus slug lowercase 2-96 karakter.")
    for key in ("name", "family", "description"):
        if not isinstance(spec[key], str) or not spec[key].strip():
            raise ValueError(f"{key} harus teks non-kosong.")
    for key in ("inputs", "outputs", "parameters"):
        if not isinstance(spec[key], dict):
            raise ValueError(f"{key} harus dictionary.")
    for key in ("inputs", "outputs"):
        for port, contract in spec[key].items():
            if not isinstance(port, str) or not _ID_RE.fullmatch(port):
                raise ValueError(f"Nama port {key} tidak valid.")
            if not isinstance(contract, str) or not contract.strip():
                raise ValueError(f"Kontrak port {port} harus teks non-kosong.")
    params = {name: _validate_parameter_schema(name, schema)
              for name, schema in spec["parameters"].items()}
    normalized = deepcopy(spec)
    normalized["parameters"] = params
    normalized.setdefault("dependencies", [])
    if not isinstance(normalized["dependencies"], list) or any(
        not isinstance(x, str) or not _ID_RE.fullmatch(x) for x in normalized["dependencies"]
    ):
        raise ValueError("dependencies harus list ID modul yang valid.")
    if len(set(normalized["dependencies"])) != len(normalized["dependencies"]):
        raise ValueError("dependencies tidak boleh duplikat.")
    return normalized


def validasi_parameter_detail(spec, values, allow_unknown=False):
    """Gabungkan default dan nilai instance; tolak parameter tidak dikenal secara default."""
    definition = validasi_spesifikasi_detail(spec)
    if not isinstance(values, dict):
        raise ValueError("Parameter instance harus dictionary.")
    schemas = definition["parameters"]
    unknown = sorted(set(values) - set(schemas))
    if unknown and not allow_unknown:
        raise ValueError(f"Parameter tidak dikenal: {unknown}")
    result = {}
    for name, schema in schemas.items():
        if name in values:
            result[name] = _validate_value(name, schema, values[name])
        elif "default" in schema:
            result[name] = deepcopy(schema["default"])
        elif schema.get("required", False):
            raise ValueError(f"Parameter wajib belum diberikan: {name}")
    if allow_unknown:
        result.update({key: deepcopy(values[key]) for key in unknown})
    return result


class GenericDetailCatalog:
    """Katalog kontrak detail; bukan dynamic code loader atau mesh generator."""
    def __init__(self):
        self._families = {}

    def register(self, spec):
        item = validasi_spesifikasi_detail(spec)
        if item["id"] in self._families:
            raise ValueError(f"Keluarga detail sudah terdaftar: {item['id']}")
        self._families[item["id"]] = item
        return deepcopy(item)

    def get(self, ident):
        if ident not in self._families:
            raise KeyError(ident)
        return deepcopy(self._families[ident])

    def list_families(self):
        return [deepcopy(self._families[key]) for key in sorted(self._families)]

    def instantiate(self, ident, values):
        definition = self.get(ident)
        return {"family_id": ident,
                "family": definition["family"],
                "parameters": validasi_parameter_detail(definition, values),
                "geometry_generated": False,
                "status": "validated_instance_contract"}

    def export_manifest(self):
        return {"schema_version": "1.0", "family_count": len(self._families),
                "families": self.list_families(),
                "note": "Manifest kontrak; tidak memuat loader plugin atau generator mesh otomatis."}


def katalog_detail_contoh():
    """Contoh kontrak generik; nama family bukan batas daftar family masa depan."""
    catalog = GenericDetailCatalog()
    catalog.register({
        "id": "detail.generic_strand", "name": "Generic Strand",
        "family": "strand", "description": "Elemen memanjang berbasis kurva/guide.",
        "inputs": {"surface": "triangle_mesh", "guides": "guide_instances"},
        "outputs": {"candidate": "geometry_candidate"},
        "parameters": {
            "radius": {"type": "number", "min": 1e-9, "required": True},
            "length_scale": {"type": "number", "min": 0.0, "default": 1.0},
            "segments": {"type": "integer", "min": 1, "max": 4096, "default": 8},
            "direction_bias": {"type": "number", "min": 0.0, "max": 1.0, "default": 0.0},
        }, "dependencies": ["surface.guide_distribution"]
    })
    catalog.register({
        "id": "detail.generic_sheet", "name": "Generic Sheet",
        "family": "sheet", "description": "Elemen lembaran dengan ketebalan terkontrol.",
        "inputs": {"support": "support_curves_or_surface"},
        "outputs": {"candidate": "geometry_candidate"},
        "parameters": {
            "thickness": {"type": "number", "min": 1e-9, "required": True},
            "subdivisions": {"type": "integer", "min": 1, "max": 2048, "default": 16},
            "two_sided": {"type": "boolean", "default": True},
        }, "dependencies": ["geometry.thin_shell"]
    })
    return catalog
