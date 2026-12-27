"""Registry modular untuk keluarga detail Gambar3D.

Registry ini menyimpan kontrak kemampuan dan dependensi, bukan implementasi
geometri. Detail baru ditambahkan sebagai modul terpisah tanpa mengubah inti.
"""
from __future__ import annotations
from copy import deepcopy
import re


class DetailRegistry:
    REQUIRED = ("id", "name", "domain", "description", "inputs", "outputs",
                "dependencies", "status", "maturity")

    def __init__(self):
        self._items = {}

    @staticmethod
    def _validate(spec):
        if not isinstance(spec, dict):
            raise ValueError("Spesifikasi modul harus dictionary.")
        missing = [key for key in DetailRegistry.REQUIRED if key not in spec]
        if missing:
            raise ValueError(f"Field spesifikasi belum lengkap: {missing}")
        ident = spec["id"]
        if not isinstance(ident, str) or not re.fullmatch(r"[a-z][a-z0-9_.-]{1,63}", ident):
            raise ValueError("id harus berupa slug lowercase 2-64 karakter.")
        for key in ("name", "domain", "description"):
            if not isinstance(spec[key], str) or not spec[key].strip():
                raise ValueError(f"{key} harus berupa teks non-kosong.")
        for key in ("inputs", "outputs", "dependencies"):
            if not isinstance(spec[key], list) or any(not isinstance(x, str) or not x for x in spec[key]):
                raise ValueError(f"{key} harus berupa list string.")
        if spec["status"] not in ("planned", "prototype", "implemented", "validated", "deprecated"):
            raise ValueError("status modul tidak dikenal.")
        maturity = spec["maturity"]
        if isinstance(maturity, bool) or not isinstance(maturity, (int, float)) or not 0 <= maturity <= 100:
            raise ValueError("maturity harus angka 0 sampai 100.")
        return deepcopy(spec)

    def register(self, spec):
        item = self._validate(spec)
        ident = item["id"]
        if ident in self._items:
            raise ValueError(f"Modul sudah terdaftar: {ident}")
        self._items[ident] = item
        return deepcopy(item)

    def get(self, ident):
        if ident not in self._items:
            raise KeyError(ident)
        return deepcopy(self._items[ident])

    def list_modules(self, domain=None, status=None):
        items = list(self._items.values())
        if domain is not None:
            items = [x for x in items if x["domain"] == domain]
        if status is not None:
            items = [x for x in items if x["status"] == status]
        return [deepcopy(x) for x in sorted(items, key=lambda x: x["id"])]

    def validate_dependencies(self):
        missing = {
            item["id"]: [dep for dep in item["dependencies"] if dep not in self._items]
            for item in self._items.values()
        }
        missing = {key: value for key, value in missing.items() if value}
        return {"valid": not missing, "missing_dependencies": missing}

    def build_plan(self, selected):
        if not isinstance(selected, (list, tuple)) or not selected:
            raise ValueError("selected harus berisi minimal satu id modul.")
        for ident in selected:
            if ident not in self._items:
                raise KeyError(ident)
        ordered, temporary, permanent = [], set(), set()

        def visit(ident):
            if ident in permanent:
                return
            if ident in temporary:
                raise ValueError(f"Siklus dependensi terdeteksi pada {ident}.")
            if ident not in self._items:
                raise ValueError(f"Dependensi belum terdaftar: {ident}")
            temporary.add(ident)
            for dep in self._items[ident]["dependencies"]:
                visit(dep)
            temporary.remove(ident)
            permanent.add(ident)
            ordered.append(ident)

        for ident in selected:
            visit(ident)
        return ordered

    def export_manifest(self):
        return {
            "schema_version": "1.0",
            "module_count": len(self._items),
            "modules": self.list_modules(),
            "dependency_audit": self.validate_dependencies(),
            "note": "Manifest kontrak modul; bukan bukti semua modul telah diimplementasikan atau diintegrasikan.",
        }


def registry_default():
    """Registry awal berisi kapabilitas generik; tidak mengunci daftar objek."""
    registry = DetailRegistry()
    registry.register({
        "id": "geometry.base_surface", "name": "Base Surface Geometry",
        "domain": "geometry", "description": "Fondasi permukaan dan mesh dasar.",
        "inputs": ["silhouette_or_geometry"], "outputs": ["surface_mesh"],
        "dependencies": [], "status": "implemented", "maturity": 65
    })
    registry.register({
        "id": "geometry.thin_shell", "name": "Thin Shell Geometry",
        "domain": "geometry", "description": "Kandidat shell tipis dari kurva penyangga 3D.",
        "inputs": ["support_curves", "thickness_field"],
        "outputs": ["shell_mesh", "topology_report"],
        "dependencies": ["geometry.base_surface"],
        "status": "prototype", "maturity": 35
    })
    registry.register({
        "id": "surface.guide_distribution", "name": "Generic Surface Guide Distribution",
        "domain": "surface_detail",
        "description": "Distribusi guide generik berbasis luas permukaan untuk keluarga detail yang dapat diperluas.",
        "inputs": ["surface_mesh", "density", "length_parameters", "seed"],
        "outputs": ["guide_instances", "local_frames", "detail_candidate_mesh"],
        "dependencies": ["geometry.base_surface"],
        "status": "prototype", "maturity": 25
    })
    registry.register({
        "id": "validation.guide_spacing", "name": "Guide Spacing Audit",
        "domain": "validation",
        "description": "Audit jarak antar pangkal guide dengan spatial hash 3D.",
        "inputs": ["guide_origins", "minimum_spacing"],
        "outputs": ["spacing_report"],
        "dependencies": ["surface.guide_distribution"],
        "status": "prototype", "maturity": 30
    })
    registry.register({
        "id": "validation.guide_segment_proximity", "name": "Guide Segment Proximity Audit",
        "domain": "validation",
        "description": "Audit jarak sepanjang segmen guide dengan AABB spatial hash dan uji jarak segmen eksak.",
        "inputs": ["guide_origins", "guide_directions", "guide_lengths", "minimum_spacing"],
        "outputs": ["segment_proximity_report"],
        "dependencies": ["surface.guide_distribution"],
        "status": "prototype", "maturity": 38
    })
    registry.register({
        "id": "validation.guide_radius_collision",
        "name": "Guide Radius Collision Audit",
        "domain": "validation",
        "description": "Audit tabrakan antar-guide sebagai kapsul berjari-jari konstan dengan broad-phase AABB spatial hash dan narrow-phase jarak segmen eksak.",
        "inputs": ["guide_origins", "guide_directions", "guide_lengths", "guide_radii", "clearance"],
        "outputs": ["capsule_collision_report"],
        "dependencies": ["surface.guide_distribution", "validation.guide_segment_proximity"],
        "status": "prototype", "maturity": 42
    })
    registry.register({
        "id": "validation.guide_parent_surface_clearance",
        "name": "Guide Parent Surface Clearance Audit",
        "domain": "validation",
        "description": "Audit clearance guide terhadap mesh induk menggunakan nearest-triangle BVH/AABB.",
        "inputs": ["parent_surface_mesh", "guide_instances", "clearance", "sampling_density"],
        "outputs": ["surface_clearance_report"],
        "dependencies": ["surface.guide_distribution", "geometry.base_surface"],
        "status": "prototype", "maturity": 33
    })
    registry.register({
        "id": "validation.guide_collision_resolution",
        "name": "Bounded Guide Collision Resolution",
        "domain": "geometry",
        "description": "Mengurangi overlap kapsul guide dengan translasi iteratif terbatas; hasil wajib diaudit ulang dan belum menjaga ikatan parent surface.",
        "inputs": ["guide_origins", "guide_directions", "guide_lengths", "guide_radii", "clearance", "fixed_guides", "max_displacement"],
        "outputs": ["candidate_guide_origins", "resolution_report"],
        "dependencies": ["validation.guide_radius_collision"],
        "status": "prototype", "maturity": 28
    })
    registry.register({
        "id": "validation.point_inside_outside",
        "name": "Point Inside Outside and Signed Distance Audit",
        "domain": "validation",
        "description": "Klasifikasi titik dan signed distance berbasis BVH serta generalized winding number; tanda hanya tersedia untuk mesh tertutup 2-manifold dengan orientasi konsisten.",
        "inputs": ["surface_mesh", "query_points", "surface_tolerance"],
        "outputs": ["signed_distance_report", "topology_preflight"],
        "dependencies": ["geometry.base_surface", "validation.mesh_topology"],
        "status": "prototype", "maturity": 35
    })
    registry.register({
        "id": "geometry.generic_detail_framework",
        "name": "Generic Detail Geometry Framework",
        "domain": "geometry",
        "description": "Kontrak keluarga detail berbasis skema parameter, port input/output, dan dependensi; tidak mengunci daftar jenis detail serta bukan loader plugin atau generator mesh otomatis.",
        "inputs": ["detail_family_specification", "instance_parameters"],
        "outputs": ["validated_detail_contract", "detail_manifest"],
        "dependencies": ["geometry.base_surface"],
        "status": "prototype", "maturity": 32
    })
    registry.register({
        "id": "optimization.adaptive_detail_lod",
        "name": "Adaptive Detail Density and LOD Planner",
        "domain": "optimization",
        "description": "Merencanakan kepadatan detail berdasarkan ukuran proyeksi, kepentingan visual, biaya elemen, dan anggaran perangkat; tidak membuat mesh atau mengukur frame time secara langsung.",
        "inputs": ["detail_instances", "projected_size", "visual_importance", "device_budget", "lod_profiles"],
        "outputs": ["lod_assignments", "allocated_detail_counts", "budget_report"],
        "dependencies": ["geometry.generic_detail_framework"],
        "status": "prototype", "maturity": 42
    })
    registry.register({
        "id": "optimization.detail_instance_lod_bridge",
        "name": "Validated Detail Instance LOD Bridge",
        "domain": "optimization",
        "description": "Menghubungkan validasi instance katalog detail generik dengan perencana LOD; hanya menghasilkan rencana, bukan geometri.",
        "inputs": ["detail_instance_contracts", "projected_size", "visual_importance", "device_budget"],
        "outputs": ["validated_instance_lod_plan", "budget_report"],
        "dependencies": ["geometry.generic_detail_framework", "optimization.adaptive_detail_lod"],
        "status": "prototype", "maturity": 40
    })
    registry.register({
        "id": "validation.mesh_topology", "name": "Mesh Topology Validation",
        "domain": "validation", "description": "Audit topologi mesh dan degenerasi.",
        "inputs": ["surface_mesh"], "outputs": ["topology_report"],
        "dependencies": [], "status": "implemented", "maturity": 60
    })
    return registry
