"""Audit geometri mesh glTF/GLB: topology, segitiga degenerat, normal, UV, skin.

Audit bersifat diagnostik. Vertex seam UV dihitung sebagai satu titik topologi
bila koordinat posisinya identik (kuantisasi toleransi), agar seam tidak salah
dilaporkan sebagai boundary. Tidak melakukan perbaikan mesh otomatis.
"""
from __future__ import annotations
import math
import struct

_COMPONENTS = {5120: ('b', 1), 5121: ('B', 1), 5122: ('h', 2),
               5123: ('H', 2), 5125: ('I', 4), 5126: ('f', 4)}
_WIDTHS = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}


def _accessor_values(doc, binary, index):
    acc = doc['accessors'][index]
    if 'sparse' in acc:
        raise ValueError('accessor sparse belum didukung untuk audit geometri')
    if 'bufferView' not in acc:
        raise ValueError('accessor tanpa bufferView tidak dapat dibaca')
    view = doc['bufferViews'][acc['bufferView']]
    code, size = _COMPONENTS[acc['componentType']]
    width = _WIDTHS[acc['type']]
    stride = view.get('byteStride', size * width)
    start = view.get('byteOffset', 0) + acc.get('byteOffset', 0)
    fmt = '<' + code * width
    values = []
    for i in range(acc['count']):
        offset = start + i * stride
        values.append(struct.unpack_from(fmt, binary, offset))
    return values, acc


def audit_mesh(doc, binary):
    """Menerima dokumen glTF terurai dan bytes chunk BIN."""
    issues, warnings, primitives = [], [], []
    totals = {'triangles': 0, 'vertices': 0, 'boundary_edges': 0,
              'nonmanifold_edges': 0, 'degenerate_triangles': 0,
              'missing_normals': 0, 'missing_uv': 0,
              'inconsistent_winding_edges': 0, 'invalid_positions': 0,
              'invalid_normals': 0, 'nonunit_normals': 0}
    for mi, mesh in enumerate(doc.get('meshes', [])):
        for pi, prim in enumerate(mesh.get('primitives', [])):
            attrs = prim.get('attributes', {})
            if 'POSITION' not in attrs:
                issues.append(f'mesh[{mi}].primitive[{pi}] tidak memiliki POSITION')
                continue
            try:
                pos, _ = _accessor_values(doc, binary, attrs['POSITION'])
                idx, _ = _accessor_values(doc, binary, prim['indices']) if 'indices' in prim else ([(i,) for i in range(len(pos))], None)
                normals, _ = _accessor_values(doc, binary, attrs['NORMAL']) if 'NORMAL' in attrs else (None, None)
                uv, _ = _accessor_values(doc, binary, attrs['TEXCOORD_0']) if 'TEXCOORD_0' in attrs else (None, None)
            except (KeyError, IndexError, ValueError, struct.error) as exc:
                issues.append(f'mesh[{mi}].primitive[{pi}] gagal dibaca: {exc}')
                continue
            mode = prim.get('mode', 4)
            if mode != 4:
                warnings.append(f'mesh[{mi}].primitive[{pi}] mode {mode} belum dianalisis topologinya')
                continue
            ids = [v[0] for v in idx]
            if any(not isinstance(v, int) or v < 0 or v >= len(pos) for v in ids):
                issues.append(f'mesh[{mi}].primitive[{pi}] memiliki indeks vertex di luar rentang')
                continue
            if len(ids) % 3:
                warnings.append(f'mesh[{mi}].primitive[{pi}] jumlah indeks bukan kelipatan tiga')
            tri_n = len(ids) // 3
            edge_use = {}
            directed_edge_use = {}
            degenerate = 0
            invalid_positions = sum(1 for p in pos if any(not math.isfinite(float(q)) for q in p[:3]))
            for t in range(tri_n):
                a, b, c = ids[t*3:t*3+3]
                if len({a, b, c}) < 3:
                    degenerate += 1
                pa, pb, pc = pos[a][:3], pos[b][:3], pos[c][:3]
                u = [pb[k]-pa[k] for k in range(3)]
                v = [pc[k]-pa[k] for k in range(3)]
                cross = (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])
                if sum(x*x for x in cross) <= 1e-20:
                    degenerate += 1
                for x, y in ((a,b),(b,c),(c,a)):
                    # Weld exact-position duplicates to avoid UV seam false boundaries.
                    kx = tuple(round(float(q), 7) for q in pos[x][:3])
                    ky = tuple(round(float(q), 7) for q in pos[y][:3])
                    edge = tuple(sorted((kx, ky)))
                    edge_use[edge] = edge_use.get(edge, 0) + 1
                    direction = 1 if (kx, ky) == edge else -1
                    directed_edge_use.setdefault(edge, []).append(direction)
            boundary = sum(1 for n in edge_use.values() if n == 1)
            nonmanifold = sum(1 for n in edge_use.values() if n > 2)
            inconsistent_winding = sum(1 for directions in directed_edge_use.values()
                                       if len(directions) == 2 and directions[0] == directions[1])
            invalid_normals = nonunit_normals = 0
            normal_lengths = []
            if normals is not None:
                for normal in normals:
                    length = math.sqrt(sum(float(q) * float(q) for q in normal[:3]))
                    if not math.isfinite(length) or length <= 1e-12:
                        invalid_normals += 1
                    else:
                        normal_lengths.append(length)
                        if abs(length - 1.0) > 0.02:
                            nonunit_normals += 1
            if normals is not None and len(normals) != len(pos):
                warnings.append(f'mesh[{mi}].primitive[{pi}] jumlah NORMAL tidak sama dengan POSITION')
            if uv is not None and len(uv) != len(pos):
                warnings.append(f'mesh[{mi}].primitive[{pi}] jumlah TEXCOORD_0 tidak sama dengan POSITION')
            uv_bounds = None
            if uv:
                uv_bounds = {'min': [min(float(v[k]) for v in uv) for k in range(2)],
                             'max': [max(float(v[k]) for v in uv) for k in range(2)]}
            weights_info = None
            if 'WEIGHTS_0' in attrs:
                try:
                    weights, _ = _accessor_values(doc, binary, attrs['WEIGHTS_0'])
                    sums = [sum(map(float, w)) for w in weights]
                    weights_info = {'vertex_count': len(weights),
                                    'min_sum': min(sums), 'max_sum': max(sums),
                                    'out_of_tolerance': sum(1 for s in sums if abs(s-1.0) > 0.02)}
                except (KeyError, IndexError, ValueError, struct.error) as exc:
                    warnings.append(f'WEIGHTS_0 tidak dapat diperiksa: {exc}')
            rec = {'mesh': mi, 'primitive': pi, 'vertices': len(pos), 'triangles': tri_n,
                   'unique_edges': len(edge_use), 'boundary_edges': boundary,
                   'nonmanifold_edges': nonmanifold, 'inconsistent_winding_edges': inconsistent_winding,
                   'degenerate_triangles': degenerate, 'invalid_positions': invalid_positions,
                   'invalid_normals': invalid_normals, 'nonunit_normals': nonunit_normals,
                   'normal_length_min': min(normal_lengths) if normal_lengths else None,
                   'normal_length_max': max(normal_lengths) if normal_lengths else None,
                   'has_normals': normals is not None, 'has_uv0': uv is not None,
                   'uv_bounds': uv_bounds, 'skin_weight_sums': weights_info}
            primitives.append(rec)
            for key, value in (('triangles', tri_n), ('vertices', len(pos)),
                               ('boundary_edges', boundary), ('nonmanifold_edges', nonmanifold),
                               ('degenerate_triangles', degenerate),
                               ('inconsistent_winding_edges', inconsistent_winding),
                               ('invalid_positions', invalid_positions),
                               ('invalid_normals', invalid_normals),
                               ('nonunit_normals', nonunit_normals)):
                totals[key] += value
            totals['missing_normals'] += int(normals is None)
            totals['missing_uv'] += int(uv is None)
    return {'valid': not issues, 'issues': issues, 'warnings': warnings,
            'totals': totals, 'primitives': primitives}
