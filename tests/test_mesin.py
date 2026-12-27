"""Uji mesin di Python biasa:  python tests/test_mesin.py [folder_keluaran]

Semua entri klasifikasi dibuat modelnya dari siluet buatan, lalu GLB-nya diperiksa.
"""

import json
import struct
import sys
from pathlib import Path

import cv2
import numpy as np

DASAR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DASAR / "py"))
sys.path.insert(0, str(DASAR / "tests"))
import alur    # noqa: E402
import export  # noqa: E402
from contoh_bentuk import contoh  # noqa: E402

KELUAR = Path(sys.argv[1]) if len(sys.argv) > 1 else None
if KELUAR:
    KELUAR.mkdir(parents=True, exist_ok=True)



def hewan_depan():
    """Siluet hewan duduk dilihat dari depan: kepala bertelinga di atas badan."""
    a = np.zeros((420, 320, 4), np.uint8)
    a[..., :3] = (215, 190, 160)
    yy, xx = np.mgrid[0:420, 0:320]
    mask = ((xx - 160) / 110) ** 2 + ((yy - 130) / 90) ** 2 <= 1
    mask |= ((xx - 160) / 85) ** 2 + ((yy - 300) / 105) ** 2 <= 1
    for x in (85, 235):
        mask |= (np.abs(xx - x) < (yy - 10) * 0.4) & (yy < 90)
    a[..., 3] = mask * 255
    return a


def katak_depan():
    """Katak sederhana dari depan: kepala lebar, dua mata menonjol, mulut, perut pucat, kaki dan jari."""
    a = np.zeros((420, 620, 3), np.uint8)
    m = np.zeros((420, 620), np.uint8)

    def isi(bentuk, warna):
        for t in (a, m):
            bentuk(t, warna if t is a else 255)

    hijau, pucat = (90, 160, 40), (215, 200, 165)
    for s in (-1, 1):
        x = 310 + s * 92
        isi(lambda t, w: cv2.circle(t, (x, 92), 46, w, -1), hijau)
        isi(lambda t, w: cv2.ellipse(t, (310 + s * 175, 285), (62, 42), 0, 0, 360, w, -1), hijau)   # paha
        isi(lambda t, w: cv2.line(t, (310 + s * 130, 230), (310 + s * 112, 345), w, 40), hijau)     # kaki depan
        for dx in (-42, 0, 40):
            isi(lambda t, w: cv2.line(t, (310 + s * 112, 345), (310 + s * 112 + dx, 390), w, 14), hijau)
            isi(lambda t, w: cv2.circle(t, (310 + s * 112 + dx, 390), 11, w, -1), (175, 135, 80))
            isi(lambda t, w: cv2.line(t, (310 + s * 215, 320), (310 + s * 235 + dx, 355), w, 12), hijau)
    isi(lambda t, w: cv2.ellipse(t, (310, 170), (140, 85), 0, 0, 360, w, -1), hijau)
    isi(lambda t, w: cv2.ellipse(t, (310, 270), (125, 95), 0, 0, 360, w, -1), pucat)
    for s in (-1, 1):
        cv2.circle(a, (310 + s * 92, 90), 30, (200, 170, 60), -1)
        cv2.circle(a, (310 + s * 92, 90), 17, (10, 10, 10), -1)
        cv2.circle(a, (310 + s * 30, 135), 5, (25, 40, 10), -1)
    cv2.ellipse(a, (310, 165), (120, 30), 0, 10, 170, (70, 55, 30), 4)
    return np.dstack([a, m])


def manusia_depan(lengan="pendek", bawah="pendek", rambut="panjang", sepatu=True):
    """Gambar orang sederhana dari depan, untuk menguji cetakan manusia berlapis."""
    a = np.zeros((800, 500, 4), np.uint8)
    kulit, celana = (232, 178, 148, 255), (70, 74, 84, 255)
    baju = (196, 60, 90, 255) if bawah == "rok" else (46, 120, 200, 255)
    rb, sp = (58, 36, 24, 255), (40, 30, 30, 255)

    def poli(titik, warna):
        cv2.fillPoly(a, [np.array(titik, np.int32)], warna)

    def tebal(p, q, r1, r2, warna):
        p, q = np.array(p, float), np.array(q, float)
        n = np.array([p[1] - q[1], q[0] - p[0]]) / np.linalg.norm(q - p)
        poli([p + n * r1, q + n * r2, q - n * r2, p - n * r1], warna)
        for c, r in ((p, r1), (q, r2)):
            cv2.circle(a, (int(c[0]), int(c[1])), int(r), warna, -1)

    if rambut == "panjang":
        poli([(212, 60), (288, 60), (305, 200), (195, 200)], rb)
    for s in (-1, 1):
        paha, lutut, kaki = (250 + s * 30, 430), (250 + s * 40, 585), (250 + s * 48, 735)
        tebal(paha, lutut, 27, 19, kulit)
        tebal(lutut, kaki, 19, 12, kulit)
        if bawah == "panjang":
            tebal(paha, lutut, 30, 22, celana)
            tebal(lutut, kaki, 22, 16, celana)
        if bawah == "pendek":
            tebal(paha, (250 + s * 38, 550), 31, 24, celana)
        k = kaki[0]
        poli([(k - 15, 732), (k + 15, 732), (k + 20, 765), (k - 20, 765)], sp if sepatu else kulit)
        bahu, siku = (250 + s * 68, 190), (250 + s * 125, 285)
        pergelangan, ujung = (250 + s * 172, 362), (250 + s * 200, 415)
        tebal(bahu, siku, 20, 14, kulit)
        tebal(siku, pergelangan, 14, 9, kulit)
        tebal(pergelangan, ujung, 13, 8, kulit)
        if lengan == "pendek":
            tebal(bahu, (250 + s * 102, 247), 23, 19, baju)
        elif lengan == "panjang":
            tebal(bahu, siku, 23, 17, baju)
            tebal(siku, pergelangan, 17, 12, baju)
    poli([(232, 150), (268, 150), (328, 180), (312, 300), (318, 440), (182, 440), (188, 300), (172, 180)], baju)
    if bawah == "rok":
        poli([(196, 330), (304, 330), (365, 580), (135, 580)], baju)
    else:
        poli([(188, 375), (312, 375), (318, 445), (262, 450), (250, 430), (238, 450), (182, 445)], celana)
    tebal((250, 125), (250, 162), 17, 19, kulit)
    cv2.ellipse(a, (250, 88), (37, 48), 0, 0, 360, kulit, -1)
    if rambut != "botak":
        cv2.ellipse(a, (250, 70), (41, 34), 0, 180, 360, rb, -1)
    if rambut == "panjang":
        poli([(209, 68), (221, 70), (219, 140), (204, 160)], rb)
        poli([(291, 68), (279, 70), (281, 140), (296, 160)], rb)
    for s in (-1, 1):
        cv2.ellipse(a, (250 + s * 15, 90), (7, 4), 0, 0, 360, (245, 245, 245, 255), -1)
        cv2.circle(a, (250 + s * 15, 90), 3, (70, 45, 30, 255), -1)
        cv2.line(a, (250 + s * 7, 81), (250 + s * 23, 79), rb, 3)
    cv2.line(a, (250, 95), (247, 108), (200, 140, 115, 255), 2)
    cv2.ellipse(a, (250, 118), (12, 4), 0, 0, 360, (185, 80, 85, 255), -1)
    return a


# variasi pakaian: hasil pengenalan harus sesuai gambarnya
PAKAIAN = [dict(lengan="pendek", bawah="pendek", rambut="panjang", sepatu=True),
           dict(lengan="tanpa", bawah="rok", rambut="panjang", sepatu=True),
           dict(lengan="panjang", bawah="panjang", rambut="pendek", sepatu=True),
           dict(lengan="tanpa", bawah="pendek", rambut="botak", sepatu=False)]

daftar = json.loads((DASAR / "data" / "klasifikasi.json").read_text(encoding="utf-8"))
# hewan berkaki empat diuji dua kali: foto samping, dan foto depan (cetakan)
daftar += [dict(e, cetakan="hewan") for e in daftar if e["keluarga"] == "kaki4"]
daftar += [dict(e, cetakan="katak") for e in daftar if e["keluarga"] == "katak"]
daftar += [dict(e, cetakan="manusia", pakaian=i) for e in daftar if e["id"] in ("OBJ-025", "OBJ-026") for i in range(4)]
ilmu = json.loads((DASAR / "data" / "pengetahuan.json").read_text(encoding="utf-8"))


def kira(kode):
    k = ilmu["entri"][kode]
    return dict(bahan=ilmu["bahan"][k["bahan"]], bentuk=k["bentuk"], isi=k["isi"], tambah=k["tambah"],
                lain=ilmu["bahan"].get(k["tambah"].get("lain")), kepala=ilmu["bahan"].get(k["tambah"].get("kepala")))


gagal = []
for e in daftar:
    opsi = {k: v for k, v in e.items()
            if k not in ("id", "l1", "l2", "l3", "contoh", "struktur", "gerak", "rig", "animasi", "catatan",
                         "keluarga", "foto", "gerakan", "cetakan", "pakaian")}
    try:
        if e.get("cetakan") == "manusia":
            gambar = manusia_depan(**PAKAIAN[e["pakaian"]])
        elif e.get("cetakan") == "katak":
            gambar = katak_depan()
        else:
            gambar = hewan_depan() if e.get("cetakan") == "hewan" else contoh(e["keluarga"], opsi)
        m = alur.bangun({"depan": gambar},
                        dict(keluarga=e["keluarga"], foto=e["foto"], opsi=opsi, gerakan=e["gerakan"],
                             poligon=3000, mutu=384, tekstur=512, topologi="quad", tinggi_cm=20,
                             cetakan=e.get("cetakan"), jenis_mobil=e.get("jenis_mobil"),
                             sudut="samping", kepala="kiri", jenis_id=e["id"], kira=kira(e["id"]),
                             daftar_bahan=ilmu["bahan"]))
        glb = export.glb(m)
        gltf = json.loads(glb[20:20 + struct.unpack("<I", glb[12:16])[0]])
        klip = [a["name"] for a in gltf.get("animations", [])]
        kurang = [g for g in e["gerakan"] if g not in klip]
        assert not kurang, f"gerakan hilang: {kurang}"
        assert m["statistik"]["tertutup_rapat"], "mesh tidak rapat"
        rig = m["rig"]
        assert np.isfinite(m["v"]).all()
        if e.get("cetakan") == "manusia":
            harap, kenal = PAKAIAN[e["pakaian"]], m["statistik"]["cetakan"]["kenali"]
            for n in ("lengan", "bawah", "rambut"):
                assert kenal[n] == harap[n], f"{n} dikenali {kenal[n]}, seharusnya {harap[n]}"
            assert (kenal["sepatu"] == "sepatu") == harap["sepatu"], "alas kaki keliru"
            jari = [b for b in rig["nama"] if b.startswith("ujung")]
            assert m["statistik"]["ukuran_cm"][1] == 20 and len(rig["nama"]) >= 17, jari
        if e.get("cetakan") == "katak":
            kenal = m["statistik"]["cetakan"]
            assert kenal["mata_terbaca"] and kenal["jari"] >= 4, kenal
            assert m["statistik"]["ukuran_cm"][1] == 20 and len(rig["nama"]) == 13
        # tiap gerakan harus benar-benar menggerakkan sesuatu
        for c in rig["klip"][1:]:
            assert np.isfinite(c["rot"]).all() and np.isfinite(c["geser"]).all(), c["nama"]
            awal = rig["klip"][0]
            beda = max(np.abs(c["rot"] - awal["rot"][0]).max(), np.abs(c["geser"] - awal["geser"][0]).max(),
                       0 if c["skala"] is None else np.abs(c["skala"] - 1).max())
            assert beda > 1e-4, f"{c['nama']} tidak bergerak"
        print(f"{e['id']} {e['keluarga']:13} quad={m['statistik']['polygon']:5} sendi={len(rig['nama']):3} "
              f"bagian={m['statistik']['bagian']} gerakan={len(klip) - 1:2}")
        if KELUAR:
            (KELUAR / f"{e['id']}.glb").write_bytes(glb)
    except Exception as x:  # noqa: BLE001
        gagal.append((e["id"], e["keluarga"], repr(x)))
        print(e["id"], e["keluarga"], "GAGAL", repr(x))

# lembar acuan 12 kotak (memakai acuan kosong) + corak dari database tekstur
try:
    import cv2
    import lembar
    akar = Path(__file__).resolve().parent.parent / "data"
    rgba = cv2.cvtColor(cv2.imread(str(akar / "template12.png")), cv2.COLOR_BGR2RGBA)
    tampak = lembar.tampilan(rgba)
    assert sorted(tampak) == ["atas", "bawah", "belakang", "depan", "kanan", "kiri", "petak_bahan"], tampak and sorted(tampak)
    tampak.pop("petak_bahan")
    katalog = json.loads((akar / "tekstur.json").read_text())["daftar"]
    assert all((akar / t["file"]).is_file() for t in katalog), "petak tekstur hilang"
    petak = cv2.cvtColor(cv2.imread(str(akar / katalog[0]["file"])), cv2.COLOR_BGR2RGBA)
    m = alur.bangun(dict(tampak, corak=petak), dict(keluarga="humanoid", gerakan=["Walk"], tinggi_cm=20))
    export.glb(m)
    assert m["statistik"]["tertutup_rapat"] and set(m["statistik"]["tampilan"]) == {"depan", "belakang", "kiri", "kanan", "atas", "bawah"}
    print("lembar 12 kotak + corak lulus")
except Exception as x:  # noqa: BLE001
    gagal.append(("lembar", "humanoid", repr(x)))
    print("lembar GAGAL", repr(x))

print(f"\n{len(daftar) + 1 - len(gagal)}/{len(daftar) + 1} lulus")
for g in gagal:
    print(g)
sys.exit(1 if gagal else 0)
