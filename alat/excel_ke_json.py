"""Ubah Excel klasifikasi menjadi data/klasifikasi.json yang dibaca aplikasi.

    pip install openpyxl
    python alat/excel_ke_json.py Master_Klasifikasi_Objek_3D.xlsx

Kolom Excel menentukan teks yang tampil. Tabel PETA di bawah menentukan, per ID,
keluarga rangka, sudut foto yang dianjurkan, dan tombol gerakan (satu kata).
ID baru tanpa entri di PETA diperlakukan sebagai benda statis.
"""

import json
import sys
from pathlib import Path

import openpyxl

HUMANOID = "Stand Sit Walk Run Jump Fly Sleep Crouch Pistol Sniper Hammer Dance Flip Handstand Wave Kick"


def p(keluarga, foto, gerakan, **opsi):
    return dict(keluarga=keluarga, foto=foto, gerakan=gerakan.split(), **opsi)


PETA = {
    1: p("statis", "depan", "Spin Lift Push"), 2: p("statis", "depan", "Spin Lift Push"),
    3: p("statis", "depan", "Spin"), 4: p("statis", "depan", "Spin"),
    5: p("tanaman", "depan", "Sway Flutter"), 6: p("statis", "depan", "Spin"),
    7: p("engsel", "depan", "Open Close"), 8: p("geser", "depan", "Open Close"),
    9: p("tuas", "depan", "Activate Release"), 10: p("katup", "depan", "On Off"),
    11: p("lipat", "depan", "Fold Unfold"), 12: p("pegas", "depan", "Compress Release"),
    13: p("roda", "depan", "Spin Roll"), 14: p("kunci", "depan", "Lock Unlock"),
    15: p("gigi", "depan", "Rotate"), 16: p("engkol", "depan", "Cycle"),
    17: p("piston", "depan", "Cycle"), 18: p("kipas", "depan", "Spin"),
    19: p("pompa", "depan", "Pump"), 20: p("konveyor", "samping", "Convey"),
    21: p("kendaraan", "serong", "Drive Steer Brake", cetakan="mobil", jenis_mobil="suv"), 22: p("lengan_robot", "samping", "Reach Rotate Grip"),
    23: p("mesin", "depan", "Cycle"), 24: p("jam", "depan", "Tick Rotate"),
    25: p("humanoid", "depan", "Idle Interact " + HUMANOID),
    26: p("humanoid", "depan", "Idle " + HUMANOID),
    27: p("humanoid", "depan", "Turn Gesture " + HUMANOID),
    28: p("humanoid", "depan", "Attack Cast " + HUMANOID),
    29: p("humanoid", "depan", "Stomp Turn " + HUMANOID),
    30: p("burung", "depan", "Fly Flap Glide Land"),
    31: p("burung", "depan", "Soar Glide Turn", sayap="panjang"),
    32: p("burung_darat", "samping", "Walk Run Peck"),
    33: p("burung_darat", "samping", "Waddle Swim Dive"),
    34: p("burung_darat", "samping", "Hop Perch Peck"),
    35: p("ikan", "samping", "Swim Turn Idle"), 36: p("ikan", "samping", "Cruise Burst"),
    37: p("ikan", "samping", "Swim Chase Bite", rahang=True),
    38: p("pari", "atas", "Glide Bury"), 39: p("belut", "samping", "Undulate Swim"),
    40: p("ikan", "samping", "Paddle Turn", sirip_besar=True),
    41: p("kaki4", "samping", "Idle Graze Walk Run"),
    42: p("kaki4", "samping", "Walk Trot Canter Gallop"),
    43: p("kaki4", "samping", "Walk Run Sniff Howl Trot Gallop Eat"),
    44: p("kaki4", "samping", "Stalk Walk Run Pounce Sprint Leap Eat"),
    45: p("primata", "depan", "Climb Swing Walk"),
    46: p("kaki4", "samping", "Scurry Dig Sniff", kecil=True),
    47: p("kaki4", "samping", "Climb Leap Balance", ekor="tegak"),
    48: p("kaki4", "samping", "Hop Run Sit Sniff"),
    49: p("kaki4", "samping", "Hop Climb Rest", ekor="besar"),
    50: p("burung", "depan", "Fly Fold Hang", sayap="membran"),
    51: p("paus", "samping", "Swim Dive Surface"),
    52: p("kaki4", "samping", "Swim Crawl Haul", kaki="pendek"),
    53: p("primata", "depan", "Climb Hang Reach"),
    54: p("kaki4", "samping", "Dig Crawl Walk", kaki="pendek"),
    55: p("belut", "samping", "Slither Coil Strike"),
    56: p("kadal", "atas", "Walk Run Climb"),
    57: p("kadal", "atas", "Climb Aim Flick"),
    58: p("kadal", "atas", "Climb Cling Run"),
    59: p("kadal", "atas", "Crawl Walk Swim"),
    60: p("kura", "atas", "Walk Retract"), 61: p("kura", "atas", "Swim Paddle Crawl"),
    62: p("katak", "atas", "Idle Hop Jump Swim"), 63: p("katak", "atas", "Walk Hop"),
    64: p("kadal", "atas", "Walk Swim Crawl"), 65: p("kadal", "atas", "Walk Swim"),
    66: p("belut", "samping", "Burrow Undulate"),
    67: p("laba", "atas", "Crawl Climb Jump"),
    68: p("laba", "atas", "Walk Raise", ekor=True, capit=True),
    69: p("laba", "atas", "Crawl"), 70: p("laba", "atas", "Crawl Attach"),
    71: p("serangga", "atas", "Walk Carry Communicate", antena=True),
    72: p("serangga", "atas", "Fly Hover Land Walk", sayap=1, antena=True),
    73: p("serangga", "atas", "Walk Elytra Fly", sayap=1),
    74: p("kupu", "atas", "Flutter Fly Perch"),
    75: p("serangga", "atas", "Hop Chirp Fly", sayap=1, antena=True),
    76: p("serangga", "atas", "Walk Aim Grasp", capit=True),
    77: p("serangga", "atas", "Scurry Crawl", antena=True),
    78: p("kupu", "atas", "Hover Fly Perch", sayap=2),
    79: p("serangga", "atas", "Fly Hover Land", sayap=1),
    80: p("ulat", "samping", "Crawl Curl"),
    81: p("kepiting", "atas", "Sidewalk Pinch"),
    82: p("lobster", "atas", "Walk Swim Flick"),
    83: p("lipan", "atas", "Crawl Curl"),
    84: p("lipan", "atas", "Crawl Turn"), 85: p("lipan", "atas", "Crawl Curl", lambat=True),
    86: p("gurita", "depan", "Crawl Swim Reach Grasp"),
    87: p("gurita", "depan", "Swim Jet Wiggle", mantel=True),
    88: p("gurita", "depan", "Swim Retract", cangkang=True),
    89: p("ubur", "depan", "Pulse Drift"), 90: p("anemon", "depan", "Sway Contract"),
    91: p("bintang", "depan", "Crawl Reach"), 92: p("bintang", "depan", "Crawl Rotate", lengan=10),
    93: p("ulat", "samping", "Crawl Contract Extend"), 94: p("belut", "samping", "Undulate"),
}


# Tambahan di luar Excel: kategori KENDARAAN.
# (nama klasifikasi, sub, contoh, keluarga, foto, gerakan, opsi templat)
def _mobil(sub, contoh, jenis):
    return ("Mobil", sub, contoh, "kendaraan", "serong", "Drive Steer Brake", dict(cetakan="mobil", jenis_mobil=jenis))


KENDARAAN = [
    _mobil("SUV", "Mobil, SUV, Rush, Terios, Fortuner, Pajero, jip", "suv"),
    _mobil("MPV", "MPV, Avanza, Xenia, Innova, mobil keluarga", "mpv"),
    _mobil("Hatchback", "Hatchback, city car, Brio, Yaris, Jazz", "hatchback"),
    _mobil("Sedan", "Sedan, taksi", "sedan"),
    _mobil("Pikap", "Pikap, pick up, mobil bak", "pikap"),
    _mobil("Van atau minibus", "Van, minibus, angkot, Hiace", "van"),
    ("Truk dan bus", "Truk boks atau bus", "Truk, bus, truk boks", "kendaraan", "serong", "Drive Steer Brake",
     dict(cetakan="mobil", jenis_mobil="truk")),
    ("Roda dua", "Motor dan sepeda", "Motor, sepeda, skuter", "kendaraan", "samping", "Drive Steer Brake", {}),
    ("Udara", "Pesawat dan helikopter", "Pesawat, helikopter, drone", "statis", "samping", "Spin Lift Push", {}),
    ("Air", "Kapal dan perahu", "Kapal, perahu", "statis", "samping", "Spin Lift Push", {}),
    ("Rel", "Kereta", "Kereta, lokomotif, gerbong", "statis", "samping", "Spin Lift Push", {}),
]


def entri_kendaraan():
    return [dict(id=f"KND-{n:03d}", l1="KENDARAAN", l2=l2, l3=l3, contoh=contoh,
                 struktur="Badan dan roda" if opsi else "Satu benda kaku", gerak="Maju, belok, rem" if "Drive" in gerakan else "Diputar, diangkat, digeser",
                 rig="Poros roda" if "Drive" in gerakan else "Statis", animasi="", catatan="",
                 keluarga=keluarga, foto=foto, gerakan=gerakan.split(), **opsi)
            for n, (l2, l3, contoh, keluarga, foto, gerakan, opsi) in enumerate(KENDARAAN, 1)]


def main(sumber):
    baris = list(openpyxl.load_workbook(sumber)["Master Klasifikasi"].iter_rows(values_only=True))
    hasil = []
    for r in baris[1:]:
        if not r[0]:
            continue
        nomor = int(str(r[0]).split("-")[1])
        teks = lambda i: str(r[i] or "").strip()
        hasil.append(dict(
            id=teks(0), l1=teks(1), l2=teks(2), l3=teks(3), contoh=teks(4), struktur=teks(5),
            gerak=teks(6), rig=teks(7), animasi=teks(8), catatan=teks(9),
            **PETA.get(nomor, p("statis", "depan", "Spin"))))
    hasil = entri_kendaraan() + hasil
    tujuan = Path(__file__).resolve().parent.parent / "data" / "klasifikasi.json"
    tujuan.write_text(json.dumps(hasil, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{len(hasil)} entri -> {tujuan}")


if __name__ == "__main__":
    main(sys.argv[1])
