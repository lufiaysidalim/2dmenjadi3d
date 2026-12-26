"""Basis pengetahuan: perkiraan bahan, tekstur, bentuk tiap sisi, dan sendi untuk tiap klasifikasi.

Dipakai bila informasi dari gambar sedikit (misalnya hanya tampak depan).
    python alat/buat_pengetahuan.py
menulis data/pengetahuan.json (dibaca aplikasi) dan docs/Basis_Pengetahuan.xlsx (untuk dibaca dan diubah).
Setelah mengubah berkas Excel:  python alat/excel_ke_pengetahuan.py
"""

import json
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

AKAR = Path(__file__).resolve().parent.parent


def B(nama, tekstur, pola, kasar, logam=0.0, ukuran=0.02, kuat=0.5, serat=0.0):
    """ukuran: besar satu butir corak dibanding tinggi objek. serat: variasi warna pada sisi perkiraan."""
    return dict(nama=nama, tekstur=tekstur, pola=pola, kasar=kasar, logam=logam, ukuran=ukuran, kuat=kuat,
                serat=serat)


BAHAN = {
    "kulit_manusia": B("Kulit manusia", "pori halus dan lipatan tipis, agak berminyak", "pori", 0.62, 0, 0.007, 0.35, 0.02),
    "kain": B("Kain pakaian", "anyaman benang rapat, tidak mengilap", "anyaman", 0.92, 0, 0.012, 0.45, 0.04),
    "rambut": B("Rambut", "helaian panjang dari ubun-ubun ke bawah", "rambut", 0.55, 0, 0.012, 0.8, 0.14),
    "bulu": B("Bulu binatang", "serat pendek lembut searah tubuh", "bulu", 0.9, 0, 0.012, 0.8, 0.08),
    "bulu_burung": B("Bulu unggas", "helai bertumpuk seperti genting kecil", "helai", 0.75, 0, 0.035, 0.7, 0.08),
    "sisik_ikan": B("Sisik ikan", "sisik bundar bertumpuk, basah mengilap", "sisik", 0.3, 0.25, 0.035, 0.7, 0.07),
    "sisik_reptil": B("Sisik reptil", "sisik keras bersegi rapat", "sisik", 0.55, 0.05, 0.028, 0.9, 0.1),
    "kulit_amfibi": B("Kulit amfibi", "licin basah dengan bintil halus", "bintil", 0.22, 0, 0.022, 0.45, 0.08),
    "kulit_monster": B("Kulit monster", "tebal berbenjol, kerut dan sisik tak teratur", "benjol", 0.7, 0, 0.038, 1.0, 0.14),
    "kulit_tebal": B("Kulit tebal licin", "halus kenyal dengan kerut jarang", "bintil", 0.4, 0, 0.03, 0.3, 0.05),
    "kitin": B("Kitin serangga", "lempeng keras mengilap dengan alur", "lempeng", 0.28, 0.15, 0.09, 0.6, 0.06),
    "cangkang": B("Cangkang", "keping keras beralur dan berbintik", "lempeng", 0.45, 0.05, 0.13, 0.9, 0.12),
    "lunak": B("Daging lunak", "lembut basah, hampir polos", "bintil", 0.2, 0, 0.04, 0.25, 0.06),
    "karang": B("Karang dan duri", "berpori, berduri, atau berbintik", "benjol", 0.8, 0, 0.03, 0.9, 0.14),
    "daun": B("Daun dan tanaman", "urat daun bercabang", "urat", 0.7, 0, 0.07, 0.6, 0.12),
    "kulit_kayu": B("Kulit kayu", "alur tegak kasar", "kayu", 0.95, 0, 0.05, 1.0, 0.18),
    "kayu": B("Kayu olahan", "serat kayu memanjang dengan mata kayu", "kayu", 0.55, 0, 0.05, 0.4, 0.12),
    "besi": B("Besi / baja", "goresan sikat halus, memantulkan cahaya", "gores", 0.38, 0.85, 0.02, 0.25, 0.04),
    "logam_cat": B("Logam bercat", "cat licin mengilap di atas logam", "halus", 0.28, 0.35, 0.02, 0.1, 0.0),
    "plastik": B("Plastik", "polos, sedikit mengilap", "halus", 0.42, 0, 0.02, 0.1, 0.0),
    "karet": B("Karet", "butir sangat halus, kusam", "butir", 0.88, 0, 0.012, 0.4, 0.03),
    "kaca": B("Kaca", "licin, sangat mengilap", "halus", 0.06, 0.1, 0.02, 0.0, 0.0),
    "keramik": B("Keramik", "glasir licin mengilap", "halus", 0.15, 0, 0.02, 0.05, 0.0),
    "batu": B("Batu", "butiran dan retakan tak beraturan", "batu", 0.95, 0, 0.09, 1.0, 0.16),
    "beton": B("Beton / bata / plester", "butiran semen kasar", "batu", 0.9, 0, 0.025, 0.55, 0.07),
    "kertas": B("Kertas / karton", "serat halus rata, kusam", "butir", 0.93, 0, 0.012, 0.25, 0.03),
    "bulu_kucing": B("Bulu kucing", "bulu pendek lembut berlapis, arah mengikuti badan, sering berbelang", "bulu", 0.92, 0, 0.009, 0.85, 0.12),
    "sisik_ular": B("Sisik ular", "sisik kecil licin bertumpuk rapat, berpola memanjang", "sisik", 0.34, 0.08, 0.02, 0.75, 0.13),
    "sisik_naga": B("Sisik naga", "keping sisik besar bertepi tegas, keras, sedikit berkilat logam", "lempeng", 0.42, 0.3, 0.055, 1.0, 0.14),
    "denim": B("Denim / jins", "anyaman miring rapat, pudar di lipatan", "anyaman", 0.88, 0, 0.009, 0.7, 0.07),
    "wol": B("Wol / rajut", "serat tebal berbulu halus, kusam", "bulu", 0.97, 0, 0.016, 0.6, 0.06),
    "kulit_samak": B("Kulit samak", "butir kulit dan kerut halus", "pori", 0.6, 0, 0.014, 0.6, 0.06),
}

PERKIRAAN, CERMIN, PERUT = "perkiraan", "cermin", "perut"
E = {}


def e(kode, bahan, bentuk, rasio, depan, belakang, atas, bawah, samping, sendi, isi=PERKIRAAN, **tambah):
    E[kode] = dict(bahan=bahan, bentuk=bentuk, rasio=rasio, depan=depan, belakang=belakang, atas=atas,
                   bawah=bawah, samping=samping, sendi=sendi, isi=isi, tambah=tambah)


# ------------------------------------------------------------------ kendaraan
for n, nama_belakang in zip(range(1, 8), [
        "pintu bagasi, kaca belakang, lampu merah, pelat, ban serep bila SUV", "pintu bagasi tegak, kaca, lampu",
        "pintu hatch miring, kaca, lampu", "kaca miring, tutup bagasi datar, lampu", "bak terbuka dengan pintu bak",
        "pintu belakang rata, kaca, lampu tegak", "pintu boks dua daun, lampu bawah"]):
    e(f"KND-{n:03d}", "logam_cat", "cetakan", 1.0, "gril, lampu utama, bumper, kaca depan", nama_belakang,
      "atap dan kap mesin, rel atap bila SUV", "kolong hitam, knalpot, empat ban karet", "pintu, spion, kaca, roda",
      "4 roda berputar di porosnya; roda depan berbelok; badan kaku", CERMIN)
e("KND-008", "logam_cat", "organik", 0.6, "lampu, setang", "lampu rem, spakbor", "setang, jok, tangki",
  "ban karet, rantai, standar", "rangka, mesin, dua roda", "2 roda, poros setang", CERMIN)
e("KND-009", "logam_cat", "organik", 0.8, "hidung, kaca kokpit", "ekor dan mesin", "sayap atau baling-baling",
  "roda pendarat atau skid", "badan panjang, jendela", "badan kaku", CERMIN)
e("KND-010", "logam_cat", "organik", 0.6, "haluan runcing", "buritan rata", "dek dan anjungan",
  "lunas dan dasar kapal", "lambung, jendela", "badan kaku", CERMIN)
e("KND-011", "logam_cat", "kotak", 0.5, "kabin masinis, lampu", "sambungan gerbong", "atap, pendingin",
  "bogie dan roda baja", "deretan jendela dan pintu", "badan kaku", CERMIN)

# ------------------------------------------------------------------ benda diam
e("OBJ-001", "keramik", "putar", 1.0, "bentuk dan hiasan", "sama dengan depan, pegangan di sisi",
  "lubang atau mulut wadah", "alas rata melingkar", "bulat mengikuti putaran", "benda kaku tanpa sendi")
e("OBJ-002", "kayu", "kotak", 0.8, "pintu, laci, gagang", "papan rata tanpa gagang", "papan atas rata",
  "kaki atau alas", "papan samping rata", "kaku; pintu/laci dapat dipisah bila dipilih mekanis")
e("OBJ-003", "beton", "kotak", 0.8, "pintu, jendela, fasad", "dinding dengan lebih sedikit jendela", "atap genting atau dak",
  "fondasi", "dinding samping", "benda kaku")
e("OBJ-004", "batu", "organik", 1.0, "permukaan batu", "sama kasarnya dengan depan", "puncak tak rata",
  "alas rata menempel tanah", "lekukan acak", "benda kaku", CERMIN)
e("OBJ-005", "daun", "organik", 0.9, "daun, ranting, batang", "rimbun seperti depan", "pucuk daun",
  "batang dan akar atau pot", "tajuk membulat", "batang lentur 2-3 ruas untuk goyang angin", CERMIN)
e("OBJ-006", "keramik", "putar", 1.0, "ukiran atau lukisan", "badan polos membulat", "bagian atas hiasan",
  "alas rata", "bulat mengikuti putaran", "benda kaku")
# ------------------------------------------------------------------ mekanik dan mesin
e("OBJ-007", "kayu", "pipih", 0.6, "daun pintu, panel, gagang", "panel yang sama, gagang sisi dalam", "tepi atas rata",
  "tepi bawah rata", "tebal tipis, engsel di satu sisi", "1 engsel tegak di sisi pintu", CERMIN)
e("OBJ-008", "kayu", "kotak", 0.8, "muka laci dan gagang", "papan polos", "bibir laci", "rel luncur",
  "dinding laci dan rel", "1 lintasan geser lurus")
e("OBJ-009", "besi", "organik", 0.8, "batang dan gagang karet", "batang polos", "ujung pegangan",
  "dudukan dan poros", "profil batang", "1 poros tumpu di pangkal tuas")
e("OBJ-010", "besi", "putar", 0.9, "roda putar atau tuas", "badan katup bulat", "kepala ulir", "sambungan pipa",
  "flensa pipa", "1 poros putar pegangan")
e("OBJ-011", "besi", "organik", 0.5, "rangka dan dudukan", "rangka yang sama", "sandaran atau anak tangga",
  "kaki berkaret", "engsel terlihat", "2 atau lebih engsel segaris", CERMIN)
e("OBJ-012", "besi", "putar", 1.0, "lilitan pegas", "lilitan yang sama", "tutup atau piringan", "dudukan",
  "lingkar lilitan", "1 sumbu tekan", CERMIN)
e("OBJ-013", "karet", "pipih", 0.5, "velg, jari-jari, ban", "velg bagian dalam", "tapak ban", "tapak ban",
  "tebal ban", "1 poros tengah", CERMIN)
e("OBJ-014", "besi", "kotak", 0.45, "lidah kunci, gagang", "pelat pemasangan dan sekrup", "tepi pelat", "tepi pelat",
  "tebal pelat", "1 baut geser atau 1 poros kait")
e("OBJ-015", "besi", "pipih", 0.5, "gigi dan lubang poros", "sisi roda gigi yang sama", "gigi tepi", "gigi tepi",
  "tebal roda gigi", "1 poros per roda gigi, putar berlawanan", CERMIN)
e("OBJ-016", "besi", "pipih", 0.6, "piringan engkol, batang, piston", "piringan polos", "silinder", "dudukan",
  "tebal mekanisme", "poros engkol, pin batang, piston geser")
e("OBJ-017", "besi", "kotak", 0.7, "silinder, piston, katup", "blok mesin polos", "kepala silinder dan busi",
  "karter oli", "saluran dan sirip pendingin", "poros engkol, batang piston, piston geser")
e("OBJ-018", "plastik", "pipih", 0.45, "bilah dan hub", "rumah motor", "pelindung", "tiang dan alas",
  "profil bilah tipis", "1 poros rotor")
e("OBJ-019", "logam_cat", "organik", 0.8, "rumah pompa, pipa", "motor penggerak", "pipa keluar", "kaki dudukan",
  "flensa dan baut", "1 poros motor atau piston geser")
e("OBJ-020", "karet", "kotak", 0.6, "sabuk dan roller", "sisi sabuk yang sama", "permukaan sabuk berjalan",
  "kaki rangka", "rangka baja", "roller berputar, sabuk berjalan", CERMIN)
e("OBJ-021", "logam_cat", "cetakan", 1.0, "gril, lampu, kaca", "kaca belakang, lampu merah, pelat", "atap",
  "kolong dan ban karet", "pintu dan roda", "4 roda berputar; roda depan berbelok", CERMIN)
e("OBJ-022", "logam_cat", "organik", 0.55, "lengan dan penjepit", "penutup motor", "sendi atas", "alas berbaut",
  "profil lengan", "alas putar, bahu, siku, pergelangan, 2 jari", CERMIN)
e("OBJ-023", "logam_cat", "kotak", 0.7, "panel, roll, tombol", "panel servis tertutup", "corong dan penutup",
  "kaki mesin", "pintu akses", "beberapa poros dan geser berurutan")
e("OBJ-024", "besi", "pipih", 0.3, "dial angka dan jarum", "tutup belakang logam dan sekrup", "cincin bingkai",
  "kaki atau gantungan", "tebal tipis", "poros jarum jam, menit; roda gigi")

# ------------------------------------------------------------------ humanoid
SENDI_ORANG = ("kepala, leher; 2 bahu, 2 siku, 2 pergelangan; dada, perut, pinggul; "
               "2 pangkal paha, 2 lutut, 2 pergelangan kaki")
e("OBJ-025", "kulit_manusia", "badan", 1.0, "wajah, baju, ikat pinggang, celana, sepatu",
  "rambut belakang menutup kepala, punggung baju tanpa kancing atau logo, saku belakang",
  "rambut atau topi / penutup kepala", "alas sepatu gelap", "telinga, lengan baju, jahitan samping", SENDI_ORANG,
  rambut=True, kaki=True, lain="kain", kepala="rambut")
e("OBJ-026", "kulit_manusia", "badan", 1.0, "wajah anak, baju, celana, sepatu",
  "rambut belakang, punggung baju polos", "rambut atau topi", "alas sepatu", "telinga, lengan", SENDI_ORANG,
  rambut=True, kaki=True, lain="kain", kepala="rambut")
e("OBJ-027", "logam_cat", "badan", 1.0, "wajah atau visor, pelat dada", "pelat punggung, ventilasi, tanpa wajah",
  "kubah kepala, antena", "telapak berkaret", "sendi mekanis, penutup telinga", SENDI_ORANG,
  kaki=True, lain="besi")
e("OBJ-028", "kulit_monster", "badan", 1.0, "wajah, otot dada, cakar",
  "punggung berotot dengan tonjolan tulang, belakang kepala tanpa wajah", "tanduk atau jambul", "telapak tebal",
  "telinga runcing, otot samping", SENDI_ORANG + "; dapat ditambah ekor atau sayap", kaki=True)
e("OBJ-029", "batu", "badan", 1.0, "wajah dan dada", "punggung kasar tanpa wajah", "puncak kepala", "telapak lebar",
  "lengan besar", SENDI_ORANG, kaki=True)
# ------------------------------------------------------------------ burung
e("OBJ-030", "bulu_burung", "organik", 0.8, "paruh, mata, dada", "bulu punggung, pangkal sayap, ekor",
  "ubun-ubun berbulu", "perut dan kaki bersisik", "sayap terbentang", "leher 2 ruas, 2 sayap (4 ruas), 2 kaki, ekor")
e("OBJ-031", "bulu_burung", "organik", 0.7, "paruh, mata, dada", "bulu punggung dan sayap panjang", "kepala",
  "perut terang", "sayap panjang sempit", "leher, 2 sayap panjang, 2 kaki, ekor")
e("OBJ-032", "bulu_burung", "organik", 0.8, "sisi badan (foto samping)", "sisi satunya, sama", "punggung berbulu",
  "kaki panjang bersisik", "leher panjang", "leher 2 ruas, 2 kaki 3 ruas, ekor", CERMIN)
e("OBJ-033", "bulu_burung", "organik", 0.85, "sisi badan", "sisi satunya, sama", "punggung gelap",
  "kaki berselaput", "sayap rapat ke badan", "leher, 2 kaki pendek, ekor", CERMIN)
e("OBJ-034", "bulu_burung", "organik", 0.85, "sisi badan", "sisi satunya, sama", "punggung", "jari mencengkeram",
  "sayap terlipat", "leher, 2 kaki, ekor", CERMIN)
# ------------------------------------------------------------------ ikan
for kode, rasio, ciri in (("035", 0.45, "badan oval"), ("036", 0.45, "badan torpedo, ekor sabit"),
                          ("037", 0.5, "rahang bergigi, sirip punggung tinggi"), ("040", 0.7, "badan bulat, sirip besar")):
    e(f"OBJ-{kode}", "sisik_ikan", "organik", rasio, f"sisi ikan: {ciri}", "sisi satunya, sama (mata di kedua sisi)",
      "punggung lebih gelap, sirip punggung", "perut lebih terang", "badan pipih ramping",
      "tulang punggung 4-5 ruas, ekor, sirip", CERMIN)
e("OBJ-038", "kulit_tebal", "organik", 0.6, "punggung dari atas", "perut putih polos", "dua mata di punggung",
  "mulut dan insang di perut", "tepi sayap tipis", "2 sirip lebar, ekor cambuk", PERUT)
e("OBJ-039", "sisik_ikan", "organik", 0.8, "sisi badan panjang", "sisi satunya", "punggung gelap", "perut terang",
  "penampang bulat", "tulang punggung banyak ruas", CERMIN)
# ------------------------------------------------------------------ mamalia
for kode, ciri, kaki, ekor in (("041", "tanduk atau telinga, ambing", "4 kaki berkuku belah", "ekor berjumbai"),
                               ("042", "surai, moncong panjang", "4 kaki panjang berkuku tunggal", "ekor rambut panjang"),
                               ("043", "moncong, telinga", "4 kaki bercakar", "ekor berbulu"),
                               ("044", "telinga segitiga, kumis", "4 kaki berbantalan", "ekor panjang lentur"),
                               ("046", "gigi seri, telinga bulat", "4 kaki pendek", "ekor tipis"),
                               ("047", "telinga kecil, cakar", "4 kaki pemanjat", "ekor lebat tegak"),
                               ("048", "telinga panjang", "kaki belakang besar", "ekor bulat pendek"),
                               ("049", "kantung, telinga", "kaki belakang besar", "ekor tebal penopang"),
                               ("052", "kumis, tanpa daun telinga", "4 sirip pendek", "sirip belakang"),
                               ("054", "moncong, mata kecil", "kaki depan lebar bercakar", "ekor pendek")):
    bahan = {"052": "kulit_tebal", "044": "bulu_kucing"}.get(kode, "bulu")
    e(f"OBJ-{kode}", bahan, "organik", 0.85, f"{ciri}; wajah hanya di depan kepala",
      f"belakang kepala tanpa wajah, punggung, pinggul, {ekor}", "punggung dan ubun-ubun",
      "telapak dan bantalan kaki, perut lebih terang", "profil badan, telinga, kaki",
      f"leher 2 ruas, punggung 2 ruas, {kaki} (3 ruas), ekor 3 ruas", CERMIN)
e("OBJ-045", "bulu", "badan", 1.0, "wajah tanpa bulu, dada", "punggung berbulu, belakang kepala tanpa wajah",
  "ubun-ubun berbulu", "telapak tangan dan kaki tanpa bulu", "telinga, lengan panjang", SENDI_ORANG + "; ekor bila ada")
e("OBJ-050", "kulit_samak", "organik", 0.5, "wajah, telinga besar, membran", "punggung berbulu, membran",
  "telinga", "perut dan kaki kait", "membran sayap tipis", "2 sayap (jari membran), 2 kaki")
e("OBJ-051", "kulit_tebal", "organik", 0.6, "sisi badan", "sisi satunya, sama", "punggung gelap, sirip punggung",
  "perut terang", "moncong dan sirip dada", "tulang punggung, ekor mendatar, 2 sirip", CERMIN)
e("OBJ-053", "bulu", "badan", 1.0, "wajah bermasker, cakar panjang", "punggung berbulu kusut, tanpa wajah", "kepala",
  "telapak bercakar", "lengan panjang", SENDI_ORANG)
# ------------------------------------------------------------------ reptil dan amfibi
e("OBJ-055", "sisik_ular", "organik", 1.0, "sisi badan", "sisi satunya, corak sama", "punggung bercorak",
  "sisik perut lebar terang", "penampang bulat", "rantai tulang punggung panjang, rahang", CERMIN)
for kode, ciri in (("056", "kadal: sisik, cakar, ekor panjang"), ("057", "bunglon: jambul, mata menonjol, ekor gulung"),
                   ("058", "tokek: bantalan jari, bintik"), ("059", "buaya: sisik lempeng berduri, rahang panjang")):
    e(f"OBJ-{kode}", "sisik_reptil", "organik", 0.6, f"punggung dari atas, {ciri}", "perut terang bersisik halus",
      "punggung bercorak", "perut dan telapak", "badan rendah, kaki menyamping",
      "rahang, leher, punggung, 4 kaki (2-3 ruas), ekor 3-4 ruas", PERUT)
for kode, ciri in (("060", "tempurung tinggi berkeping"), ("061", "tempurung pipih, kaki berselaput")):
    e(f"OBJ-{kode}", "cangkang", "organik", 0.9, f"tempurung dari atas: {ciri}", "plastron (tempurung perut) kekuningan",
      "keping tempurung", "plastron", "tepi tempurung, kaki bersisik", "leher keluar-masuk, 4 kaki, ekor pendek", PERUT)
for kode, ciri in (("062", "katak: kulit licin, kaki belakang panjang"), ("063", "kodok: bintil kasar, badan gemuk"),
                   ("064", "salamander: ekor panjang, bintik"), ("065", "newt: ekor pipih, perut jingga")):
    e(f"OBJ-{kode}", "kulit_amfibi", "organik", 0.7, f"punggung dari atas, {ciri}", "perut terang polos",
      "dua mata menonjol", "perut dan jari berselaput", "badan rendah", "4 kaki (2-3 ruas), ekor bila ada", PERUT)
e("OBJ-066", "kulit_amfibi", "organik", 1.0, "sisi badan bercincin", "sisi satunya", "punggung", "perut",
  "penampang bulat", "rantai ruas panjang", CERMIN)
# ------------------------------------------------------------------ araknida dan serangga
for kode, ciri, sendi in (("067", "laba-laba: perut bulat, delapan mata", "8 kaki (3 ruas), perut, taring"),
                          ("068", "kalajengking: capit, ekor bersengat", "8 kaki, 2 capit, ekor 5 ruas"),
                          ("069", "tungau: badan bulat kecil", "8 kaki pendek"),
                          ("070", "caplak: badan pipih lonjong", "8 kaki pendek, mulut penusuk")):
    e(f"OBJ-{kode}", "kitin", "organik", 0.6, f"punggung dari atas, {ciri}", "bagian bawah: pangkal kaki dan perut",
      "punggung berbulu halus", "perut beruas", "kaki menyamping", sendi, PERUT)
for kode, ciri, sayap in (("071", "semut: 3 ruas badan, pinggang sempit, antena", "tanpa sayap"),
                          ("072", "lebah: belang kuning hitam", "2 sayap bening"),
                          ("073", "kumbang: sayap keras menutup punggung", "elytra"),
                          ("075", "belalang: kaki belakang panjang", "sayap terlipat"),
                          ("076", "belalang sembah: lengan penjepit, kepala segitiga", "sayap terlipat"),
                          ("077", "kecoa/rayap: badan pipih, antena panjang", "sayap rata"),
                          ("079", "lalat/nyamuk: mata besar, belalai", "2 sayap bening")):
    e(f"OBJ-{kode}", "kitin", "organik", 0.6, f"punggung dari atas, {ciri}", "bagian bawah: dada dan perut beruas",
      "kepala, mata majemuk, " + sayap, "pangkal 6 kaki", "kaki menyamping", "6 kaki (3 ruas), 2 antena, " + sayap, PERUT)
e("OBJ-074", "bulu", "pipih", 0.35, "sayap bercorak, badan", "sisi bawah sayap, corak lebih pucat", "corak sayap",
  "badan berbulu, 6 kaki", "sayap sangat tipis", "4 sayap, antena, badan", PERUT)
e("OBJ-078", "kitin", "pipih", 0.4, "4 sayap jala, badan panjang", "sisi bawah", "mata besar", "6 kaki",
  "sayap sangat tipis", "4 sayap, ekor panjang, 6 kaki", PERUT)
e("OBJ-080", "lunak", "organik", 1.0, "sisi badan beruas", "sisi satunya", "punggung beruas", "kaki semu",
  "penampang bulat", "rantai ruas", CERMIN)
# ------------------------------------------------------------------ krustasea, miriapoda
e("OBJ-081", "cangkang", "organik", 0.55, "karapas dari atas, capit", "perut: lipatan segitiga, pangkal kaki",
  "mata bertangkai", "perut pucat", "kaki menyamping", "8 kaki, 2 capit (penjepit)", PERUT)
e("OBJ-082", "cangkang", "organik", 0.6, "karapas beruas, capit, antena", "kaki renang dan perut pucat", "antena",
  "kaki renang", "ruas badan", "8 kaki, 2 capit, ekor kipas", PERUT)
for kode, ciri, jml in (("083", "isopoda: lempeng bertumpuk", "14 kaki"), ("084", "lipan: ruas pipih, taring", "banyak kaki menyamping"),
                        ("085", "kaki seribu: ruas bulat", "banyak kaki pendek")):
    e(f"OBJ-{kode}", "kitin", "organik", 0.7, f"punggung dari atas, {ciri}", "perut beruas pucat", "antena",
      "pangkal kaki", "kaki di kiri-kanan", f"ruas badan berantai, {jml}", PERUT)
# ------------------------------------------------------------------ laut dan cacing
e("OBJ-086", "lunak", "organik", 0.8, "mata, mantel, lengan", "mantel tanpa mata", "puncak mantel",
  "paruh dan pengisap", "lengan menjulur", "8 lengan (4 ruas)", mantel=True)
e("OBJ-087", "lunak", "organik", 0.7, "mata, mantel runcing", "mantel polos", "sirip mantel", "lengan dan tentakel",
  "badan memanjang", "8 lengan, 2 tentakel panjang")
e("OBJ-088", "cangkang", "organik", 0.6, "cangkang gulung bergaris, mata", "cangkang polos bergaris", "lengkung cangkang",
  "tentakel", "cangkang pipih", "tentakel pendek banyak")
e("OBJ-089", "lunak", "putar", 1.0, "payung bening, tentakel", "sama dengan depan", "kubah payung", "mulut dan lengan",
  "bulat", "payung berdenyut, tentakel berantai", CERMIN)
e("OBJ-090", "karang", "putar", 1.0, "tentakel dan batang", "sama dengan depan", "cakram mulut", "alas menempel",
  "bulat", "tentakel berantai", CERMIN)
e("OBJ-091", "karang", "pipih", 0.35, "lengan berbintik", "sisi bawah: alur kaki tabung", "punggung berduri halus",
  "mulut di tengah", "pipih", "5 lengan (3 ruas)", PERUT)
e("OBJ-092", "karang", "putar", 1.0, "duri memancar", "duri yang sama", "duri", "mulut", "bulat berduri",
  "duri bergoyang", CERMIN)
e("OBJ-093", "lunak", "organik", 1.0, "sisi cacing bercincin", "sisi satunya", "punggung", "perut",
  "penampang bulat", "rantai ruas", CERMIN)
e("OBJ-094", "lunak", "organik", 1.0, "sisi cacing polos", "sisi satunya", "punggung", "perut", "penampang bulat",
  "rantai ruas", CERMIN)

KOLOM = ["ID", "Kategori", "Klasifikasi", "Sub-klasifikasi", "Bahan utama", "Bentuk dasar", "Rasio tebal",
         "Cara mengisi belakang", "Tampak depan", "Perkiraan belakang", "Perkiraan atas", "Perkiraan bawah",
         "Perkiraan samping", "Bagian dan sendi", "Tambahan"]
KOLOM_BAHAN = ["Kode", "Nama bahan", "Tekstur permukaan", "Pola", "Kekasaran", "Logam", "Ukuran corak",
               "Kekuatan relief", "Variasi warna"]
BENTUK = ["organik", "badan", "putar", "kotak", "pipih", "cetakan"]
ISI = [PERKIRAAN, CERMIN, PERUT]


def tulis_json(entri, bahan):
    (AKAR / "data" / "pengetahuan.json").write_text(
        json.dumps(dict(bahan=bahan, entri=entri), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def tulis_excel(tujuan, kelas):
    wb = openpyxl.Workbook()
    judul = Font(name="Arial", bold=True, color="FFFFFF")
    biasa = Font(name="Arial", size=10)
    latar = PatternFill("solid", fgColor="1F3A68")

    def lembar(ws, kepala, baris, lebar):
        ws.append(kepala)
        for r in baris:
            ws.append(r)
        for row in ws.iter_rows():
            for c in row:
                c.font = biasa
                c.alignment = Alignment(vertical="top", wrap_text=True)
        for c in ws[1]:
            c.font, c.fill = judul, latar
        for i, l in enumerate(lebar):
            ws.column_dimensions[openpyxl.utils.get_column_letter(i + 1)].width = l
        ws.freeze_panes = "B2"
        ws.auto_filter.ref = ws.dimensions

    ws = wb.active
    ws.title = "Basis Pengetahuan"
    baris = []
    for k in kelas:
        d = E[k["id"]]
        baris.append([k["id"], k["l1"], k["l2"], k["l3"], d["bahan"], d["bentuk"], d["rasio"], d["isi"], d["depan"],
                      d["belakang"], d["atas"], d["bawah"], d["samping"], d["sendi"],
                      ", ".join(n if v is True else f"{n}={v}" for n, v in d["tambah"].items())])
    lembar(ws, KOLOM, baris, [10, 16, 24, 28, 15, 11, 8, 13, 28, 34, 22, 22, 22, 36, 18])
    n = len(baris) + 1
    wb.create_sheet("Bahan")
    lembar(wb["Bahan"], KOLOM_BAHAN,
           [[k, b["nama"], b["tekstur"], b["pola"], b["kasar"], b["logam"], b["ukuran"], b["kuat"], b["serat"]]
            for k, b in BAHAN.items()], [15, 24, 46, 10, 10, 8, 13, 14, 13])
    for kolom, pilihan in (("E", f"Bahan!$A$2:$A${len(BAHAN) + 1}"), ("F", f'"{",".join(BENTUK)}"'),
                           ("H", f'"{",".join(ISI)}"')):
        dv = DataValidation(type="list", formula1=pilihan, allow_blank=False)
        ws.add_data_validation(dv)
        dv.add(f"{kolom}2:{kolom}{n}")
    ket = wb.create_sheet("Petunjuk")
    for r in (["Cara memakai"],
              ["Ubah sel di lembar Basis Pengetahuan atau Bahan, simpan, lalu jalankan: python alat/excel_ke_pengetahuan.py"],
              ["Unggah data/pengetahuan.json yang baru ke GitHub."],
              ["Rasio tebal dipakai untuk bentuk putar, kotak, dan pipih: 1 = setebal lebarnya, 0.5 = setengah."],
              ["Cara mengisi belakang: perkiraan = warna dari tepi foto tanpa detail wajah; cermin = salin sisi depan; "
               "perut = warna bawah lebih terang (foto dari atas)."],
              ["Bentuk dasar: organik, badan (manusia/makhluk tegak), putar (silinder), kotak, pipih, cetakan (mobil)."]):
        ket.append(r)
    for row in ket.iter_rows():
        for c in row:
            c.font, c.alignment = biasa, Alignment(wrap_text=True, vertical="top")
    ket["A1"].font = Font(name="Arial", bold=True)
    ket.column_dimensions["A"].width = 110
    wb.save(tujuan)


if __name__ == "__main__":
    kelas = json.loads((AKAR / "data" / "klasifikasi.json").read_text(encoding="utf-8"))
    kurang = [k["id"] for k in kelas if k["id"] not in E]
    lebih = [k for k in E if k not in {x["id"] for x in kelas}]
    assert not kurang and not lebih, (kurang, lebih)
    tulis_json(E, BAHAN)
    tulis_excel(AKAR / "docs" / "Basis_Pengetahuan.xlsx", kelas)
    print(f"{len(E)} entri, {len(BAHAN)} bahan")
