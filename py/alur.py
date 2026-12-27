"""Alur utama: foto utama + klasifikasi -> mesh bertekstur + rangka + gerakan."""

import cv2
import numpy as np
from scipy import ndimage

import astra
import astra_hewan
import cetakan
import gerak
import hewan
import katak
import lembar
import manusia
import mekanik
import kepala
import lengan
import mesher
import miring
import pindai
import pose
import proporsi
import acuan_astra
import figur
import rangka
import satwa
import templat

HUMANOID = ("humanoid", "primata")
# tekukan bawaan untuk hewan yang difoto dari atas: paha naik, betis turun ke lantai
TEKUK = {"laba": (0.5, 1.15), "serangga": (0.45, 1.05), "kepiting": (0.35, 0.95), "lobster": (0.25, 0.8),
         "lipan": (0.2, 0.75), "kadal": (0.15, 0.6), "kura": (0.1, 0.35), "katak": (0.2, 0.5)}
PENUH = ("geser", "kunci", "mesin", "piston", "pompa", "jam", "konveyor")   # badan tidak dilubangi
# gerakan humanoid yang juga dipakai primata
PRIMATA = ("Climb", "Swing", "Walk", "Hang", "Reach")


def titik_editor(tampilan_depan, param):
    """Titik rangka otomatis pada foto utama, untuk ditampilkan dan digeser pengguna."""
    img, _ = mesher.rapatkan(tampilan_depan)
    if param.get("cetakan") == "hewan":
        return hewan.titik_editor(img, param)
    if param.get("cetakan") == "manusia":
        return manusia.titik_editor(img, param)
    if param.get("cetakan") == "katak":
        return katak.titik_editor(img, param)
    if param.get("cetakan"):
        return cetakan.titik_editor(img, param)
    kel, opsi = param["keluarga"], param.get("opsi") or {}
    if kel in HUMANOID:
        sendi = rangka.sendi_otomatis(img[..., 3])
        # Ujung kepala adalah titik akhir rantai leher -> kepala. Tanpa titik ini,
        # pembentukan klip humanoid gagal saat pose.Rangka mencari UJUNG["kepala"].
        if "kepala_atas" not in sendi and "kepala" in sendi and "leher" in sendi:
            mask = img[..., 3] > 127
            tinggi, lebar = mask.shape
            cx = int(round(sendi["kepala"][0] * lebar))
            y_leher = int(round(sendi["leher"][1] * tinggi))
            radius = max(4, int(round(0.12 * tinggi)))
            x0, x1 = max(0, cx - radius), min(lebar, cx + radius + 1)
            area = mask[:max(1, y_leher), x0:x1]
            ys, xs = np.nonzero(area)
            if len(ys):
                y_top = int(ys.min())
                xs_top = xs[ys <= min(y_top + 2, area.shape[0] - 1)]
                x_top = float(np.median(xs_top)) + x0
                sendi["kepala_atas"] = [x_top / lebar, y_top / tinggi]
            else:
                # Cadangan geometris jika mask kepala tidak dapat dipisahkan.
                dx = sendi["kepala"][0] - sendi["leher"][0]
                dy = sendi["kepala"][1] - sendi["leher"][1]
                sendi["kepala_atas"] = [sendi["kepala"][0] + 2.0 * dx,
                                         sendi["kepala"][1] + 2.0 * dy]
        garis = []
        for j in rangka.SENDI:
            if j in rangka.INDUK:
                garis.append(["garis", rangka.INDUK[j], j])
        garis += [["garis", "kepala", "kepala_atas"]]
        for s in "AB":
            garis += [["garis", f"tangan{s}", f"ujung_tangan{s}"], ["garis", f"kaki{s}", f"ujung_kaki{s}"]]
        return dict(titik=sendi, bentuk=garis)
    cermin = param.get("kepala") == "kanan" and param.get("foto") == "samping"
    if cermin:
        img = img[:, ::-1]
    abu = cv2.cvtColor(img[..., :3], cv2.COLOR_RGB2GRAY)
    hasil = templat.titik_editor(kel, img[..., 3], abu, opsi)
    if cermin:
        hasil["titik"] = {k: [round(1 - u, 4), v] for k, (u, v) in hasil["titik"].items()}
    return hasil


def _bagian_mekanik(kel, titik, W, H):
    """Ubah titik editor menjadi daftar bagian dalam piksel potongan."""
    daftar = []
    for b in templat.MEKANIK[kel]({}):
        n = b["nama"]
        ke_px = lambda k: np.array([titik[k][0] * W, titik[k][1] * H])
        a, c, poros = ke_px(f"{n}_a"), ke_px(f"{n}_b"), ke_px(f"{n}_poros")
        yy, xx = np.mgrid[0:H, 0:W] + 0.5
        if b["bentuk"] == "lingkaran":
            r = max(float(np.hypot(*(c - a))), 3.0)
            daerah = (xx - a[0]) ** 2 + (yy - a[1]) ** 2 <= r * r
            pusat, ukuran = a, (2 * r, 2 * r)
        else:
            x0, x1 = sorted((a[0], c[0]))
            y0, y1 = sorted((a[1], c[1]))
            daerah = (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
            pusat, ukuran = (a + c) / 2, (max(x1 - x0, 1.0), max(y1 - y0, 1.0))
            r = min(ukuran) / 2
        daftar.append(dict(nama=n, bentuk=b["bentuk"], daerah=daerah, poros=poros, pusat=pusat,
                           ukuran=ukuran, radius=r))
    return daftar


def _satu_mesh(tampilan, p, target, lapor, catatan=None, **opsi):
    bentuk = mesher.Bentuk(tampilan, p, **opsi)
    v, q = mesher.bangun_mesh(bentuk, max(int(target), 200), p["halus"], lapor)
    if int(p.get("putaran", 0)) > 0:
        # pada manusia tarikan tepi justru membuat kepala berlempeng dan lengan bergerigi:
        # siluetnya hanya diukur, mesh tidak diubah
        putaran = 0 if bentuk.wajah else int(p["putaran"])
        v, hasil = mesher.sempurnakan(bentuk, v, q, putaran, lambda teks: lapor(teks, 70))
        if catatan is not None:
            catatan.append(dict(hasil, luas=int(bentuk.mask.sum())))
    if bentuk.wajah:
        lapor("Memahat lekuk wajah...", 71)
        v = mesher.ukir_wajah(bentuk, v, q)
    return bentuk, v, q


def _badan_ramping(rapi):
    """Badan ramping: tanpa kostum tebal, ekor, sirip, atau cangkang (tebal dari samping kecil).

    Pada badan seperti ini foto samping menimpakan warna lengan ke pinggul dan sebaliknya, jadi badan
    cukup diberi warna dari depan dan belakang. Kostum yang menonjol tetap memakai foto samping."""
    ada = False
    for nama in ("kiri", "kanan"):
        if nama in rapi:
            m = rapi[nama][..., 3] > 127
            b = np.nonzero(m.any(1))[0]
            t = b[-1] - b[0] + 1
            ada = True
            if np.percentile(m[b[0] + t // 5:b[0] + int(0.85 * t)].sum(1), 95) > 0.19 * t:
                return False
    return ada


def _jalur_hewan(tampilan, p):
    """Konfigurasi mesin hewan bila klasifikasinya hewan dan fotonya lengkap (depan, samping, atas)."""
    if p.get("cetakan") or not {"depan", "atas"} <= set(tampilan) or not {"kiri", "kanan"} & set(tampilan):
        return None
    return satwa.konfigurasi(p.get("jenis_id"), p.get("keluarga"))


def bangun(tampilan, param=None, lapor=lambda teks, persen: None):
    """Bangun model dengan Detailed existing atau preset Astra Minimalist."""
    param = dict(param or {})
    mode = param.get("mode3d", "detailed")
    if mode == "astra":
        kel = param.get("keluarga")
        # acuan yang punya figur (hewan dan MC): bentuk, rangka, warna, dan pose dibangun dari acuannya
        pilihan = acuan_astra.cari(param.get("acuan_astra"))
        if pilihan and figur.ada(pilihan["kode"]) and not (pilihan.get("juga_manusia") and kel in HUMANOID):
            return _bangun_figur(param, pilihan, lapor)
        # lembar monyet/orangutan (ada foto samping dan atas) memakai susunan hewan, bukan orang
        if kel == "primata" and {"depan", "atas"} <= set(tampilan) and {"kiri", "kanan"} & set(tampilan):
            D = satwa.konfigurasi(param.get("jenis_id"), kel)
            if D is not None:
                foto = {n: a for n, a in tampilan.items() if n not in ("corak", "petak_bahan", "wajah_dekat")}
                return _bangun_astra_hewan(foto, param, D, lapor)
        if kel in HUMANOID:
            return _bangun_astra(tampilan, param, lapor)
        D = satwa.konfigurasi(param.get("jenis_id"), kel)
        if D is not None and {"depan"} <= set(tampilan) and {"kiri", "kanan"} & set(tampilan):
            foto = {n: a for n, a in tampilan.items() if n not in ("corak", "petak_bahan", "wajah_dekat")}
            return _bangun_astra_hewan(foto, param, D, lapor)
        if D is not None:
            raise ValueError("Model Astra untuk hewan memerlukan foto tampak samping (dan atas). "
                             "Unggah lembar 12 kotak, atau pilih gaya Detail.")
        param["bulu"] = False           # benda: Astra belum ada, pakai mesin Detail
    tampilan = dict(tampilan)
    petak = tampilan.pop("corak", None)
    bulu = tampilan.pop("petak_bahan", None)          # close-up bulu/sisik dari lembar hewan
    atur = _jalur_hewan(tampilan, param or {})
    if atur is not None:
        # hewan dengan banyak tampak: corak dilukis sendiri mengikuti posisi 3D, bukan di atas atlas
        p = dict(mesher.DEFAULT, **(param or {}), satwa=atur)
        if petak is not None:
            bulu = petak
        else:
            p["corak_kuat"] = 0.5
        p["petak_bahan"] = None if bulu is None else np.ascontiguousarray(bulu[..., :3])
        dekat = tampilan.pop("wajah_dekat", None)         # dipakai untuk mata, hidung, mulut
        p["wajah_dekat"] = None if dekat is None else np.ascontiguousarray(dekat[..., :3])
        m = satwa.bangun(tampilan, p, lapor)
        m["param"] = {k: v for k, v in p.items() if k not in ("petak_bahan", "satwa", "wajah_dekat")}
        return m
    m = _bangun(tampilan, param, lapor)
    if petak is not None:
        lapor("Menambahkan corak bahan...", 88)
        lembar.pasang_corak(m, petak, float((param or {}).get("corak_kuat", 0.6)),
                            (param or {}).get("corak_sasaran", "bahan"))
    return m


def _bangun_astra(tampilan, param, lapor):
    """Model minimalis bersendi bola untuk orang dan humanoid (lihat astra.py)."""
    p = dict(mesher.DEFAULT, **param)
    if p.pop("cetakan", None):              # titik cetakan tidak berlaku untuk bentuk Astra
        p.pop("titik", None)
    if "depan" not in tampilan:
        raise ValueError("Foto utama (tampak depan) wajib ada.")
    kel = p["keluarga"]
    lapor("Mengukur proporsi tubuh...", 15)
    rapi = {n: mesher.rapatkan(img)[0] for n, img in tampilan.items() if n in mesher.SISI}
    titik = titik_editor(rapi["depan"], p)["titik"]
    lapor("Menyusun bentuk Astra...", 45)
    b = astra.bentuk(rapi, titik)
    pilihan = acuan_astra.cari(p.get("acuan_astra"))
    ket = proporsi.manusia(b, p.get("jenis_id"), pilihan if pilihan and acuan_astra.cocok(pilihan, True) else None)
    warna_acuan = acuan_astra.terapkan(b, p.get("acuan_astra"), True)

    def rig(v, ubah):
        idx, bobot = rangka.rapikan_bobot(b["bobot"])
        data = dict(P={n: np.asarray(a, float) for n, a in b["P"].items()}, idx=idx, bobot=bobot)
        return _humanoid(kel, data, v, ubah, p.get("gerakan"), GERAK_LENGAN if b["pegang"] else ())

    hasil = _rakit_astra(p, b, rig, lapor, [s for s in mesher.SISI if s in rapi], b["lempeng"])
    if ket:
        hasil["statistik"]["proporsi"] = ket
    if warna_acuan:
        hasil["statistik"]["acuan_astra"] = warna_acuan
    hasil["statistik"]["lengan_kunci"] = bool(b["pegang"] and p.get("gerak", True))
    return hasil


def _bangun_astra_hewan(tampilan, param, D, lapor):
    """Model minimalis untuk hewan (lihat astra_hewan.py); rangka dan gerakan sama dengan mesin hewan."""
    p = dict(mesher.DEFAULT, **param)
    p.pop("cetakan", None)
    lapor("Mengukur badan hewan...", 15)
    foto = {n: img for n, img in tampilan.items() if n in mesher.SISI}
    lapor("Menyusun bentuk Astra...", 45)
    b = astra_hewan.bentuk(foto, D, p["keluarga"])
    pilihan = acuan_astra.cari(p.get("acuan_astra"))
    ket = proporsi.hewan(b, p["keluarga"], p.get("jenis_id"), pilihan)
    warna_acuan = acuan_astra.terapkan(b, p.get("acuan_astra"), False)

    def rig(v, ubah):
        pos, ujung = ubah(b["pos"]), ubah(b["ujung"])
        kerangka = gerak.Kerangka(b["nama"], b["induk"], pos, ujung, b["rantai"], v, b["idx"], b["bobot"], (0, 0, 1))
        daftar = [{"Swing": "Hang"}.get(n, n) for n in (p.get("gerakan") if p.get("gerakan") is not None
                                                        else D.get("gerakan") or ["Idle"])]
        klip = gerak.klip_hewan(kerangka, p["keluarga"], [n for n in dict.fromkeys(daftar) if n in gerak.G])
        return dict(nama=b["nama"], induk=b["induk"], pos=pos, idx=b["idx"],
                    bobot=b["bobot"].astype(np.float32), klip=klip, properti={})

    hasil = _rakit_astra(p, b, rig, lapor, b["tampilan"], [])
    if ket:
        hasil["statistik"]["proporsi"] = ket
    if warna_acuan:
        hasil["statistik"]["acuan_astra"] = warna_acuan
    return hasil


def _bangun_figur(param, pilihan, lapor):
    """Figur hewan atau karakter sesuai gambar acuan (lihat figur.py). Foto yang diunggah tidak ikut menentukan bentuknya."""
    p = dict(mesher.DEFAULT, **param)
    p.pop("cetakan", None)
    nama = f"{pilihan['kode']} {pilihan['nama']}"
    lapor(f"Menyusun figur {nama}...", 35)
    b = figur.bentuk(pilihan)
    diminta = p.get("gerakan")
    daftar = list(b["gerakan"])
    if diminta is not None:
        cocok = [n for n in daftar if n in diminta or (n == "Hang" and "Swing" in diminta)]
        daftar = cocok if cocok or not diminta else daftar

    def rig(v, ubah):
        if b["keluarga"] == "humanoid":
            bobot = b["bobot"].astype(np.float32)
            bobot[:, 0] = 1 - bobot[:, 1:].sum(1)
            return _humanoid("humanoid", dict(P=b["P"], idx=b["idx"], bobot=bobot), v, ubah, daftar)
        pos, ujung = ubah(b["pos"]), ubah(b["ujung"])
        kerangka = gerak.Kerangka(b["nama"], b["induk"], pos, ujung, b["rantai"], v, b["idx"], b["bobot"], (0, 0, 1))
        klip = gerak.klip_hewan(kerangka, b["keluarga"], daftar)
        return dict(nama=b["nama"], induk=b["induk"], pos=pos, idx=b["idx"],
                    bobot=b["bobot"].astype(np.float32), klip=klip, properti={})

    hasil = _rakit_astra(p, b, rig, lapor, [], [])
    hasil["statistik"]["acuan_astra"] = dict(
        kode=pilihan["kode"], bertekstur=b.get("atlas") is not None,
        keterangan=f"Figur acuan {nama}: bentuk, proporsi, rangka, warna, dan pose mengikuti gambar acuan. "
                   "Foto Anda tidak menentukan bentuknya; pilih \"Tanpa acuan\" bila ingin bentuk dari foto.")
    return hasil


def _rakit_astra(p, b, buat_rig, lapor, tampilan, lempeng):
    """Skala ke meter, tekstur palet, normal bersegi, rangka, dan statistik."""
    v, q, label = b["v"], b["q"], b["label"]
    lo, hi = v.min(0), v.max(0)
    ukuran = hi - lo
    acuan = ukuran[1] if ukuran[1] > 0.5 * ukuran.max() else ukuran.max()
    skala = float(p["tinggi_cm"]) / 100 / acuan
    pusat = np.array([0.0, lo[1], (lo[2] + hi[2]) / 2])
    ubah = lambda titik_3d: (np.asarray(titik_3d, float) - pusat) * skala
    v = ubah(v)

    lapor("Mewarnai bidang...", 70)
    atlas, uv_warna = astra.atlas_palet(b["palet"])
    uv = np.repeat(uv_warna[label][:, None, :], 4, axis=1)
    if b.get("atlas") is not None:                 # figur bertekstur (MC): tiap bidang punya petaknya sendiri
        atlas, uv = b["atlas"], b["uv"]
    normal_datar = np.zeros((64, 64, 3), np.uint8)
    normal_datar[:] = (128, 128, 255)
    tri = mesher.segitigakan(v, q)
    tri_mode = p["topologi"] == "tri"
    muka, uv_muka = q, uv
    sudut = astra.normal_bersegi(v, q)
    if tri_mode:                                   # urutan sama dengan segitigakan(v, q)
        d02 = np.sum((v[q[:, 0]] - v[q[:, 2]]) ** 2, 1)
        d13 = np.sum((v[q[:, 1]] - v[q[:, 3]]) ** 2, 1)
        pola = np.where((d02 <= d13)[:, None, None], np.array([[0, 1, 2], [0, 2, 3]]),
                        np.array([[0, 1, 3], [1, 2, 3]]))
        i = np.arange(len(q))[:, None, None]
        muka, sudut, uv_muka = tri, sudut[i, pola].reshape(-1, 3, 3), uv[i, pola].reshape(-1, 3, 2)
    nv = mesher.normal_verteks(v, tri)

    rig = None
    if p.get("gerak", True):
        lapor("Membuat gerakan...", 82)
        rig = buat_rig(v, ubah)

    sisi_tepi = np.sort(np.stack([muka, np.roll(muka, -1, axis=1)], -1).reshape(-1, 2), axis=1)
    tepi, pakai = np.unique(sisi_tepi, axis=0, return_counts=True)
    return dict(
        v=v, muka=muka, uv=uv_muka, sisi=np.zeros(len(muka), int), normal=nv, normal_sudut=sudut,
        atlas=atlas, peta_normal=normal_datar, tepi=tepi, rig=rig, tanpa_mip=True,
        param={k: a for k, a in p.items() if k != "wajah_dekat"},
        statistik=dict(
            acuan=None, lengan_kunci=False, astra=True, lempeng=lempeng,
            polygon=len(muka), jenis="triangle" if tri_mode else "quad",
            verteks=len(v), segitiga_glb=len(muka) if tri_mode else 2 * len(muka),
            tertutup_rapat=bool((pakai == 2).all()),
            ukuran_cm=[round(float(a) * 100, 1) for a in np.ptp(v, axis=0)],
            tampilan=tampilan, bagian=1, tulang=0 if rig is None else len(rig["nama"]),
            gerakan=0 if rig is None else len(rig["klip"]) - 1,
            siluet=None, miring=[], audit_tampilan={}))


def _bangun(tampilan, param, lapor):
    p = dict(mesher.DEFAULT, **(param or {}))
    tampilan = dict(tampilan)
    dekat = tampilan.pop("wajah_dekat", None)          # foto close-up wajah: hanya untuk detail
    if dekat is not None:
        p["wajah_dekat"] = dekat
    if "depan" not in tampilan:
        raise ValueError("Foto utama (tampak depan) wajib ada.")
    if p.get("cetakan") == "hewan":
        return hewan.bangun(tampilan, p, lapor)
    if p.get("cetakan") == "manusia":
        return manusia.bangun(tampilan, p, lapor)
    if p.get("cetakan") == "katak":
        return katak.bangun(tampilan, p, lapor)
    if p.get("cetakan"):
        return cetakan.bangun(tampilan, p, lapor)
    kel = p.get("keluarga", "statis")
    foto = p.get("foto", "depan")
    bergerak = bool(p.get("gerak", True))
    daftar_gerak = p.get("gerakan")               # None = semua pose

    lapor("Memindai siluet, kontur, dan bayangan...", 8)
    rapi = {n: mesher.rapatkan(img)[0] for n, img in tampilan.items() if not n.startswith("miring")}
    foto_miring = [tampilan[n] for n in sorted(tampilan) if n.startswith("miring")]
    catatan_halus = []
    depan = rapi["depan"]
    h0, w0 = depan.shape[:2]
    peta_relief = {}
    if float(p["kedalaman"]) > 0:
        for nama in ("depan", "belakang"):
            if nama in rapi:
                img, _ = pindai._kecilkan(rapi[nama], int(p["mutu"]))
                peta_relief[nama] = pindai.relief(img[..., :3], img[..., 3] > 127)
    sk = int(p["mutu"]) / max(h0, w0)
    W, H = max(8, round(w0 * sk)), max(8, round(h0 * sk))
    img = mesher.ubah_ukuran(depan, W, H)
    mask_peta = np.zeros((H + 2 * mesher.M, W + 2 * mesher.M), bool)
    mask_peta[mesher.M:-mesher.M, mesher.M:-mesher.M] = img[..., 3] > 127
    rgb_peta = np.zeros((*mask_peta.shape, 3), np.uint8)
    rgb_peta[mesher.M:-mesher.M, mesher.M:-mesher.M] = img[..., :3]
    garis = pindai.kontur_dalam(rgb_peta, mask_peta) if float(p["bagian"]) > 0 else None

    target = int(np.clip(p["poligon"], 2000, 50000))
    tri_mode = p["topologi"] == "tri"
    if tri_mode:
        target //= 2

    # ------------------------------------------------ bentuk
    titik = p.get("titik")
    if bergerak and titik is None:
        titik = titik_editor(depan, p)["titik"]
    bagian = []
    if bergerak and kel in templat.MEKANIK and templat.MEKANIK[kel]({}):
        bagian = _bagian_mekanik(kel, titik, w0, h0)

    mesh = []                      # (bentuk, v, q, nomor bagian; 0 = badan)
    lengan_kunci = False
    belah = None
    mekanis = bergerak and kel in templat.MEKANIK and kel != "statis" and kel != "pegas"
    if mekanis:
        datar = float(p["tebal"]) * (0.2 * min(W, H) if kel == "kendaraan" else 0.07 * max(W, H))
        gabung = np.zeros((h0, w0), bool)
        if kel not in PENUH:
            for b in bagian:
                gabung |= b["daerah"]
        badan = depan.copy()
        badan[..., 3] = np.where(gabung, 0, badan[..., 3])
        daftar = [(0, badan, datar)]
        for n, b in enumerate(bagian):
            potong = depan.copy()
            potong[..., 3] = np.where(b["daerah"], potong[..., 3], 0)
            daftar.append((n + 1, potong, datar * (1.05 if kel == "kendaraan" else 1.3)))
        luas = [(img_[..., 3] > 127).sum() for _, img_, _ in daftar]
        for (n, img_, tebal), a in zip(daftar, luas):
            if a < max(60, 0.006 * sum(luas)):
                continue
            lapor(f"Membentuk bagian {n + 1} dari {len(daftar)}...", 25 + 40 * n // len(daftar))
            q_target = max(300, target * a / sum(luas))
            isi = dict(depan=img_)
            mesh.append((*_satu_mesh(isi, dict(p, halus=min(int(p["halus"]), 3)), q_target,
                                     lambda *x: None, catatan_halus, datar=tebal), n))
    else:
        pisah = None
        belah = lengan.sayap(depan) if kel in HUMANOID and foto == "depan" else None
        if belah is not None:                  # sayap lebar: lempeng tipis, badan tanpa tebal foto samping
            badan, selaput, cx_foto, tinggi_px = belah
            lengan_kunci = bergerak
            potong = depan.copy()
            potong[..., 3] = np.where(badan, potong[..., 3], 0)
            tanpa_samping = {n_: a_ for n_, a_ in rapi.items() if n_ not in ("kiri", "kanan", "atas", "bawah")}
            lapor("Membentuk badan...", 25)
            mesh.append((*_satu_mesh(dict(tanpa_samping, depan=potong), p, 0.78 * target, lambda *x: None,
                                     catatan_halus, garis=garis, relief=peta_relief), 0))
            lapor("Membentuk sayap...", 45)
            potong = depan.copy()
            potong[..., 3] = np.where(selaput, potong[..., 3], 0)
            mesh.append((*_satu_mesh(dict(depan=potong), dict(p, wajah=False, halus=min(int(p["halus"]), 2),
                                                               putaran=0),
                                     max(400, 0.22 * target), lambda *x: None, catatan_halus,
                                     datar=max(2.0, 0.007 * tinggi_px * sk)), 1))
            badan_b, v_badan, v_sayap = mesh[0][0], mesh[0][1], mesh[1][1]
            ys_, _ = np.nonzero(badan_b.mask)
            y = int(ys_.min() + 0.3 * (ys_.max() - ys_.min()))
            kolom = np.flatnonzero(badan_b.mask[y])
            belakang_z = float(np.median(np.minimum(badan_b.zf[y, kolom], badan_b.zb[y, kolom])))
            sumbu = float(np.median(v_badan[:, 0]))
            jauh = np.maximum(np.abs(v_sayap[:, 0] - sumbu) - 0.12 * tinggi_px * sk, 0)
            v_sayap[:, 2] += belakang_z + 0.02 * tinggi_px * sk - 0.28 * jauh      # tersapu ke belakang
        if bergerak and kel in HUMANOID and belah is None:
            tak_bisa = False
            if not rangka.lengan_menyatu(depan[..., 3], titik):
                pisah = lengan.pisahkan(depan, titik)
                tak_bisa = pisah == lengan.TAK_BISA
            if tak_bisa or rangka.lengan_menyatu(depan[..., 3], titik):
                lengan_kunci, pisah = True, None     # lengan tidak bisa digerakkan tanpa menarik badan
        if belah is not None:
            pass
        elif pisah is None:
            bentuk_v = _satu_mesh(rapi, p, target, lapor, catatan_halus, garis=garis, relief=peta_relief)
            mesh.append((*bentuk_v, 0))
        else:                                  # badan + dua lengan dibentuk sendiri-sendiri
            badan, daftar_lengan, sendi_lengan = pisah
            titik = dict(titik, **sendi_lengan)          # sendi lengan dibaca dari lengannya sendiri
            luas = [badan.sum()] + [a.sum() for a in daftar_lengan]
            for n, daerah in enumerate([badan] + daftar_lengan):
                lapor(f"Membentuk {'badan' if n == 0 else 'lengan'}...", 25 + 18 * n)
                potong = depan.copy()
                potong[..., 3] = np.where(daerah, potong[..., 3], 0)
                q_target = max(300, target * luas[n] / sum(luas))
                if n == 0:
                    hasil = _satu_mesh(dict(rapi, depan=potong), p, q_target, lambda *x: None,
                                       catatan_halus, garis=garis, relief=peta_relief)
                else:
                    hasil = _satu_mesh(dict(depan=potong), dict(p, wajah=False, halus=min(int(p["halus"]), 2),
                                                                putaran=0),
                                       q_target, lambda *x: None, catatan_halus, tabung=True)
                mesh.append((*hasil, n))
            badan_b = mesh[0][0]                # lengan diletakkan di tengah tebal badan setinggi bahu
            for n in (1, 2):
                ys_, xs_ = np.nonzero(badan_b.mask)
                y = int(ys_.min() + 0.27 * (ys_.max() - ys_.min()))
                kolom = np.flatnonzero(badan_b.mask[y])
                z = float(np.median((badan_b.zf[y, kolom] + badan_b.zb[y, kolom]) / 2))
                mesh[n][1][:, 2] += z
    if not mesh:
        raise ValueError("Objek terlalu tipis untuk dijadikan 3D.")

    # ------------------------------------------------ tekstur
    lapor("Melukis tekstur dari semua sisi...", 72)
    foto_atlas = {}
    untuk_atlas = rapi
    if belah is not None:          # pose depan dan belakang berbeda: tepi terang dikupas supaya tidak tercoreng
        untuk_atlas = {}
        for n_, a_ in rapi.items():
            a_ = a_.copy()
            a_[..., 3] = cv2.erode(a_[..., 3], np.ones((5, 5), np.uint8))
            untuk_atlas[n_] = a_
    atlas, normal = mesher.buat_atlas(untuk_atlas, p, foto_atlas)
    v_semua, q_semua, uv_semua, sisi_semua, milik = [], [], [], [], []
    geser = 0
    for bentuk, v, q, n in mesh:
        # manusia berdiri: pada foto samping lengan menutupi pinggang dan paha, jadi badan diwarnai dari
        # depan dan belakang saja (kepala tetap memakai foto samping, lihat kepala.py)
        ada = set(rapi) - ({"kiri", "kanan"} - set(p.get("acuan_utama") or ())
                           if bentuk.wajah and "belakang" in rapi and _badan_ramping(rapi) else set())
        if belah is not None:                     # pada foto samping sayap menutupi badan
            ada -= {"kiri", "kanan", "atas", "bawah"}
        uv, sisi = mesher.petakan_uv(v, q, bentuk, ada, p)
        if belah is None and ada != set(rapi) and "atas" in rapi:        # sisi kepala (telinga, rambut) dari foto samping
            uv2, sisi2 = mesher.petakan_uv(v, q, bentuk, set(rapi), p)
            leher = kepala._garis_leher(bentuk, mesher.M)
            samping = (-v[q].mean(axis=1)[:, 1] < leher) & np.isin(sisi2, (2, 3))
            uv[samping], sisi[samping] = uv2[samping], sisi2[samping]
        if not (belah is not None and n == 1):
            kepala.lukis(bentuk, v, q, uv, sisi, foto_atlas["warna"], foto_atlas["alfa"], rapi, atlas,
                         normal, p,
                         mesher.M, mesher._peta_normal)
        v_semua.append(v)
        q_semua.append(q + geser)
        uv_semua.append(uv)
        sisi_semua.append(sisi)
        milik.append(np.full(len(v), n))
        geser += len(v)
    bentuk = mesh[0][0]
    W, H = bentuk.W, bentuk.H
    v, q, uv, sisi, milik = (np.concatenate(x) for x in (v_semua, q_semua, uv_semua, sisi_semua, milik))

    laporan_miring = []
    if foto_miring:
        uv, sisi, atlas, normal, laporan_miring = miring.pasang(
            v, q, uv, sisi, atlas, normal, foto_miring, p, foto == "atas" and bergerak,
            lambda teks: lapor(teks, 75))

    # ------------------------------------------------ rangka (dalam satuan piksel peta)
    rig_data = None
    if bergerak:
        lapor("Memasang rangka...", 78)
        if kel in HUMANOID:
            rig_data = _siapkan_humanoid(titik, bentuk, v, q)
            if len(mesh) == 3:
                _bobot_terpisah(rig_data, bentuk, v, q, milik)
            elif lengan_kunci:
                rig_data["idx"], rig_data["bobot"] = _kunci_lengan(rig_data["idx"], rig_data["bobot"])
            if belah is not None:                  # sayap hanya ikut tulang dada
                rig_data["idx"][milik == 1] = [rangka.SENDI.index("dada"), 0, 0, 0]
                rig_data["bobot"][milik == 1] = [1, 0, 0, 0]
        elif kel in templat.RANTAI:
            rig_data = _siapkan_rantai(kel, p, titik, bentuk, v, q)
            v = rig_data.pop("v")

    # satuan akhir: meter, alas di y = 0; foto atas direbahkan (kepala ke depan)
    rebah = foto == "atas" and bergerak
    R = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]]) if rebah else np.eye(3)
    v = v @ R.T
    rentang = np.ptp(v, axis=0)
    skala = float(p["tinggi_cm"]) / 100 / (max(rentang) if rebah else rentang[1])
    pusat = (v.max(0) + v.min(0)) / 2
    pusat[1] = v[:, 1].min()
    v = (v - pusat) * skala
    ubah = lambda titik_3d: (titik_3d @ R.T - pusat) * skala

    tri = mesher.segitigakan(v, q)
    if tri_mode:
        induk = np.repeat(np.arange(len(q)), 2)
        muka = tri
        cocok = q[induk][:, None, :] == tri[:, :, None]
        uv_muka = uv[induk[:, None], cocok.argmax(axis=2)]
        sisi_muka = sisi[induk]
    else:
        muka, uv_muka, sisi_muka = q, uv, sisi
    nv = mesher.normal_verteks(v, tri)

    rig = None
    if bergerak:
        lapor("Membuat gerakan...", 82)
        if kel in HUMANOID:
            rig = _humanoid(kel, rig_data, v, ubah, daftar_gerak, GERAK_LENGAN if lengan_kunci else ())
        elif kel in templat.RANTAI:
            rig = _rantai(kel, p, rig_data, v, ubah, daftar_gerak)
        else:
            rig = _mekanik(kel, bagian, v, milik, ubah, skala, bentuk, w0, daftar_gerak)

    halus_siluet = None
    if catatan_halus:
        luas = sum(c["luas"] for c in catatan_halus)
        halus_siluet = dict(
            awal=round(sum(c["awal"] * c["luas"] for c in catatan_halus) / luas, 2),
            akhir=round(sum(c["akhir"] * c["luas"] for c in catatan_halus) / luas, 2),
            putaran=max(c["putaran"] for c in catatan_halus))
    sisi_tepi = np.sort(np.stack([muka, np.roll(muka, -1, axis=1)], -1).reshape(-1, 2), axis=1)
    tepi, pakai = np.unique(sisi_tepi, axis=0, return_counts=True)
    return dict(
        v=v, muka=muka, uv=uv_muka, sisi=sisi_muka, normal=nv, atlas=atlas,
        peta_normal=normal, tepi=tepi, rig=rig,
        param={k: v for k, v in p.items() if k != "wajah_dekat"},    # foto tidak ikut tersimpan
        statistik=dict(
            acuan="depan" if p.get("keluarga") == "humanoid" and {"depan", "belakang"} <= set(tampilan)
            and {"kiri", "kanan"} & set(tampilan) else None,
            lengan_kunci=lengan_kunci,
            polygon=len(muka), jenis="triangle" if tri_mode else "quad",
            verteks=len(v), segitiga_glb=len(muka) if tri_mode else 2 * len(muka),
            tertutup_rapat=bool((pakai == 2).all()),
            ukuran_cm=[round(float(a) * 100, 1) for a in np.ptp(v, axis=0)],
            tampilan=[s for s in mesher.SISI if s in rapi],
            bagian=len(mesh), tulang=0 if rig is None else len(rig["nama"]),
            gerakan=0 if rig is None else len(rig["klip"]) - 1,
            siluet=halus_siluet, miring=laporan_miring,
            audit_tampilan=getattr(bentuk, "audit_tampilan", {})))


# ---------------------------------------------------------------- humanoid
def _xy(v, bentuk):
    """Verteks mesh (satuan peta) -> (kolom, baris) pada peta."""
    return np.c_[v[:, 0] + bentuk.W / 2 + mesher.M - 0.5, bentuk.H / 2 - v[:, 1] + mesher.M - 0.5]


def _ke_3d(uv, bentuk, tengah):
    u, t = uv
    kol, bar = mesher.M + u * bentuk.W - 0.5, mesher.M + t * bentuk.H - 0.5
    z = float(ndimage.map_coordinates(tengah, [[bar], [kol]], order=1, mode="nearest")[0])
    return np.array([(u - 0.5) * bentuk.W, (0.5 - t) * bentuk.H, z]), np.array([kol, bar])


# gerakan yang bertumpu pada lengan: tidak dibuat bila lengan menyatu dengan badan
GERAK_LENGAN = ("Interact", "Gesture", "Attack", "Cast", "Climb", "Swing", "Hang", "Reach",
                "Pistol", "Sniper", "Hammer", "Handstand", "Wave")


def _kunci_lengan(idx, bobot):
    """Seluruh bobot lengan dipindah ke dada: lengan dan benda yang dipegang ikut badan."""
    penuh = np.zeros((len(idx), len(rangka.SENDI)))
    for k in range(idx.shape[1]):
        np.add.at(penuh, (np.arange(len(idx)), idx[:, k].astype(int)), bobot[:, k])
    dada = rangka.SENDI.index("dada")
    for nama in ("bahu", "siku", "tangan"):
        for sisi in "AB":
            j = rangka.SENDI.index(nama + sisi)
            penuh[:, dada] += penuh[:, j]
            penuh[:, j] = 0
    return rangka.rapikan_bobot(penuh)


def _siapkan_humanoid(titik, bentuk, v, q):
    tengah = (bentuk.zf + bentuk.zb) / 2
    P, px = {}, {}
    for k, uv in titik.items():
        P[k], px[k] = _ke_3d(uv, bentuk, tengah)
    idx, bobot = rangka.bobot(_xy(v, bentuk), bentuk.mask, px, q)
    if bentuk.sdf_samping is not None:
        idx, bobot = _lepas_punggung(v, P, idx, bobot, bentuk.H)
    return dict(P=P, px=px, idx=idx, bobot=bobot)


def _bobot_terpisah(data, bentuk, v, q, milik):
    """Badan dan pakaian tidak ikut tulang lengan; tiap lengan hanya ikut tulangnya sendiri."""
    badan = milik == 0
    xy = _xy(v, bentuk)
    muka = q[(q < badan.sum()).all(1)]                    # badan adalah mesh pertama
    idx, nilai = rangka.bobot(xy[badan], bentuk.mask, data["px"], muka, lengan=False)
    data["idx"][badan], data["bobot"][badan] = idx, nilai
    for n in (1, 2):
        ini = milik == n
        # lengan di kiri gambar memakai rantai sendi yang berada di sisi itu
        x = xy[ini, 0].mean()
        sisi = min("AB", key=lambda s: abs(data["px"]["tangan" + s][0] - x))
        idx, nilai = rangka.rapikan_bobot(lengan.bobot(xy[ini], data["px"], sisi))
        data["idx"][ini], data["bobot"][ini] = idx, nilai


def _lepas_punggung(v, P, idx, bobot, tinggi):
    """Ada foto samping: apa pun yang jauh di belakang / depan lengan (cangkang, sirip, ekor)
    tidak ikut terangkat bersama lengan, melainkan ikut dada."""
    penuh = np.zeros((len(v), len(rangka.SENDI)))
    np.put_along_axis(penuh, idx.astype(int), 0, 1)
    for k in range(idx.shape[1]):
        np.add.at(penuh, (np.arange(len(v)), idx[:, k].astype(int)), bobot[:, k])
    dada = rangka.SENDI.index("dada")
    for sisi in "AB":
        jauh = np.clip((np.abs(v[:, 2] - P["bahu" + sisi][2]) - 0.065 * tinggi) / (0.04 * tinggi), 0, 1)
        for nama in ("bahu", "siku", "tangan"):
            j = rangka.SENDI.index(nama + sisi)
            pindah = penuh[:, j] * jauh
            penuh[:, j] -= pindah
            penuh[:, dada] += pindah
    return rangka.rapikan_bobot(penuh)


def _pertahankan_titik_ujung(r, posisi):
    """Simpan titik endpoint non-sendinya untuk kebutuhan perhitungan klip."""
    r.P.update({k: nilai for k, nilai in posisi.items() if k not in r.P})
    return r


def _humanoid(kel, data, v, ubah, daftar, kecuali=()):
    P = {k: ubah(a) for k, a in data["P"].items()}
    idx, bobot = data["idx"], data["bobot"]
    r = _pertahankan_titik_ujung(pose.Rangka(P, v, idx, bobot), P)
    if kel == "primata":
        daftar = list(PRIMATA) if daftar is None else [g for g in daftar if g in PRIMATA]
    klip, benda = pose.buat_klip(r, daftar, kecuali)
    pos = np.array([P[j] for j in rangka.SENDI])
    induk = [rangka.SENDI.index(rangka.INDUK[j]) if j in rangka.INDUK else -1 for j in rangka.SENDI]
    lokal = pos - np.array([pos[i] if i >= 0 else 0 * pos[0] for i in induk])
    for c in klip:
        geser = np.tile(lokal, (len(c["waktu"]), 1, 1))
        geser[:, 0] = c.pop("akar")
        c.update(geser=geser, skala=None)
    return dict(nama=list(rangka.SENDI), induk=induk, pos=pos, idx=idx, bobot=bobot, klip=klip,
                properti=benda)


# ---------------------------------------------------------------- rantai (hewan, tanaman, lengan robot)
def _susun_rantai(kel, p, titik):
    """Dari titik editor: daftar sendi, induk, dan rantai."""
    contoh = templat.RANTAI[kel][0](p.get("opsi") or {})
    nama, induk_nama, ujung_nama, rantai = ["akar"], [None], ["akar"], []
    for r in contoh:
        n = len(r["titik"]) - 1
        sendi = []
        for i in range(n):
            sendi.append(len(nama))
            nama.append(f"{r['nama']}{i}")
            induk_nama.append(f"{r['nama']}{i - 1}" if i else r["induk"])
            ujung_nama.append(f"{r['nama']}{i + 1}" if i < n - 1 else f"{r['nama']}_ujung")
        rantai.append(dict(r, sendi=sendi))
    induk = [-1 if x is None else nama.index(x) for x in induk_nama]
    # sendi harus selalu sesudah induknya
    assert all(i < j for j, i in enumerate(induk)), kel
    return nama, induk, ujung_nama, rantai


def _siapkan_rantai(kel, p, titik, bentuk, v, q):
    nama, induk, ujung_nama, rantai = _susun_rantai(kel, p, titik)
    tengah = (bentuk.zf + bentuk.zb) / 2
    P3, P2 = {}, {}
    for k, uv in titik.items():
        P3[k], P2[k] = _ke_3d(uv, bentuk, tengah)
    samping = p.get("foto") == "samping"

    # pasangan kaki kiri/kanan yang berimpit di foto samping: cukup satu yang memegang kulit
    pasangan, mati, lebar = [], set(), max(bentuk.W, bentuk.H)
    if samping:
        for a in rantai:
            if a["peran"] != "kaki" or a["sisi"] < 0:
                continue
            for b in rantai:
                if b["peran"] == "kaki" and b["sisi"] < 0 and b["urut"] == a["urut"]:
                    jarak = np.linalg.norm(P2[a["nama"] + "_ujung"] - P2[b["nama"] + "_ujung"])
                    if jarak < 0.035 * lebar:
                        mati.update(b["sendi"])
                    else:
                        pasangan.append((a, b))

    segmen = []
    for j, n in enumerate(nama):
        if j == 0:
            ruas = [(P2["akar"], P2["akar"])]
            ruas += [(P2["akar"], P2[r["nama"] + "0"]) for r in rantai if r["induk"] == "akar"]
        else:
            ruas = [] if j in mati else [(P2[n], P2[ujung_nama[j]])]
        segmen.append(ruas)
    idx, bobot = rangka.bobot_umum(_xy(v, bentuk), bentuk.mask, segmen, q)

    pos = np.array([P3[n] for n in nama])
    ujung = np.array([P3[n] for n in ujung_nama])
    ujung[0] = pos[0] + [0, 1, 0]
    v = v.copy()
    # sayap dan sirip jauh lebih tipis daripada badan
    tipis = [j for r in rantai if r["peran"] in ("sayap", "sirip") for j in r["sendi"]]
    if kel in ("ikan", "paus"):
        tipis += [r["sendi"][-1] for r in rantai if r["peran"] == "ekor"]
    if tipis:
        v[:, 2] *= 1 - 0.75 * np.clip((bobot * np.isin(idx, tipis)).sum(1), 0, 1)
    # foto samping: kaki kanan-kiri direnggangkan ke depan dan ke belakang
    for a, b in pasangan:
        for r, tanda in ((a, 1), (b, -1)):
            d = 0.055 * max(bentuk.W, bentuk.H) * tanda
            d = d if p.get("kepala") != "kanan" else -d
            berat = (bobot * np.isin(idx, r["sendi"])).sum(1)
            v[:, 2] += d * berat
            for n, j in enumerate(r["sendi"]):
                pos[j, 2] += d * (0.6 if n == 0 else 1)
                ujung[j, 2] += d
    return dict(nama=nama, induk=induk, rantai=rantai, pos=pos, ujung=ujung, idx=idx, bobot=bobot, v=v)


def _rantai(kel, p, data, v, ubah, daftar):
    pos, ujung = ubah(data["pos"]), ubah(data["ujung"])
    depan = (0, 0, 1)
    if p.get("foto") == "samping":
        depan = (1, 0, 0) if p.get("kepala") == "kanan" else (-1, 0, 0)

    def kerangka():
        k = gerak.Kerangka(data["nama"], data["induk"], pos, ujung, data["rantai"], v,
                           data["idx"], data["bobot"], depan)
        return k

    k = kerangka()
    if kel in TEKUK and p.get("foto") == "atas":
        naik, turun = TEKUK[kel]
        b = gerak.Bingkai(k)
        for r in k.peran("kaki"):
            j = r["sendi"]
            b.ke(j[0], k.U, naik)
            if len(j) > 1:
                b.ke(j[1], -k.U, turun)
        _, _, M, P = gerak._dunia(k, b)
        # pose tekuk ini dijadikan pose istirahat yang baru
        hasil = np.zeros_like(v)
        for c in range(4):
            j = data["idx"][:, c]
            hasil += data["bobot"][:, c, None] * (np.einsum("nij,nj->ni", M[j], v - pos[j]) + P[j])
        ujung = P + np.einsum("nij,nj->ni", M, ujung - pos)
        pos = P
        alas = hasil[:, 1].min()
        hasil[:, 1] -= alas
        pos[:, 1] -= alas
        ujung[:, 1] -= alas
        v[:] = hasil                      # mesh ikut diperbarui
        k = kerangka()
    klip = gerak.klip_hewan(k, kel, [g for g in (daftar or []) if g in gerak.G])
    return dict(nama=data["nama"], induk=data["induk"], pos=pos, idx=data["idx"], bobot=data["bobot"],
                klip=klip, properti={})


# ---------------------------------------------------------------- benda dan mesin
def _mekanik(kel, bagian, v, milik, ubah, skala, bentuk, w0, daftar):
    px = bentuk.W / w0                      # piksel potongan -> piksel peta
    W, H = bentuk.W, bentuk.H
    ke3d = lambda titik: ubah(np.array([titik[0] * px - W / 2, H / 2 - titik[1] * px, 0.0]))
    nama, induk, pos, rinci = ["akar"], [-1], [np.zeros(3)], []
    depan_z = float(v[:, 2].max())

    def tambah(n, posisi, **isi):
        nama.append(n)
        induk.append(0)
        pos.append(np.asarray(posisi, float))
        rinci.append(dict(isi, nama=n, sendi=len(nama) - 1))

    for b in bagian:
        tambah(b["nama"], ke3d(b["poros"]), bentuk=b["bentuk"], pusat=ke3d(b["pusat"]),
               lebar=b["ukuran"][0] * px * skala, tinggi=b["ukuran"][1] * px * skala,
               radius=b["radius"] * px * skala)
    nomor_sendi = {n + 1: n + 1 for n in range(len(bagian))}

    lebar, tinggi = np.ptp(v[:, 0]), np.ptp(v[:, 1])
    if kel == "jam":
        tengah = np.array([0.0, tinggi / 2, depan_z + 0.004 * tinggi])
        r = min(lebar, tinggi) / 2
        for n in ("_jam", "_menit"):
            tambah(n, tengah + [0, 0, 0.012 * r if n == "_menit" else 0], benda="jarum" + n, radius=r)
    if kel == "engkol":
        disk = rinci[0]
        tambah("_batang", [disk["pusat"][0], disk["pusat"][1], depan_z], benda="batang")
    if kel == "konveyor":
        a, b = rinci[0], rinci[1]
        for i in range(3):
            tambah(f"_kotak{i}", [a["pusat"][0], a["pusat"][1] + a["radius"] * 1.9, 0.0], benda=f"kotak{i}",
                   lebar=abs(b["pusat"][0] - a["pusat"][0]) * 0.16, jarak=b["pusat"][0] - a["pusat"][0])

    pos = np.array(pos)
    sendi = np.array([nomor_sendi.get(int(m), 0) for m in milik])
    idx = np.zeros((len(v), 4), np.uint8)
    idx[:, 0] = sendi
    bobot = np.zeros((len(v), 4), np.float32)
    bobot[:, 0] = 1
    ujung = pos + [0, 1, 0]
    k = gerak.Kerangka(nama, induk, pos, ujung, [], v, idx, bobot, (0, 0, 1))
    klip, benda = mekanik.klip_mekanik(k, kel, daftar or [], rinci)
    return dict(nama=nama, induk=induk, pos=pos, idx=idx, bobot=bobot, klip=klip, properti=benda)
