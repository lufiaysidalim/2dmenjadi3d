"""Membaca docs/Basis_Pengetahuan.xlsx yang sudah diubah, lalu menulis data/pengetahuan.json.

    python alat/excel_ke_pengetahuan.py [berkas.xlsx]
"""

import sys
from pathlib import Path

import openpyxl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from buat_pengetahuan import AKAR, BENTUK, ISI, KOLOM, KOLOM_BAHAN, tulis_json  # noqa: E402


def baris(ws, kepala):
    nama = [c.value for c in ws[1]]
    assert nama[:len(kepala)] == kepala, f"judul kolom lembar '{ws.title}' berubah: {nama}"
    for r in ws.iter_rows(min_row=2, values_only=True):
        if r[0]:
            yield ["" if x is None else x for x in r[:len(kepala)]]


def main(sumber):
    wb = openpyxl.load_workbook(sumber)
    bahan = {}
    for k, nama, tekstur, pola, kasar, logam, ukuran, kuat, serat in baris(wb["Bahan"], KOLOM_BAHAN):
        bahan[k] = dict(nama=nama, tekstur=tekstur, pola=pola, kasar=float(kasar), logam=float(logam),
                        ukuran=float(ukuran), kuat=float(kuat), serat=float(serat))
    entri = {}
    for r in baris(wb["Basis Pengetahuan"], KOLOM):
        kode, *_, b, bentuk, rasio, isi, depan, belakang, atas, bawah, samping, sendi, tambah = r
        assert b in bahan, f"{kode}: bahan '{b}' tidak ada di lembar Bahan"
        assert bentuk in BENTUK and isi in ISI, f"{kode}: pilihan bentuk/isi tidak dikenal"
        lain = {}
        for x in filter(None, (s.strip() for s in str(tambah).split(","))):
            n, _, v = x.partition("=")
            lain[n] = v or True
        entri[kode] = dict(bahan=b, bentuk=bentuk, rasio=float(rasio), depan=depan, belakang=belakang, atas=atas,
                           bawah=bawah, samping=samping, sendi=sendi, isi=isi, tambah=lain)
    tulis_json(entri, bahan)
    print(f"{len(entri)} entri, {len(bahan)} bahan -> data/pengetahuan.json")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else AKAR / "docs" / "Basis_Pengetahuan.xlsx")
