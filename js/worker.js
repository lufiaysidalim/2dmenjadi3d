// Semua pemindaian dan pembentukan 3D (Python) berjalan di sini supaya halaman tidak macet.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

let python = null, pyodide = null;

const lapor = (teks, persen = null) => postMessage({ tipe: "kemajuan", teks, persen });

async function siapkanPython() {
  if (python) return python;
  lapor("Memuat Python di browser (sekali saja, agak lama)...", 3);
  const py = await loadPyodide();
  lapor("Memuat pustaka NumPy, SciPy, OpenCV...", 6);
  await py.loadPackage(["numpy", "scipy", "opencv-python"]);
  for (const nama of ["views.py", "pindai.py", "wajah.py", "kepala.py", "mesher.py", "export.py", "rangka.py", "templat.py", "pose.py", "gerak.py",
                     "mekanik.py", "properti.py", "miring.py", "cetakan.py", "perkiraan.py", "lembar.py", "lengan.py", "astra.py", "astra_hewan.py", "proporsi.py", "acuan_astra.py", "figur.py", "figur_kaki4.py", "figur_lain.py", "figur_orang.py", "figur_mc_data.py", "bulu.py", "kepala_mata.py", "anatomi.py", "optimasi_iteratif.py", "checkpoint.py", "cocokkan.py", "kepala_kucing.py", "hewan.py", "katak.py", "manusia.py", "audit_geometri.py", "validasi_panel.py", "registrasi_tampilan.py", "satwa.py", "satwa_potong.py", "ekspor_pose.py", "reliabilitas.py", "audit_rekonstruksi.py", "rekonstruksi.py", "template_anatomi.py", "visual_hull.py", "alur.py", "jembatan.py"]) {
    const r = await fetch(new URL(`../py/${nama}`, import.meta.url));
    if (!r.ok) throw new Error(`File py/${nama} tidak ditemukan.`);
    py.FS.writeFile(nama, await r.text());
  }
  // detektor wajah klasik OpenCV (bukan layanan AI), dipakai untuk memahat lekuk wajah
  const xml = await fetch(new URL("../data/wajah.xml", import.meta.url));
  if (xml.ok) py.FS.writeFile("wajah.xml", await xml.text());
  const proporsi = await fetch(new URL("../data/proporsi_astra.json", import.meta.url));
  if (proporsi.ok) py.FS.writeFile("proporsi_astra.json", await proporsi.text());
  const acuan = await fetch(new URL("../data/astra_karakter.json", import.meta.url));
  if (acuan.ok) py.FS.writeFile("astra_karakter.json", await acuan.text());
  const satwa = await fetch(new URL("../data/satwa.json", import.meta.url));
  if (satwa.ok) py.FS.writeFile("satwa.json", await satwa.text());
  py.runPython("import sys; sys.path.insert(0, '.')");
  pyodide = py;
  python = py.pyimport("jembatan");
  return python;
}

const keJs = hasil => {
  if (!hasil?.toJs) return hasil;
  const js = hasil.toJs({ dict_converter: Object.fromEntries });
  hasil.destroy();
  return js;
};

async function bangun({ tampilan, param }) {
  const py = await siapkanPython();
  const hasil = keJs(py.bangun(tampilan, JSON.stringify(param), (teks, persen) => lapor(teks, persen)));
  lapor("Selesai.", 100);
  return hasil;
}

const perintah = {
  async latar({ rgba, w, h, isiCelah, metode }) {
    const py = await siapkanPython();
    lapor("Memisahkan objek dari background...");
    return keJs(py.latar(rgba, w, h, isiCelah, metode)) ?? null;
  },
  async rapikan({ rgba, w, h, alpha, kuas, isiCelah }) {
    const py = await siapkanPython();
    lapor("Memperbaiki pemisahan (GrabCut)...");
    return keJs(py.rapikan(rgba, w, h, alpha, kuas, isiCelah)) ?? null;
  },
  async pisahkan({ alpha, w, h, satukan }) {
    const py = await siapkanPython();
    return keJs(py.pisahkan(alpha, w, h, satukan)).map(x => (x instanceof Map ? Object.fromEntries(x) : x));
  },
  async lembar({ rgba, w, h, paksa, isi }) {
    const py = await siapkanPython();
    lapor("Membaca lembar 12 kotak...");
    return keJs(py.pisah_lembar(rgba, w, h, paksa, isi)) ?? null;
  },
  async mata({ rgba, w, h }) {
    const py = await siapkanPython();
    return py.mata(rgba, w, h) ?? null;
  },
  async titik({ rgba, w, h, param }) {
    const py = await siapkanPython();
    return py.titik(rgba, w, h, param);
  },
  async daftar_template_anatomi() {
    const py = await siapkanPython();
    return keJs(py.daftar_template_anatomi()).map(x => (x instanceof Map ? Object.fromEntries(x) : x));
  },
  async audit_struktur_template_rangka({ keluarga = null, opsi = {} } = {}) {
    const py = await siapkanPython();
    return keJs(py.audit_struktur_template_rangka(keluarga, JSON.stringify(opsi)));
  },
  async validasi_template_anatomi({ keluarga, bagian }) {
    const py = await siapkanPython();
    return keJs(py.validasi_template_anatomi(keluarga, JSON.stringify(bagian)));
  },
  async audit_provenance_template_anatomi({ keluarga, bagian }) {
    const py = await siapkanPython();
    return keJs(py.audit_provenance_template_anatomi(keluarga, JSON.stringify(bagian)));
  },
  async buat_rencana_rekonstruksi_anatomi({ mode, keluarga, tampilan, bukti }) {
    const py = await siapkanPython();
    return keJs(py.buat_rencana_rekonstruksi_anatomi(
      mode, keluarga, JSON.stringify(tampilan), JSON.stringify(bukti)
    ));
  },
  async audit_referensi_enam_tampilan({ tampilan }) {
    const py = await siapkanPython();
    lapor("Memeriksa kelengkapan dan kualitas enam foto referensi...");
    return keJs(py.audit_referensi_enam_tampilan(tampilan));
  },
  async audit_konsistensi_enam_tampilan({ tampilan }) {
    const py = await siapkanPython();
    lapor("Membandingkan ukuran dan kemiripan siluet enam tampilan...");
    return keJs(py.audit_konsistensi_enam_tampilan(tampilan));
  },
  async bangun_visual_hull_enam_tampilan({ masks, resolusi = 32, penghalusan = 0 }) {
    const py = await siapkanPython();
    lapor("Membangun kandidat volume dari irisan enam siluet...");
    return keJs(py.bangun_visual_hull_enam_tampilan(JSON.stringify(masks), resolusi, penghalusan));
  },
  async haluskan_mesh_visual_hull_tervalidasi({ vertices, faces, iterasi = 5 }) {
    const py = await siapkanPython();
    lapor("Menghaluskan kandidat mesh dan memeriksa kualitas sebelum/sesudah...");
    return keJs(py.haluskan_mesh_visual_hull_tervalidasi(
      JSON.stringify(vertices), JSON.stringify(faces), iterasi
    ));
  },
  async audit_tepi_mask_visual_hull({ masks, margin_piksel = 1 }) {
    const py = await siapkanPython();
    return keJs(py.audit_tepi_mask_visual_hull(JSON.stringify(masks), margin_piksel));
  },
  async audit_komponen_mask_visual_hull({ masks, minimum_komponen = 2 }) {
    const py = await siapkanPython();
    return keJs(py.audit_komponen_mask_visual_hull(JSON.stringify(masks), minimum_komponen));
  },
  async audit_deformasi_pose({ vertices_awal, vertices_pose, faces = null }) {
    const py = await siapkanPython();
    return keJs(py.audit_deformasi_pose(JSON.stringify(vertices_awal), JSON.stringify(vertices_pose), faces === null ? null : JSON.stringify(faces)));
  },
  async audit_kontinuitas_animasi_pose({ frames_vertex, faces = null }) {
    const py = await siapkanPython();
    return keJs(py.audit_kontinuitas_animasi_pose(JSON.stringify(frames_vertex), faces === null ? null : JSON.stringify(faces)));
  },
  async audit_volume_animasi_pose({ frames_vertex, faces, mesh_tertutup = false }) {
    const py = await siapkanPython();
    return keJs(py.audit_volume_animasi_pose(JSON.stringify(frames_vertex), JSON.stringify(faces), mesh_tertutup));
  },
  async audit_kedekatan_bagian_pose({ frames_bagian, ambang_kedekatan = 0.01, jumlah_sampel_maks = 5000 }) {
    const py = await siapkanPython();
    return keJs(py.audit_kedekatan_bagian_pose(JSON.stringify(frames_bagian), ambang_kedekatan, jumlah_sampel_maks));
  },
  async audit_kedekatan_permukaan_mesh_pose({ frames_bagian, ambang_kedekatan = 0.01, jumlah_sampel_maks = 2000 }) {
    const py = await siapkanPython();
    return keJs(py.audit_kedekatan_permukaan_mesh_pose(JSON.stringify(frames_bagian), ambang_kedekatan, jumlah_sampel_maks));
  },
  async audit_integritas_mesh_animasi_pose({ frames_bagian, mesh_tertutup = false, toleransi_irisan = 1e-9, batas_pasangan = 100000 }) {
    const py = await siapkanPython();
    return keJs(py.audit_integritas_mesh_animasi_pose(JSON.stringify(frames_bagian), mesh_tertutup, toleransi_irisan, batas_pasangan));
  },
  async audit_irisan_mesh_antarbagian_pose({ frames_bagian, toleransi = 1e-9, batas_pasangan = 100000 }) {
    const py = await siapkanPython();
    return keJs(py.audit_irisan_mesh_antarbagian_pose(JSON.stringify(frames_bagian), toleransi, batas_pasangan));
  },
  async audit_alignment_mask_visual_hull({ masks, toleransi = 0.15 }) {
    const py = await siapkanPython();
    return keJs(py.audit_alignment_mask_visual_hull(JSON.stringify(masks), toleransi));
  },
  async evaluasi_proyeksi_siluet_visual_hull({ occupied, masks }) {
    const py = await siapkanPython();
    return keJs(py.evaluasi_proyeksi_siluet_visual_hull(
      JSON.stringify(occupied), JSON.stringify(masks)
    ));
  },
  async hitung_normal_visual_hull({ vertices, faces }) {
    const py = await siapkanPython();
    lapor("Menghitung normal permukaan untuk pencahayaan dan shading mesh...");
    return keJs(py.hitung_normal_visual_hull(
      JSON.stringify(vertices), JSON.stringify(faces)
    ));
  },
  async hitung_normal_muka_visual_hull({ vertices, faces }) {
    const py = await siapkanPython();
    lapor("Menghitung normal dan luas setiap muka segitiga...");
    return keJs(py.hitung_normal_muka_visual_hull(
      JSON.stringify(vertices), JSON.stringify(faces)
    ));
  },
  async nilai_referensi({ alpha, w, h }) {
    const py = await siapkanPython();
    return keJs(py.nilai_referensi(alpha, w, h));
  },
  async peta({ rgba, w, h }) {
    const py = await siapkanPython();
    lapor("Memuat scikit-image (sekali saja)...");
    await pyodide.loadPackage("scikit-image");
    lapor("Memindai kontur, bagian, dan kedalaman...");
    return keJs(py.peta(rgba, w, h));
  },
  bangun,
  async ekspor_checkpoint_geometri({ nomor }) {
    const py = await siapkanPython();
    const data = keJs(py.ekspor_checkpoint_geometri(nomor));
    return data ?? null;
  },
  async validasi_checkpoint_geometri({ data }) {
    const py = await siapkanPython();
    return keJs(py.validasi_checkpoint_geometri(data));
  },
  async pulihkan_checkpoint_geometri({ data }) {
    const py = await siapkanPython();
    lapor("Memulihkan mesh dari checkpoint...");
    return keJs(py.pulihkan_checkpoint_geometri(data));
  },
  async orientasikan_mesh({ vertices, faces }) {
    const py = await siapkanPython();
    lapor("Menganalisis dan mengorientasikan muka mesh...");
    return keJs(py.orientasikan_mesh(JSON.stringify(vertices), JSON.stringify(faces)));
  },
  async bersihkan_topologi_mesh({ vertices, faces, toleransi_luas = 1e-12 }) {
    const py = await siapkanPython();
    lapor("Mengaudit dan menyiapkan pembersihan muka mesh...");
    return keJs(py.bersihkan_topologi_mesh(JSON.stringify(vertices), JSON.stringify(faces), toleransi_luas));
  },
  async usulkan_perbaikan_topologi_mesh({ vertices, faces, toleransi_luas = 1e-12, views = [] }) {
    const py = await siapkanPython();
    lapor("Menjalankan audit, pembersihan konservatif, orientasi, dan audit ulang...");
    return keJs(py.usulkan_perbaikan_topologi_mesh(
      JSON.stringify(vertices), JSON.stringify(faces), toleransi_luas, JSON.stringify(views)
    ));
  },
  async ekspor({ nomor, jenis, nama, saat }) {
    const py = await siapkanPython();
    lapor("Menyiapkan file unduhan...");
    return keJs(py.ekspor(nomor, jenis, nama, saat)) ?? null;
  },
};

onmessage = async ({ data: { id, cmd, args } }) => {
  try {
    postMessage({ tipe: "hasil", id, hasil: await perintah[cmd](args) });
  } catch (e) {
    console.error(e);
    // ambil baris terakhir pesan Python
    const pesan = String(e.message ?? e).trim().split("\n").pop().replace(/^\w*Error: /, "");
    postMessage({ tipe: "galat", id, pesan });
  }
};
