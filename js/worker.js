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
  for (const nama of ["views.py", "pindai.py", "mesher.py", "export.py", "rangka.py", "templat.py", "pose.py", "gerak.py",
                     "mekanik.py", "properti.py", "miring.py", "cetakan.py", "perkiraan.py", "hewan.py", "ekspor_pose.py", "alur.py", "jembatan.py"]) {
    const r = await fetch(new URL(`../py/${nama}`, import.meta.url));
    if (!r.ok) throw new Error(`File py/${nama} tidak ditemukan.`);
    py.FS.writeFile(nama, await r.text());
  }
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
  async titik({ rgba, w, h, param }) {
    const py = await siapkanPython();
    return py.titik(rgba, w, h, param);
  },
  async peta({ rgba, w, h }) {
    const py = await siapkanPython();
    lapor("Memuat scikit-image (sekali saja)...");
    await pyodide.loadPackage("scikit-image");
    lapor("Memindai kontur, bagian, dan kedalaman...");
    return keJs(py.peta(rgba, w, h));
  },
  bangun,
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
