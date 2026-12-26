// Menerjemahkan kata kunci pada deskripsi menjadi setelan 3D.
// Ini pencocokan kata kunci, bukan AI bahasa: kata di luar daftar diabaikan.
const ATURAN = [
  [/\b(pipih|tipis|gepeng|flat|thin)\b/, "pipih", { tebal: 0.45 }],
  [/\b(tebal|gemuk|gendut|thick)\b/, "tebal", { tebal: 1.4 }],
  [/\b(bulat|bundar|tabung|silinder|lonjong|organik|round)\b/, "bulat", { bulat: 1 }],
  [/\b(kotak|persegi|balok|kubus|box)\b/, "kotak", { bulat: 0.1, halus: 2 }],
  [/\b(halus|licin|mulus|smooth)\b/, "halus", { halus: 7, relief: 0.15 }],
  [/\b(kasar|bertekstur|ukiran|berukir|detail|rough)\b/, "bertekstur", { relief: 0.8, halus: 3 }],
  [/\b(mengkilap|mengilap|glossy|kilap)\b/, "mengkilap", { kasar: 0.2 }],
  [/\b(doff|dof|matte|kusam)\b/, "doff", { kasar: 0.9 }],
  [/\b(logam|metal|besi|baja|emas|perak|krom)\b/, "logam", { metal: 0.85, kasar: 0.35 }],
  [/\b(kaca|transparan|bening|tembus)\b/, "tembus pandang", { tembus: true, kasar: 0.1 }],
  [/\b(simetris|simetri|symmetric)\b/, "simetris", { simetris: true }],
  [/\b(wajah|muka|kepala|patung)\b/, "wajah/patung", { bulat: 1, tebal: 1.2, kedalaman: 0.7 }],
  [/\b(koin|medali|relief|logo|plakat|lencana)\b/, "relief/koin", { tebal: 0.25, bulat: 0.15, relief: 0.8 }],
  [/\b(makhluk|monster|alien|creature)\b/, "makhluk", { bulat: 1, relief: 0.7, belakang: "samar" }],
  [/\b(patung|tanpa gerak|diam)\b/, "tanpa gerakan", { gerak: false }],
  [/\bbelakang(nya)?\s+polos\b/, "belakang polos", { belakang: "polos" }],
  [/\b(kayu)\b/, "bahan kayu", { bahan: "kayu" }],
  [/\b(besi|baja|logam|metal)\b/, "bahan besi", { bahan: "besi" }],
  [/\b(karet|rubber)\b/, "bahan karet", { bahan: "karet" }],
  [/\b(plastik|plastic)\b/, "bahan plastik", { bahan: "plastik" }],
  [/\b(kain)\b/, "bahan kain", { bahan: "kain" }],
  [/\b(kaca|glass)\b/, "bahan kaca", { bahan: "kaca" }],
  [/\b(keramik|porselen)\b/, "bahan keramik", { bahan: "keramik" }],
  [/\b(batu|stone)\b/, "bahan batu", { bahan: "batu" }],
  [/\b(kertas|kardus|karton)\b/, "bahan kertas", { bahan: "kertas" }],
  [/\b(bulu|berbulu)\b/, "bahan bulu", { bahan: "bulu" }],
  [/\b(sisik|bersisik)\b/, "bahan sisik", { bahan: "sisik_reptil" }],
  [/\b(sisik naga|kulit naga)\b/, "bahan sisik naga", { bahan: "sisik_naga" }],
  [/\b(sisik ular|kulit ular)\b/, "bahan sisik ular", { bahan: "sisik_ular" }],
  [/\b(bulu kucing)\b/, "bahan bulu kucing", { bahan: "bulu_kucing" }],
  [/\b(denim|jins|jeans)\b/, "bahan denim", { bahan: "denim" }],
  [/\b(wol|rajut)\b/, "bahan wol", { bahan: "wol" }],
  [/\b(kulit samak|jaket kulit|mantel kulit|leather)\b/, "bahan kulit samak", { bahan: "kulit_samak" }],
];

export function bacaDeskripsi(teks) {
  const t = teks.toLowerCase();
  const setelan = {}, dikenali = [];
  for (const [pola, label, nilai] of ATURAN) {
    if (!pola.test(t)) continue;
    Object.assign(setelan, nilai);
    dikenali.push(label);
  }
  const tinggi = t.match(/tinggi(?:nya)?\s*[:=]?\s*(\d+(?:[.,]\d+)?)\s*(mm|cm|meter|m)\b/);
  if (tinggi) {
    const skala = { mm: 0.1, cm: 1, m: 100, meter: 100 }[tinggi[2]];
    setelan.tinggi_cm = +(parseFloat(tinggi[1].replace(",", ".")) * skala).toFixed(1);
    dikenali.push(`tinggi ${setelan.tinggi_cm} cm`);
  }
  return { setelan, dikenali };
}
