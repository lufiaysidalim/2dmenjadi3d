// Penandaan mata pada lembar hewan: satu ketukan di foto samping (wajib), dua di foto wajah (opsional).
// Titik ini dipakai supaya mata dari foto depan dan foto samping jatuh di tempat yang sama pada kepala 3D.
const DAERAH = [0.46, 0.75];          // bagian foto samping yang ditampilkan: kepala ada di kiri atas

function posisi(c, e) {
  const r = c.getBoundingClientRect();
  return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
}

function lingkar(x, c, fx, fy) {
  x.beginPath();
  x.arc(fx * c.width, fy * c.height, Math.max(6, c.width / 45), 0, 2 * Math.PI);
  x.lineWidth = Math.max(2, c.width / 160);
  x.strokeStyle = "#ff2d2d";
  x.stroke();
}

export function gambarMata({ samping, kotak, depan }) {
  const s = document.querySelector("#mataSamping"), d = document.querySelector("#mataDepan");
  const [x0, y0, w, h] = kotak;
  const lebar = Math.round(w * DAERAH[0]), tinggi = Math.round(h * DAERAH[1]);
  const ulangSamping = () => {
    s.width = 600;
    s.height = Math.round(600 * tinggi / lebar);
    const x = s.getContext("2d");
    x.drawImage(samping.canvas, x0, y0, lebar, tinggi, 0, 0, s.width, s.height);
    if (samping.mata) lingkar(x, s, samping.mata[0] / DAERAH[0], samping.mata[1] / DAERAH[1]);
    document.querySelector("#mataStatus").textContent = samping.mata
      ? "Mata samping sudah ditandai. Ketuk lagi bila meleset."
      : "Belum ditandai: ketuk tepat di tengah mata pada foto samping.";
  };
  s.onclick = e => {
    const [fx, fy] = posisi(s, e);
    samping.mata = [fx * DAERAH[0], fy * DAERAH[1]];
    ulangSamping();
  };
  ulangSamping();

  d.hidden = !depan.dekat;
  if (!depan.dekat) return;
  const ulangDepan = () => {
    d.width = 600;
    d.height = Math.round(600 * depan.dekat.height / depan.dekat.width);
    const x = d.getContext("2d");
    x.drawImage(depan.dekat, 0, 0, d.width, d.height);
    for (const [fx, fy] of depan.mataDepan ?? []) lingkar(x, d, fx, fy);
  };
  d.onclick = e => {
    if ((depan.mataDepan?.length ?? 0) >= 2) depan.mataDepan = [];
    (depan.mataDepan ??= []).push(posisi(d, e));
    ulangDepan();
  };
  ulangDepan();
}
