// Editor titik rangka (geser) dan editor kuas untuk memperbaiki pemisahan latar.
const $ = s => document.querySelector(s);

// posisi penunjuk dalam piksel kanvas yang ditampilkan dengan object-fit: contain
export function posisiKanvas(kanvas, e) {
  const r = kanvas.getBoundingClientRect();
  const sk = Math.min(r.width / kanvas.width, r.height / kanvas.height);
  return [(e.clientX - r.left - (r.width - kanvas.width * sk) / 2) / sk,
          (e.clientY - r.top - (r.height - kanvas.height * sk) / 2) / sk];
}

export function buatEditorTitik(kanvas) {
  let data = null, gambar = null, kotak = null, seret = null, sk = 1;

  const posisi = n => [(kotak[0] + data.titik[n][0] * kotak[2]) * sk, (kotak[1] + data.titik[n][1] * kotak[3]) * sk];

  function lukis() {
    const c = kanvas.getContext("2d");
    c.clearRect(0, 0, kanvas.width, kanvas.height);
    c.drawImage(gambar, 0, 0, kanvas.width, kanvas.height);
    c.strokeStyle = "#ffe000";
    c.lineWidth = 3;
    for (const [jenis, a, b] of data.bentuk) {
      const p = posisi(a), q = posisi(b);
      c.beginPath();
      if (jenis === "garis") { c.moveTo(...p); c.lineTo(...q); }
      else if (jenis === "lingkaran") c.arc(...p, Math.hypot(q[0] - p[0], q[1] - p[1]), 0, 7);
      else c.rect(p[0], p[1], q[0] - p[0], q[1] - p[1]);
      c.stroke();
    }
    for (const n of Object.keys(data.titik)) {
      c.beginPath();
      c.arc(...posisi(n), n === seret ? 12 : 7, 0, 7);
      c.fillStyle = n.endsWith("_poros") ? "#ef4444" : /A(\d|_|$)/.test(n) ? "#22c55e" : /B(\d|_|$)/.test(n) ? "#f97316" : "#38bdf8";
      c.fill();
    }
  }

  const uv = e => {
    const [x, y] = posisiKanvas(kanvas, e);
    return [(x / sk - kotak[0]) / kotak[2], (y / sk - kotak[1]) / kotak[3]].map(a => Math.max(0, Math.min(1, a)));
  };
  kanvas.onpointerdown = e => {
    if (!data) return;
    const [x, y] = posisiKanvas(kanvas, e);
    let jarak = 34;
    for (const n of Object.keys(data.titik)) {
      const p = posisi(n), d = Math.hypot(p[0] - x, p[1] - y);
      if (d < jarak) { jarak = d; seret = n; }
    }
    if (!seret) return;
    kanvas.setPointerCapture(e.pointerId);
    lukis();
  };
  kanvas.onpointermove = e => {
    if (!seret) return;
    data.titik[seret] = uv(e);
    lukis();
  };
  kanvas.onpointerup = kanvas.onpointercancel = () => { if (seret) { seret = null; lukis(); } };

  return {
    // g: kanvas objek, k: [x, y, w, h] kotak rapat, d: {titik, bentuk} (diubah langsung saat digeser)
    pasang(g, k, d) {
      gambar = g; kotak = k; data = d; seret = null;
      sk = 700 / Math.max(g.width, g.height);
      kanvas.width = Math.round(g.width * sk);
      kanvas.height = Math.round(g.height * sk);
      lukis();
    },
  };
}

// Kuas: coretan "simpan" (1) atau "buang" (2) di atas foto asli.
export function buatKuas(proses, selesai) {
  const wadah = $("#kuas"), kanvas = $("#kanvasKuas");
  let p = null, coret = null, jenis = 1, menyeret = false;

  function lukis() {
    const c = kanvas.getContext("2d");
    c.clearRect(0, 0, kanvas.width, kanvas.height);
    c.globalAlpha = 0.28;
    c.drawImage(p.asli, 0, 0);
    c.globalAlpha = 1;
    c.drawImage(p.canvas, 0, 0);
    c.globalAlpha = 0.55;
    c.drawImage(coret, 0, 0);
    c.globalAlpha = 1;
  }
  function titik(e) {
    const [x, y] = posisiKanvas(kanvas, e);
    const c = coret.getContext("2d");
    c.fillStyle = jenis === 1 ? "#00ff00" : "#ff0000";
    c.beginPath();
    c.arc(x, y, +$("#ukuranKuas").value * Math.max(kanvas.width, kanvas.height) / 800, 0, 7);
    c.fill();
    lukis();
  }
  kanvas.onpointerdown = e => { menyeret = true; kanvas.setPointerCapture(e.pointerId); titik(e); };
  kanvas.onpointermove = e => menyeret && titik(e);
  kanvas.onpointerup = kanvas.onpointercancel = () => { menyeret = false; };
  wadah.querySelectorAll("[data-kuas]").forEach(b => b.onclick = () => {
    jenis = +b.dataset.kuas;
    wadah.querySelectorAll("[data-kuas]").forEach(x => x.classList.toggle("aktif", x === b));
  });
  $("#kuasUlang").onclick = async () => {
    const d = coret.getContext("2d").getImageData(0, 0, coret.width, coret.height).data;
    const tanda = new Uint8Array(coret.width * coret.height);
    for (let i = 0; i < tanda.length; i++)
      if (d[i * 4 + 3] > 100) tanda[i] = d[i * 4 + 1] > d[i * 4] ? 1 : 2;
    await proses(p, tanda);
    lukis();
  };
  $("#kuasSelesai").onclick = () => { wadah.hidden = true; selesai(); };

  return potongan => {
    p = potongan;
    kanvas.width = p.asli.width;
    kanvas.height = p.asli.height;
    coret = Object.assign(document.createElement("canvas"), { width: p.asli.width, height: p.asli.height });
    wadah.hidden = false;
    lukis();
  };
}
