// Penampil 3D: putar bebas ke segala arah, tombol sudut pandang, garis quad/triangle.
import * as THREE from "three";
import { TrackballControls } from "three/addons/controls/TrackballControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

export function buatViewer(wadah) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.toneMapping = THREE.NeutralToneMapping;
  renderer.toneMappingExposure = 0.8;
  wadah.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x2b3445);
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
  const lampu = new THREE.DirectionalLight(0xffffff, 0.6);
  const kamera = new THREE.PerspectiveCamera(30, 1, 0.001, 1000);
  kamera.add(lampu);
  lampu.position.set(0.5, 0.8, 1);
  scene.add(kamera);

  const kontrol = new TrackballControls(kamera, renderer.domElement);
  kontrol.rotateSpeed = 3;
  kontrol.staticMoving = true;
  kontrol.noPan = false;

  const grup = new THREE.Group();
  scene.add(grup);
  let jarak = 1, garis = null, model = null, putar = true, kecepatan = 1;

  const ukur = () => {
    const w = wadah.clientWidth, h = wadah.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h);
    kamera.aspect = w / h;
    kamera.updateProjectionMatrix();
    kontrol.handleResize();
  };
  // saat ukuran wadah berubah (mis. HP diputar), model dibingkai ulang
  new ResizeObserver(() => {
    ukur();
    if (!model || !wadah.clientWidth) return;
    const arah = kamera.position.clone().sub(kontrol.target).normalize();
    kamera.position.copy(arah).multiplyScalar(jarakPas(arah, kamera.up));
    kontrol.target.set(0, 0, 0);
    kamera.lookAt(0, 0, 0);
  }).observe(wadah);

  const SUDUT = {
    depan: [[0, 0, 1], [0, 1, 0]], belakang: [[0, 0, -1], [0, 1, 0]],
    kiri: [[-1, 0, 0], [0, 1, 0]], kanan: [[1, 0, 0], [0, 1, 0]],
    atas: [[0, 1, 0], [0, 0, -1]], bawah: [[0, -1, 0], [0, 0, 1]],
    serong: [[0.7, 0.35, 0.65], [0, 1, 0]],
  };

  let ukuran = null;                       // setengah ukuran kotak objek

  // jarak terdekat agar ke-8 sudut kotak masuk layar dari arah tertentu
  function jarakPas(arah, atas) {
    if (!ukuran) return jarak;
    const f = arah.clone().negate().normalize();
    const kanan = f.clone().cross(atas).normalize();
    const naik = kanan.clone().cross(f);
    const tv = Math.tan(THREE.MathUtils.degToRad(kamera.fov / 2)), th = tv * kamera.aspect;
    const p = new THREE.Vector3();
    let d = 0;
    for (let i = 0; i < 8; i++) {
      p.set(i & 1 ? 1 : -1, i & 2 ? 1 : -1, i & 4 ? 1 : -1).multiply(ukuran);
      d = Math.max(d, Math.abs(p.dot(kanan)) / th - p.dot(f), Math.abs(p.dot(naik)) / tv - p.dot(f));
    }
    return d * 1.06;
  }

  function lihat(nama) {
    const [p, atas] = SUDUT[nama];
    grup.rotation.set(0, 0, 0);
    kamera.up.set(...atas);
    jarak = jarakPas(new THREE.Vector3(...p).normalize(), new THREE.Vector3(...atas));
    kamera.position.set(...p).normalize().multiplyScalar(jarak);
    kontrol.target.set(0, 0, 0);
    kamera.lookAt(0, 0, 0);
    kontrol.update();
  }

  const buang = obj => obj.traverse(o => {
    o.geometry?.dispose();
    for (const m of [o.material].flat().filter(Boolean)) {
      m.map?.dispose(); m.normalMap?.dispose(); m.dispose();
    }
  });

  let mixer = null, klip = [], kulit = null, unik = null, indeks = null, dijeda = false, isi = null, lantai = null;
  const jam = new THREE.Clock();
  const titik = new THREE.Vector3();

  // posisi verteks mesh setelah mengikuti tulang
  function verteks(mesh, i, hasil) {
    hasil.fromBufferAttribute(mesh.geometry.attributes.position, i);
    if (mesh.isSkinnedMesh) mesh.applyBoneTransform(i, hasil);
    return hasil;
  }

  function perbaruiGaris() {
    if (!garis?.visible || !kulit) return;
    const p = garis.geometry.attributes.position;
    for (const i of unik.keys()) unik.set(i, verteks(kulit, i, unik.get(i)));
    indeks.forEach((v, k) => { const t = unik.get(v); p.setXYZ(k, t.x, t.y, t.z); });
    p.needsUpdate = true;
  }

  // batas seluruh gerakan + properti, supaya kamera pas
  function batas() {
    const kotak = new THREE.Box3();
    const durasi = klip[aktif]?.duration ?? 0;
    for (let k = 0; k < 7; k++) {
      mixer?.setTime(durasi * k / 7);
      model.updateMatrixWorld(true);
      const n = kulit.geometry.attributes.position.count;
      for (let i = 0; i < n; i += 23) kotak.expandByPoint(verteks(kulit, i, titik).applyMatrix4(kulit.matrixWorld));
    }
    mixer?.setTime(0);
    model.updateMatrixWorld(true);
    model.traverse(o => {
      if (o.isMesh && !o.isSkinnedMesh && o !== kulit && o.getWorldScale(titik).x > 0.5) kotak.expandByObject(o);
    });
    return kotak;
  }

  let aktif = 0;
  function bingkai(pertahankanSudut) {
    grup.rotation.set(0, 0, 0);
    isi.position.set(0, 0, 0);
    grup.updateMatrixWorld(true);
    const kotak = batas();
    const pusat = kotak.getCenter(new THREE.Vector3());
    ukuran = kotak.getSize(new THREE.Vector3()).multiplyScalar(0.5);
    isi.position.copy(pusat).negate();
    const radius = ukuran.length();
    kamera.near = radius / 50;
    kamera.far = radius * 60;
    kamera.updateProjectionMatrix();
    if (!pertahankanSudut) return lihat("serong");
    const arah = kamera.position.clone().sub(kontrol.target).normalize();
    jarak = jarakPas(arah, kamera.up);
    kontrol.target.set(0, 0, 0);
    kamera.position.copy(arah).multiplyScalar(jarak);
    kamera.lookAt(0, 0, 0);
  }

  function pose(i, pertahankanSudut = true) {
    aktif = i;
    if (mixer) {
      mixer.stopAllAction();
      mixer.clipAction(klip[i]).reset().play();
    }
    bingkai(pertahankanSudut);
    perbaruiGaris();
  }

  async function muat(glb, dataGaris, pertahankanSudut) {
    const gltf = await new GLTFLoader().parseAsync(glb.slice().buffer, "");
    buang(grup);
    grup.clear();
    model = gltf.scene;
    klip = gltf.animations;
    mixer = klip.length ? new THREE.AnimationMixer(model) : null;
    if (mixer) mixer.timeScale = kecepatan;
    kulit = null;
    model.traverse(o => {
      if (!o.isMesh) return;
      o.frustumCulled = false;
      if (o.material.map && !kulit) {          // mesh pertama = badan; berikutnya helai bulu
        kulit = o;
        Object.assign(o.material, { polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
      }
    });

    indeks = new Uint32Array(dataGaris.slice().buffer);
    unik = new Map();
    const posisi = new Float32Array(indeks.length * 3);
    indeks.forEach((v, k) => {
      if (!unik.has(v)) unik.set(v, new THREE.Vector3().fromBufferAttribute(kulit.geometry.attributes.position, v));
      unik.get(v).toArray(posisi, k * 3);
    });
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(posisi, 3));
    garis = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color: 0x0b0f19, transparent: true, opacity: 0.55 }));
    garis.visible = wadah.dataset.garis === "1";
    garis.frustumCulled = false;
    kulit.add(garis);

    isi = new THREE.Group();
    isi.add(model);
    model.updateMatrixWorld(true);
    const tinggi = new THREE.Box3().setFromObject(kulit).getSize(titik).y;
    lantai = new THREE.GridHelper(tinggi * 3, 24, 0x64748b, 0x3b465e);
    lantai.position.y = -tinggi * 0.002;
    isi.add(lantai);
    grup.add(isi);
    ukur();
    pose(0, pertahankanSudut);
  }

  renderer.setAnimationLoop(() => {
    const dt = Math.min(jam.getDelta(), 0.1);
    if (putar) grup.rotation.y += 0.006;
    if (mixer && !dijeda) { mixer.update(dt); perbaruiGaris(); }
    kontrol.update();
    renderer.render(scene, kamera);
  });
  renderer.domElement.addEventListener("pointerdown", () => { putar = false; wadah.dispatchEvent(new Event("disentuh")); });

  return {
    muat,
    lihat: nama => { putar = false; lihat(nama); },
    putarOtomatis: v => { putar = v; },
    tampilGaris: v => { wadah.dataset.garis = v ? "1" : "0"; if (garis) garis.visible = v; perbaruiGaris(); },
    daftarPose: () => klip.map(k => k.name),
    pose,
    jeda: v => { dijeda = v; },
    laju: v => { if (mixer) mixer.timeScale = v; kecepatan = v; },
    waktu: t => { mixer?.setTime(t * klip[aktif].duration); perbaruiGaris(); },
    saat: () => (mixer ? mixer.clipAction(klip[aktif]).time / klip[aktif].duration : 0),
    aktif: () => klip[aktif]?.name,
    foto: () => { renderer.render(scene, kamera); return renderer.domElement.toDataURL("image/png"); },
  };
}
