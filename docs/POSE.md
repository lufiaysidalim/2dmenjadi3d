# Pose dan gerakan per klasifikasi

Dibuat dari `data/klasifikasi.json` (sumber: Excel klasifikasi). Setiap model juga punya pose **Original**
(sesuai gambar). Pose bisa dicentang satu per satu sebelum diproses dan sebelum diunduh.
Benda **STATIC** tidak perlu pose: centangnya kosong sejak awal (kecuali tanaman).


## STATIC — Benda sehari-hari

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Peralatan makan/minum | Depan | statis | Spin, Lift, Push |

## STATIC — Furnitur

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Furnitur rumah/kantor | Depan | statis | Spin, Lift, Push |

## STATIC — Arsitektur

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Bangunan dan elemen ruang | Depan | statis | Spin |

## STATIC — Alam dan lingkungan

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Batuan dan bentang alam | Depan | statis | Spin |

## STATIC — Vegetasi

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Tanaman statis | Depan | tanaman | Sway, Flutter |

## STATIC — Dekorasi

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Properti visual | Depan | statis | Spin |

## MECHANICAL — Engsel

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Pintu/jendela berengsel | Depan | engsel | Open, Close |

## MECHANICAL — Geser

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Rel linear | Depan | geser | Open, Close |

## MECHANICAL — Tuas

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Lever | Depan | tuas | Activate, Release |

## MECHANICAL — Katup

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Valve | Depan | katup | On, Off |

## MECHANICAL — Lipat

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Folding mechanism | Depan | lipat | Fold, Unfold |

## MECHANICAL — Pegas

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Spring mechanism | Depan | pegas | Compress, Release |

## MECHANICAL — Roda sederhana

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Wheel axle | Depan | roda | Spin, Roll |

## MECHANICAL — Mekanisme pengunci

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Latch/lock | Depan | kunci | Lock, Unlock |

## MACHINE — Transmisi

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Gear train | Depan | gigi | Rotate |

## MACHINE — Crank mechanism

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Crank-slider | Depan | engkol | Cycle |

## MACHINE — Mesin pembakaran

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Piston engine | Depan | piston | Cycle |

## MACHINE — Turbin dan kipas

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Rotating blades | Depan | kipas | Spin |

## MACHINE — Pompa

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Pumping system | Depan | pompa | Pump |

## MACHINE — Konveyor

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Belt conveyor | Samping | konveyor | Convey |

## MACHINE — Kendaraan

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Wheeled vehicle | Samping | kendaraan | Drive, Steer, Brake |

## MACHINE — Robot mekanis

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Industrial robot | Samping | lengan_robot | Reach, Rotate, Grip |

## MACHINE — Mesin produksi

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Multi-stage machine | Depan | mesin | Cycle |

## MACHINE — Jam dan mekanisme presisi

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Clockwork | Depan | jam | Tick, Rotate |

## HUMANOID — Manusia

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Dewasa | Depan | humanoid | Idle, Interact, Stand, Sit, Walk, Run, Jump, Fly, Sleep, Crouch, Pistol, Sniper, Hammer, Dance, Flip, Handstand, Wave, Kick |
| Anak | Depan | humanoid | Idle, Stand, Sit, Walk, Run, Jump, Fly, Sleep, Crouch, Pistol, Sniper, Hammer, Dance, Flip, Handstand, Wave, Kick |

## HUMANOID — Humanoid fiksi

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Robot humanoid | Depan | humanoid | Turn, Gesture, Stand, Sit, Walk, Run, Jump, Fly, Sleep, Crouch, Pistol, Sniper, Hammer, Dance, Flip, Handstand, Wave, Kick |
| Fantasi/alien | Depan | humanoid | Attack, Cast, Stand, Sit, Walk, Run, Jump, Fly, Sleep, Crouch, Pistol, Sniper, Hammer, Dance, Flip, Handstand, Wave, Kick |
| Karakter non-manusia tegak | Depan | humanoid | Stomp, Turn, Stand, Sit, Walk, Run, Jump, Fly, Sleep, Crouch, Pistol, Sniper, Hammer, Dance, Flip, Handstand, Wave, Kick |

## BIOLOGICAL — AVES (BURUNG)

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Burung terbang — Penerbang aktif | Depan | burung | Fly, Flap, Glide, Land |
| Burung melayang — Soaring/gliding | Depan | burung | Soar, Glide, Turn |
| Burung darat — Pelari | Samping | burung_darat | Walk, Run, Peck |
| Burung air — Perenang/penyelam | Samping | burung_darat | Waddle, Swim, Dive |
| Burung bertengger — Perching birds | Samping | burung_darat | Hop, Perch, Peck |

## BIOLOGICAL — PISCES / IKAN

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Ikan bertubuh standar — Body-tail swimmer | Samping | ikan | Swim, Turn, Idle |
| Ikan perenang cepat — Fast swimmer | Samping | ikan | Cruise, Burst |
| Ikan predator — Predatory fish | Samping | ikan | Swim, Chase, Bite |
| Ikan pipih — Bottom-dwelling | Atas | pari | Glide, Bury |
| Ikan mirip ular — Anguilliform | Samping | belut | Undulate, Swim |
| Ikan bersirip dada besar — Fin-propelled | Samping | ikan | Paddle, Turn |

## BIOLOGICAL — MAMMALIA (MAMALIA)

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Ungulata — Hewan berkuku genap | Samping | kaki4 | Idle, Graze, Walk, Run |
| Equidae — Kuda-kudaan | Samping | kaki4 | Walk, Trot, Canter, Gallop |
| Canidae — Anjing-anjingan | Samping | kaki4 | Walk, Run, Sniff, Howl, Trot, Gallop |
| Felidae — Kucing-kucingan | Samping | kaki4 | Stalk, Walk, Run, Pounce, Sprint, Leap |
| Primata — Arboreal/terestrial | Depan | primata | Climb, Swing, Walk |
| Rodentia — Pengerat kecil | Samping | kaki4 | Scurry, Dig, Sniff |
| Rodentia — Pengerat arboreal | Samping | kaki4 | Climb, Leap, Balance |
| Lagomorpha — Kelinci dan terwelu | Samping | kaki4 | Hop, Run, Sit, Sniff |
| Marsupialia — Kantung | Samping | kaki4 | Hop, Climb, Rest |
| Chiroptera — Kelelawar | Depan | burung | Fly, Fold, Hang |
| Mamalia akuatik — Cetacea | Samping | paus | Swim, Dive, Surface |
| Mamalia akuatik — Pinnipedia | Samping | kaki4 | Swim, Crawl, Haul |
| Mamalia lambat — Arboreal lambat | Depan | primata | Climb, Hang, Reach |
| Mamalia penggali — Fossorial | Samping | kaki4 | Dig, Crawl, Walk |

## BIOLOGICAL — REPTILIA (REPTIL)

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Squamata — Ular | Samping | belut | Slither, Coil, Strike |
| Squamata — Kadal berkaki | Atas | kadal | Walk, Run, Climb |
| Squamata — Bunglon | Atas | kadal | Climb, Aim, Flick |
| Squamata — Tokek/gecko | Atas | kadal | Climb, Cling, Run |
| Crocodylia — Buaya dan kerabat | Atas | kadal | Crawl, Walk, Swim |
| Testudines — Kura-kura darat | Atas | kura | Walk, Retract |
| Testudines — Kura-kura air | Atas | kura | Swim, Paddle, Crawl |

## BIOLOGICAL — AMPHIBIA (AMFIBI)

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Anura — Katak | Atas | katak | Idle, Hop, Jump, Swim |
| Anura — Kodok | Atas | katak | Walk, Hop |
| Caudata — Salamander | Atas | kadal | Walk, Swim, Crawl |
| Caudata — Newt | Atas | kadal | Walk, Swim |
| Gymnophiona — Sesilia | Samping | belut | Burrow, Undulate |

## BIOLOGICAL — ARACHNIDA (ARAKHNIDA)

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Araneae — Laba-laba | Atas | laba | Crawl, Climb, Jump |
| Scorpiones — Kalajengking | Atas | laba | Walk, Raise |
| Acari — Tungau | Atas | laba | Crawl |
| Ixodida — Caplak | Atas | laba | Crawl, Attach |

## BIOLOGICAL — INSECTA (SERANGGA)

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Hymenoptera — Semut | Atas | serangga | Walk, Carry, Communicate |
| Hymenoptera — Lebah/tawon | Atas | serangga | Fly, Hover, Land, Walk |
| Coleoptera — Kumbang | Atas | serangga | Walk, Elytra, Fly |
| Lepidoptera — Kupu-kupu/ngengat | Atas | kupu | Flutter, Fly, Perch |
| Orthoptera — Belalang/jangkrik | Atas | serangga | Hop, Chirp, Fly |
| Mantodea — Belalang sembah | Atas | serangga | Walk, Aim, Grasp |
| Blattodea — Kecoa/rayap | Atas | serangga | Scurry, Crawl |
| Odonata — Capung | Atas | kupu | Hover, Fly, Perch |
| Diptera — Lalat/nyamuk | Atas | serangga | Fly, Hover, Land |
| Larva serangga — Ulat | Samping | ulat | Crawl, Curl |

## BIOLOGICAL — CRUSTACEA (KRUSTASEA)

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Decapoda — Kepiting | Atas | kepiting | Sidewalk, Pinch |
| Decapoda — Lobster/udang | Atas | lobster | Walk, Swim, Flick |
| Isopoda — Isopoda | Atas | lipan | Crawl, Curl |

## BIOLOGICAL — MYRIAPODA (MIRIAPODA)

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Chilopoda — Kelabang/lipan | Atas | lipan | Crawl, Turn |
| Diplopoda — Kaki seribu | Atas | lipan | Crawl, Curl |

## BIOLOGICAL — CEPHALOPODA (SEFALOPODA)

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Octopoda — Gurita | Depan | gurita | Crawl, Swim, Reach, Grasp |
| Decapodiformes — Cumi-cumi | Depan | gurita | Swim, Jet, Wiggle |
| Nautilida — Nautilus | Depan | gurita | Swim, Retract |

## BIOLOGICAL — CNIDARIA (KNIDARIA)

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Medusozoa — Ubur-ubur | Depan | ubur | Pulse, Drift |
| Anthozoa — Anemon laut | Depan | anemon | Sway, Contract |

## BIOLOGICAL — ECHINODERMATA (EKINODERMATA)

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Asteroidea — Bintang laut | Depan | bintang | Crawl, Reach |
| Echinoidea — Bulu babi | Depan | bintang | Crawl, Rotate |

## BIOLOGICAL — VERMIFORM (BENTUK CACING)

| Sub-klasifikasi | Foto utama | Rangka | Pose |
|---|---|---|---|
| Annelida — Cacing bersegmen | Samping | ulat | Crawl, Contract, Extend |
| Nematoda — Cacing gilig | Samping | belut | Undulate |
