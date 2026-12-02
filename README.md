# Монгол текстээс Монгол дохионы хэл рүү автоматаар хөрвүүлэх систем

**Мэдээний хэлмэрчийн өгөгдлийн сан ба вектор квантчлалд суурилсан загварын архитектур**

Монгол бичвэрийг оруулахад Монгол дохионы хэлний (МДХ) хэлмэрчийн биеийн байрлалын (поз) дарааллыг
автоматаар үүсгэх систем. Энэ repo-д өгөгдөл цуглуулах, боловсруулах дамжлага болон глоссгүй, хоёр үе шаттай
текст → поз загварын бүрэн код багтсан.

*English summary is [below](#english).*

## 🏆 Амжилт

- 🥈 **ШУТИС-ийн МХТС-ийн эрдэм шинжилгээний хурал: 2-р байр**
- 🥈 **ШУТИС-ийн нэгдсэн эрдэм шинжилгээний хурал: 2-р байр**

**Зохиогчид:** Уранцэцэг ДЭЛГЭРМӨРӨН, Далайсайхан МӨНХЗУЛ, Хишигбадрах ЦЭРЭНДУЛАМ, Түмэнбаяр Мөнгөнтүлхүүр, Батдэлгэр Өсөхбаяр,  Жаргалсайхан ОРГИЛ
(ШУТИС, Мэдээлэл, холбооны технологийн сургууль), 2026.

---

## Товч танилцуулга

Монгол дохионы хэлэнд машин сургалтад ашиглах нээлттэй, глосс тэмдэглэгээтэй өгөгдөл бараг байхгүй.
Иймд бид:

1. **Өгөгдлийн сан бүрдүүлэв.** МҮОНРТ-ийн "Цагийн хүрд" мэдээллийн хөтөлбөрийн хэлмэрчтэй бичлэгээс
   хадмал цэвэрлэх, хэлмэрчийг тайрах, MediaPipe Holistic-оор түлхүүр цэг гаргах, ELAN дээр өгүүлбэрийн хил
   засах дамжлага бүтээж, таван хүний багаар **39 дугаар (≈36 цаг)** цуглуулав. Үүнээс боловсруулсан
   **31 дугаараас (≈29 цаг) 11 589 текст–поз хос** гаргасан (train 10 795 / dev 406 / test 388).
   Нэмэлтээр mnsl.mn толийн 1 940 дохиог ашигласан.
2. **Глоссгүй хоёр үе шаттай загвар санал болгов.**
   - *1-р үе шат:* гар, бие, нүүрэнд тус тусдаа кодын толь (K = 512) бүхий **хэсэгчилсэн VQ-VAE** нь
     хөдөлгөөнийг дискрет токен болгоно (4 кадр → 1 токен, 0.16 сек).
   - *2-р үе шат:* урьдчилан сургасан **mT5-base** текст кодлогч + 6 давхаргатай авторегрессив тайлагч нь
     өгүүлбэрээс токен үүсгэнэ. Алхам бүрт гарын токеныг тухайн алхмын биеийн токеноос хамааруулж таамаглана.
3. **Progressive Transformer** суурь загвартай DTW-MJE, гарын хурд, буцаах орчуулгын BLEU-4/chrF-ээр харьцуулав.
   Бүх загварыг **6 GB санах ойтой нэг RTX 4050 Laptop GPU** дээр сургасан.

![Архитектур](docs/architecture.png)

## Үр дүн (test, 388 өгүүлбэр)

| Загвар | DTW-MJE ↓ | DTW-MJE (гар) ↓ | Гарын хурд | Урт |
|---|---|---|---|---|
| Бодит хэлмэрч | 0 | 0 | 100% | 100% |
| VQ-VAE сэргээлт (бодит токен, лавлах утга) | 0.034 | 0.059 | 70% | 101% |
| Progressive Transformer (суурь) | 0.131 | 0.274 | 7% | 103% |
| Санал болгож буй, цацрагийн хайлт | 0.176 | 0.327 | 24% | 118% |
| Санал болгож буй, top-k + уртын хяналт | 0.162 | 0.304 | 67% | 104% |
| **Санал болгож буй, + гарыг бугуйд холбох** | **0.151** | **0.275** | **51%** | **104%** |

- Суурь загвар бүх цэгийн DTW-MJE-ээр бага ч гарын хурд нь бодит хэлмэрчийн дөнгөж **7%** (бараг хөдөлгөөнгүй,
  "дундажласан" гаралт). Санал болгож буй загвар гарын алдааг суурь загварын түвшинд барьж,
  **гарын хөдөлгөөнийг 7 дахин их** хадгалсан.
- **Хурд:** нэг өгүүлбэрийг GPU дээр дунджаар **0.39 сек**-д (дээд тал нь 0.53 сек) үүсгэнэ. Энэ нь
  үүсгэсэн дохионы үргэлжлэх хугацааны 5.1% тул систем бодит хугацаанаас ≈20 дахин хурдан ажиллана.

| Өгөгдлийн сан | Хөдөлгөөний шинжилгээ |
|---|---|
| ![Өгөгдөл](docs/dataset.png) | ![Хөдөлгөөн](docs/motion.png) |

---

## Repo-гийн бүтэц

```
msl_tools/      Өгөгдлийн дамжлага (видео → ELAN → сургалтын өгөгдөл)
msl_model/      Загвар: VQ-VAE, текст→токен, суурь загвар, үнэлгээ, үүсгэх
scripts/        Windows PowerShell туслах скриптүүд (өгөгдөл хуулах, цаг тоолох, бүх сургалтыг ажиллуулах)
docs/           README-гийн зургууд (илтгэлийн слайд)
```

### `msl_tools/`: өгөгдлийн дамжлага

| Алхам | Скрипт | Үүрэг |
|---|---|---|
| 0 | `check_setup.py` | ffmpeg, yt-dlp, mediapipe зэрэг суусан эсэхийг шалгах |
| 1 | `download.py`, `find_subs.py` | YouTube-ээс видео, хадмал татах / хадмалтай бичлэг хайх |
| 2 | `crop.py` | Хэлмэрчийн хэсгийг тайрах, 25 fps болгох, дууг салгах |
| 3 | `extract_pose.py` | MediaPipe Holistic-оор бие, гар, нүүрний цэг гаргах (`.pose`) |
| 4 | `clean_subs.py` | YouTube-ийн гүйдэг хадмалыг цэвэр өгүүлбэр болгох |
| 4а | `asr.py` / `chimege_asr.py` / `gladia_asr.py` | Хадмалгүй бичлэгт дуунаас текст гаргах (Whisper / Chimege / Gladia) |
| 4б | `lag_estimate.py`, `drop_nosigner.py`, `pose_gaps.py` | Хэлмэрчийн хоцрогдлыг тооцох, хэлмэрчгүй хэсгийг хасах |
| 5 | `make_eaf.py` | ELAN (`.eaf`) тэмдэглэгээний файл үүсгэх → хүн өгүүлбэрийн хил, текстийг засна |
| 6 | `export.py`, `make_splits.py` | ELAN + поз → сургалтын өгөгдөл, train/dev/test хуваах |
| — | `mnsl_fetch.py` | mnsl.mn толийн дохионы поз гаргах (видео татахаас өмнө эзэмшигчээс зөвшөөрөл авна) |
| — | `pose_view.py`, `status.py` | Позыг браузерт харах, видео бүрийн явцыг харах |
| — | `run_one.sh`, `run_nosub.sh`, `run_nosub.ps1` | Нэг бичлэгийг эхнээс нь дуустал боловсруулах |

API түлхүүрийг кодонд хадгалдаггүй, орчны хувьсагчаас уншина: `CHIMEGE_TOKEN`, `GLADIA_API_KEY`.

### `msl_model/`: загвар

| Скрипт | Үүрэг |
|---|---|
| `prepare.py` | 110 цэг сонгож нормчлох, өгөгдөл бэлтгэх |
| `train_vq.py` | 1-р үе шат: хэсэгчилсэн VQ-VAE |
| `tokenize_poses.py` | Бүх позыг токен болгох |
| `train_backtrans.py` | Үнэлгээнд зориулсан буцаах орчуулга (поз → текст) |
| `train_t2t.py` | 2-р үе шат: mT5 кодлогч + токен тайлагч |
| `train_baseline.py` | Суурь загвар (Progressive Transformer) |
| `evaluate.py` | Test дээр DTW-MJE, BLEU-4, chrF тооцох |
| `generate_v2.py` | **Текстээс дохио үүсгэх** (top-k + уртын хяналт + гарыг бугуйд холбох, өгүүлэлд ашигласан) |
| `generate.py` | Цацрагийн хайлтаар үүсгэх (анхны хувилбар) |
| `decode_check.py`, `time_generate.py` | Үүсгэх аргуудыг харьцуулах, хоцролт хэмжих |
| `motion_check.py`, `baseline_motion.py`, `diag_parts.py`, `smooth_check.py`, `show_hand_codes.py`, `compare_*.py` | Өгүүлэл, илтгэлд зориулсан шинжилгээ, харьцуулсан видео |
| `tests/smoke_test.py` | Хуурамч өгөгдөл дээр бүх алхмыг 1–3 минутад шалгах |

Тохиргоо бүгд `msl_model/configs/default.yaml` дотор. Сургалтын дэлгэрэнгүй заавар:
[msl_model/README.md](msl_model/README.md).

## Хурдан эхлэх

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # GPU-даа тохирох хувилбар
pip install -r msl_model/requirements.txt -r msl_tools/requirements.txt

cd msl_model
python tests/smoke_test.py          # "✔ Бүх алхам амжилттай ажиллалаа" гэж гарвал бэлэн

# Сургасны дараа:
python generate_v2.py --text "Өнөөдөр Улаанбаатарт цас орно." --out out.pose --video
```

Сургалтын дараалал: `prepare.py` → `train_vq.py` → `tokenize_poses.py` → `train_backtrans.py` →
`train_t2t.py` → `train_baseline.py` → `evaluate.py`.

## Өгөгдлийн тухай

Видео бичлэг, позын файлууд, сургасан загварын жинг энэ repo-д оруулаагүй. Эх бичлэг МҮОНРТ-ийн өмчид
хамаарах тул дахин түгээхгүй. Дээрх дамжлагаар өгөгдлийг дахин бүрдүүлж болно.

---

<a id="english"></a>
## English

**Automatic Mongolian text → Mongolian Sign Language (MSL) pose generation: a news-interpreter dataset and a
vector-quantised model architecture.**

### Achievements
- 🥈 **2nd place** at the MUST School of Information and Communication Technology (SICT) research conference
- 🥈 **2nd place** at the MUST unified research conference, section 2

### Summary
- **Dataset.** A pipeline (subtitle cleaning, interpreter cropping, MediaPipe Holistic keypoints, ELAN sentence
  alignment) applied to the interpreter-inset broadcasts of MNB's "Tsagiin khurd" news. 39 episodes (≈36 h)
  collected by a five-person team; 31 processed episodes (≈29 h) gave **11,589 text–pose pairs**
  (train 10,795 / dev 406 / test 388), plus 1,940 signs from the mnsl.mn dictionary.
- **Model.** Gloss-free, two stages: (1) a part-wise VQ-VAE with separate codebooks for hands, body and face
  (K = 512, 4 frames per token); (2) a pretrained mT5-base text encoder with a 6-layer autoregressive token
  decoder, where each step's hand token is conditioned on the body token of the same step.
- **Results** (test, 388 sentences): DTW-MJE 0.151, hand DTW-MJE 0.275, with 51% of the real interpreter's hand
  speed, versus a Progressive Transformer baseline at 0.131 / 0.274 that moves the hands only 7% as much as
  the interpreter (a near-static, averaged output). Generation takes **0.39 s per sentence** on average on a
  6 GB RTX 4050 Laptop GPU, about 20× faster than real time.

### Layout
`msl_tools/` data pipeline · `msl_model/` models, training, evaluation, generation · `scripts/` PowerShell
helpers · `docs/` figures. Start with `python msl_model/tests/smoke_test.py`, which runs every step on fake data.

Raw video, pose files and trained weights are not included; the source broadcasts belong to MNB.
