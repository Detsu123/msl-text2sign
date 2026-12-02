# msl_model: Монгол текстээс дохионы хэлний поз үүсгэх загвар

Өгүүллийн VII–X бүлэгт тодорхойлсон аргачлалыг хэрэгжүүлсэн код:
хэсэгчилсэн VQ-VAE, mT5 кодлогчтой текст→токен трансформер, Progressive Transformer суурь загвар,
буцаах орчуулга ба үнэлгээ.

Бүх тушаалыг **PowerShell** дээр `C:\Users\USER\msl_train\msl_model` хавтсаас ажиллуулна.
Тохиргоо бүгд `configs/default.yaml` дотор байна. Тушаалд `--config` өгөөгүй бол энэ файлыг уншина.

---

## 0. Суулгах (нэг удаа)

```powershell
cd C:\Users\USER\msl_train
.venv\Scripts\activate
# msl_model.zip, msl_tools.zip-ийг энэ хавтсанд задлана:
#   C:\Users\USER\msl_train\msl_model\   C:\Users\USER\msl_train\msl_tools\
cd msl_model
pip install -r requirements.txt
python tests\smoke_test.py
```

`smoke_test.py` нь хуурамч өгөгдөл дээр бүх алхмыг 1–3 минутад ажиллуулна.
Сүүлд нь `✔ Бүх алхам амжилттай ажиллалаа` гэж гарвал орчин зөв суусан байна.

> Сургалтын үеэр компьютер унтах горимд орохгүй байхаар тохируулна уу
> (Settings → System → Power → Sleep: Never).

## 1. Өгөгдлөө татаж нэгтгэх

1. Таван гишүүний Drive-аас `msl-data` хавтсыг тус тусад нь татна. Видео (mp4) хэрэггүй.
   ```
   D:\msl_drives\member1\msl-data\00_raw\...\source.json
                                 \01_interim\...\pose\full.pose
                                 \02_annotations\...\*.eaf
   D:\msl_drives\member2\msl-data\...
   ...
   ```
2. Нэгтгэх:
   ```powershell
   cd C:\Users\USER\msl_train\msl_tools
   python export.py --root D:\msl_drives\member1\msl-data --root D:\msl_drives\member2\msl-data --root D:\msl_drives\member3\msl-data --root D:\msl_drives\member4\msl-data --root D:\msl_drives\member5\msl-data --out D:\MSL_final
   python make_splits.py --root D:\MSL_final
   cd ..\msl_model
   ```
   `D:\MSL_final\03_processed\problems.txt` файлыг нэг харж, ноцтой алдаа байгаа эсэхийг шалгаарай.

## 2. Тохиргоог засах: `configs/default.yaml`

| Түлхүүр | Юу бичих |
|---|---|
| `data_root` | `D:/MSL_final` |
| `raw_roots` | татсан 5 `msl-data` хавтас (аль хэдийн бичсэн) |
| `mnsl_root` | mnsl.mn толийн хавтас байвал, жишээ `D:/msl_drives/member1/msl-data/mnsl` |
| `work_dir` | `D:/msl_work` (~20 GB зай) |
| `verified_list` | хүн шалгасан 30 нэвтрүүлгийн `video_id`-г мөр бүрт нэгээр бичсэн txt. Өгвөл dev/test-ийг зөвхөн эднээс сонгоно. Байхгүй бол `null` (тэгвэл `splits/v1` ашиглана) |

## 3. Сургалт: дарааллаар нь ажиллуулна

| # | Тушаал | Юу хийх | Хугацаа (RTX 5070, ойролцоогоор) |
|---|---|---|---|
| 1 | `python prepare.py` | 110 цэг сонгож нормчлох, `D:/msl_work`-д хадгалах | 30–90 мин |
| 2 | `python train_vq.py` | хэсэгчилсэн VQ-VAE (100k алхам) | 2–4 цаг |
| 3 | `python tokenize_poses.py` | бүх позыг токен болгох | 5 мин |
| 4 | `python train_backtrans.py` | буцаах орчуулга (поз→текст) | 3–5 цаг |
| 5 | `python train_t2t.py` | үндсэн загвар: текст→токен | 4–8 цаг |
| 6 | `python train_baseline.py` | суурь загвар (Progressive Transformer) | 3–5 цаг |
| 7 | `python evaluate.py --beam 4` | test дээр үнэлж хүснэгт гаргах | 20–40 мин |

- 4-р алхамд анх удаа `google/mt5-base` (~2.3 GB) интернэтээс татагдана.
- 4 ба 2-р алхам бие биеэсээ хамааралгүй тул 1-р алхмын дараа аль нэгийг нь эхлүүлж болно.
  Харин 5-р алхам 4-ийн дараа ажиллавал загварыг chrF-ээр сонгоно (өгүүллийн дагуу).
- Сургалт тасалдвал ижил тушаалын ард `--resume` нэмж үргэлжлүүлнэ: `python train_t2t.py --resume`.
- Явцыг харах: шинэ PowerShell цонхонд `tensorboard --logdir D:/msl_work` → http://localhost:6006
- Алхам бүрийн лог: `D:/msl_work/<vq|t2t|baseline|backtrans>/log.txt`

### Алхам бүрийн дараа шалгах зүйл

1. **prepare**: `D:/msl_work/prepare_report.md`. Өгүүлбэрийн тоо, train/dev/test хуваалт, олдсон `full.pose`-ийн тоо зөв эсэх.
2. **train_vq**: лог дээрх `ppl_hands`, `ppl_body`, `ppl_face` 50-аас дээш, `dev_mje` буурч байвал зөв.
3. **train_backtrans**: бодит поз дээрх `dev_chrF` (энэ нь дээд хязгаар болно).
4. **train_t2t**: `dev_chrF` өсөж, `dev_len_ratio` 1-д ойртож байвал зөв.

### "CUDA out of memory" гарвал

Тухайн шатны batch-ийг хоёр дахин багасгаад дахин эхлүүлнэ:
```powershell
python train_t2t.py --set t2t.batch=16
python train_backtrans.py --set backtrans.batch=8
```

## 4. Үр дүн ба өгүүлэлд нөхөх

- `D:/msl_work/results.md`: өгүүллийн X бүлгийн хүснэгт (DTW-MJE, гарын DTW-MJE, BLEU-4, chrF). Шараар тэмдэглэсэн нүдэнд хуулна.
- `D:/msl_work/results.json`: бүх тоо ба буцаах орчуулгын жишээ.
- `D:/msl_work/samples/`: 8 жишээ өгүүлбэр. Бодит, суурь, санал болгож буй загварын `.pose` файлууд. `msl_tools\pose_view.py`-оор харж, зураг авна.
- `D:/msl_work/vq/log.txt`, `D:/msl_work/prepare_report.md`: өгүүлэлд орох өгөгдлийн тоо, codebook-ийн ашиглалт.

## 5. Шинэ текстээс дохио үүсгэх

```powershell
python generate.py --text "Өнөөдөр Улаанбаатарт цас орно." --out out\a.pose --video
python generate.py --file news.txt --out-dir out\ --signer 1 --beam 4
```
`--video` өгвөл араг ясны `.mp4` бас хадгална. `--signer` дугаарыг `D:/msl_work/signers.json`-оос харна.

---

## Файлын бүтэц

```
configs/default.yaml     бүх тохиргоо (өгүүллийн VIII бүлгийн хүснэгтийн утгууд)
data/                    цэг сонгох, нормчлох, 1€ шүүлтүүр, текст нормчлох, өгөгдлийн сан
models/vqvae.py          хэсэгчилсэн VQ-VAE (гар / бие / нүүр, K=512)
models/t2t.py            mT5 кодлогч + 6 давхаргатай токен тайлагч
models/baseline.py       Progressive Transformer
models/backtrans.py      поз → текст (үнэлгээнд)
eval/                    DTW-MJE, BLEU-4, chrF
prepare.py, train_*.py, tokenize_poses.py, evaluate.py, generate.py   дээрх алхмууд
tests/                   хуурамч өгөгдөл, smoke_test.py
```
