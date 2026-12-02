"""АЛХАМ 4а (сонголттой). Дуунаас монгол текст автоматаар гаргах (Whisper).

  pip install faster-whisper
  python asr.py mnb_tsagiin_khurd_20240315_001
  python asr.py --all --model medium

Үр дүн: 01_interim/.../asr.srt (crop.mp4-ийн цагтай). Дараа нь make_eaf.py үүнийг уншина.
Автомат текст алдаатай байдаг тул ELAN дээр ЗААВАЛ засна.
GPU байхгүй бол 'small' эсвэл 'medium' загвар ашиглана (large-v3 удаан).

Хөгжимтэй бичлэг (хүүхэлдэйн кино): --vocals нь demucs-ээр хөгжмийг салгаж,
зөвхөн ярианы дуунаас (vocals.wav) текст гаргана.  pip install demucs
  python asr.py munkh_tunkh_20261108_001 --vocals --hf <монгол whisper>
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from common import all_video_ids, data_root, die, interim_dir, ok


def clean_text(t):
    """Whisper-ийн давталтын хий үзэгдлийг (нэг үсэг/үг олон дахих) цэвэрлэнэ."""
    t = t.strip()
    t = re.sub(r"(.)\1{3,}", r"\1\1\1", t)                 # 4+ дахисан үсгийг 3 болгоно
    t = re.sub(r"\b(\w{2,})(\s+\1\b){2,}", r"\1", t)       # 3+ дахисан үгийг нэг болгоно
    return t.strip()


def fmt(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def add_cuda_dlls():
    """Windows: pip-ээр суулгасан nvidia-cublas/cudnn-ийн DLL-ийг PATH-д автоматаар нэмнэ."""
    if os.name != "nt":
        return
    for sp in map(Path, sys.path):
        for b in sp.glob("nvidia/*/bin"):
            os.environ["PATH"] = str(b) + os.pathsep + os.environ["PATH"]
            os.add_dll_directory(str(b))


def convert_hf(repo, root):
    """HuggingFace Whisper загварыг CTranslate2 болгон хувиргаж, хавтасны замыг буцаана (нэг л удаа)."""
    safe = repo.replace("/", "__")
    out = root / "_models" / safe
    if (out / "model.bin").exists():
        print(f"  CTranslate2 загвар бэлэн: {out}")
        return str(out)
    try:
        from ctranslate2.converters import TransformersConverter
    except ImportError:
        die("ctranslate2 алга: pip install ctranslate2")
    try:
        import transformers  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        die("Хувиргахад хэрэгтэй: pip install transformers torch")
    print(f"  {repo} -> CTranslate2 болгож байна (анх удаа, хэдэн минут)...")
    out.parent.mkdir(parents=True, exist_ok=True)
    TransformersConverter(repo, load_as_float16=False).convert(str(out), quantization="int8", force=True)
    print(f"  Хувиргалт дууслаа: {out}")
    return str(out)


def separate_vocals(wav: Path, device: str) -> Path:
    """demucs (htdemucs, 2 stem) -ээр хөгжмийг салгаж, wav-ийн хажууд vocals.wav хадгална (нэг л удаа)."""
    out = wav.with_name("vocals.wav")
    if out.exists():
        print(f"  vocals.wav байна, дахин салгахгүй")
        return out
    print("  demucs: хөгжмийг салгаж байна (CPU дээр видеоны урттай ойролцоо хугацаа)...")
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs",
               "-d", device, "-o", tmp, str(wav)]
        if subprocess.run(cmd).returncode != 0:
            die("demucs амжилтгүй (дээрх алдааг харна уу). Суулгаагүй бол: pip install demucs soundfile. Анх удаа загвар (~80MB) интернэтээс татна.")
        res = Path(tmp) / "htdemucs" / wav.stem / "vocals.wav"
        if not res.exists():
            die(f"demucs гаралт олдсонгүй: {res}")
        shutil.move(str(res), out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video_id", nargs="?")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--model", default="medium", help="tiny/base/small/medium/large-v3, эсвэл CTranslate2 хавтасны зам")
    ap.add_argument("--hf", help="HuggingFace Whisper загвар (жишээ: Ganaa0614/whisper-small-fft-commonvoice-mongolian-ver_0.2). Анх удаа CTranslate2 болгон хувиргаж _models-д хадгална.")
    ap.add_argument("--device", default="cpu", help="cpu (default) эсвэл cuda (NVIDIA + CUDA 12 суусан бол)")
    ap.add_argument("--prompt", default="", help="нэр, үг (жишээ: \"Маамуу, Тэмрээ, Минаа\") — таних чадварыг сайжруулна")
    ap.add_argument("--vocals", action="store_true", help="demucs-ээр хөгжмийг салгаад зөвхөн яриаг танина (pip install demucs)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--root")
    args = ap.parse_args()
    if args.device == "cuda":
        add_cuda_dlls()
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        die("faster-whisper суугаагүй байна: pip install faster-whisper")

    root = data_root(args.root)
    model_name = args.model
    if args.hf:
        model_name = convert_hf(args.hf, root)
    ids = all_video_ids(root) if args.all else [args.video_id]
    if not ids or ids == [None]:
        die("video_id эсвэл --all өгнө үү.")
    model = WhisperModel(model_name, device=args.device, compute_type="int8")
    for vid in ids:
        d = interim_dir(root, vid)
        wav, out = d / "audio.wav", d / "asr.srt"
        if not wav.exists():
            print(f"  ⚠ {vid}: audio.wav алга (crop.py)")
            continue
        if out.exists() and not args.force:
            print(f"  • {vid}: asr.srt байна, алгаслаа")
            continue
        print(f"\n→ {vid}")
        src = separate_vocals(wav, args.device) if args.vocals else wav
        segments, _ = model.transcribe(
            str(src), language="mn", vad_filter=True, beam_size=5,
            condition_on_previous_text=False, initial_prompt=args.prompt or None,
            no_repeat_ngram_size=3, hallucination_silence_threshold=2.0,
            log_prob_threshold=-1.0, compression_ratio_threshold=2.4)
        lines, i = [], 0
        for seg in segments:
            text = clean_text(seg.text)
            if len(text) < 2:            # хоосон эсвэл зөвхөн давталт байсан хэсгийг алгасна
                continue
            i += 1
            lines += [str(i), f"{fmt(seg.start)} --> {fmt(seg.end)}", text, ""]
            print(f"  [{fmt(seg.start)}] {text}")
            out.write_text("\n".join(lines), encoding="utf-8")  # явцад нь хадгална (тасарвал алдахгүй)
        out.write_text("\n".join(lines), encoding="utf-8")
    ok("ASR дууслаа.")


if __name__ == "__main__":
    main()
