"""Бүх дамжлагыг хуурамч өгөгдөл дээр (CPU-д 2-3 минут) шалгах.

  python tests/smoke_test.py
Бодит сургалтын өмнө орчин зөв суусан эсэхийг шалгахад ашиглана. HF hub-аас юу ч татахгүй.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAKE = ROOT / "tests" / "fake"


def run(*args):
    print("\n>>> python " + " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True, env=dict(os.environ, MSL_TINY_TOKENIZER=str(FAKE / "tokenizer")))


if __name__ == "__main__":
    shutil.rmtree(FAKE, ignore_errors=True)
    run("tests/make_fake_data.py", str(FAKE))
    cfg = ["--config", "configs/tiny_test.yaml"]
    run("prepare.py", *cfg)
    run("train_vq.py", *cfg)
    run("tokenize_poses.py", *cfg)
    run("train_backtrans.py", *cfg)
    run("train_t2t.py", *cfg)
    run("train_baseline.py", *cfg)
    run("evaluate.py", *cfg, "--samples", "2")
    run("generate.py", *cfg, "--text", "Өнөөдөр Улаанбаатарт цас орно.", "--out", str(FAKE / "out" / "test.pose"))
    print("\n✔ Бүх алхам амжилттай ажиллалаа. Бодит сургалтаа эхлүүлж болно.")
