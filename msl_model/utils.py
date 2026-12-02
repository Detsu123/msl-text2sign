"""Тохиргоо, лог, checkpoint-ийн туслах функцууд."""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

# Windows консол / файл руу чиглүүлэхэд кирилл үсэг алдаа заахгүй байх
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def base_parser(desc):
    ap = argparse.ArgumentParser(description=desc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml", help="YAML тохиргоо")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="тохиргоог дарж бичих, жишээ: --set vq.steps=2000 vq.batch=64")
    return ap


def _parse_value(v):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    try:
        return yaml.safe_load(v)
    except Exception:
        return v


def load_config(path, overrides=()):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for item in overrides:
        key, _, val = item.partition("=")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(val)
    cfg["_config_path"] = str(path)
    return cfg


def work_dir(cfg):
    p = Path(cfg["work_dir"]).expanduser()
    p.mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast(dev):
    import torch
    if dev.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def git_version():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "no-git"


class Logger:
    """Консол + log.txt + (боломжтой бол) TensorBoard."""

    def __init__(self, out_dir, cfg=None):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.f = open(self.out / "log.txt", "a", encoding="utf-8")
        self.t0 = time.time()
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.tb = SummaryWriter(str(self.out / "tb"))
        except Exception:
            self.tb = None
        if cfg is not None:
            meta = {"config": cfg, "git": git_version(), "argv": sys.argv, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            (self.out / "run_info.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    def log(self, step, **vals):
        el = time.time() - self.t0
        msg = f"[{step:>7d} | {el / 3600:5.2f}ц] " + "  ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in vals.items())
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()
        if self.tb:
            for k, v in vals.items():
                if isinstance(v, (int, float)):
                    self.tb.add_scalar(k, v, step)

    def info(self, msg):
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()


def save_ckpt(path, **state):
    import torch
    tmp = str(path) + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_ckpt(path, map_location="cpu"):
    import torch
    return torch.load(path, map_location=map_location, weights_only=False)


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
