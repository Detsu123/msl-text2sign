"""Show what each of the 512 HAND codes of the trained VQ-VAE looks like, next to a real example.

Each cell = one hand code, three pictures side by side:
  1. model    the code decoded by the VQ-VAE (what the model "means" by this code)
  2. real     the real MediaPipe skeleton from the data whose hands look most like it
  3. video    the real video frame of that moment (only if crop.mp4 is on this computer)
Right hand blue, left hand red, arms grey. Label: code number, how often it is used (%),
and "miss" = share of its frames where MediaPipe did not see the hands (high miss = garbage code).
Cells are sorted by usage, most used first; unused codes go last.

Run from C:\\msl\\msl_model after train_vq.py (and ideally tokenize_poses.py):
  python show_hand_codes.py --config configs\\run1_9h.yaml
  python show_hand_codes.py --config configs\\run1_9h.yaml --videos C:/msl/msl-data --shift 0
  python show_hand_codes.py --config configs\\run1_9h.yaml --codes 17,240,301      # only these codes
Output: work/hand_codes/page_01.png ... (64 codes per page) and work/hand_codes/codes.csv
"""
import csv
import json
import re
from pathlib import Path

import cv2
import numpy as np
import torch

from data.dataset import Standardizer
from data.store import Store
from tokenize_poses import load_vq
from utils import base_parser, device, load_config, work_dir

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
BODY_EDGES = [(1, 2), (1, 3), (3, 5), (2, 4), (4, 6), (7, 0)]
R0, L0 = 8, 29                     # first point of right / left hand (21 points each)
HAND_PTS = list(range(8, 50))
BLUE, RED, GREY = (200, 90, 20), (40, 40, 210), (150, 150, 150)
P = 150                            # panel size in pixels
COLS, ROWS = 4, 16                 # cells per page


def decode_hand(vq, std, k, dev):
    """Code k repeated 3 times -> 12 frames; returns the middle frame (110,3). Body/face = average pose."""
    part = vq.parts["hands"]
    idx = torch.full((1, 3), int(k), dtype=torch.long, device=dev)
    q = part.quant.lookup(idx).permute(0, 2, 1)
    rec = part.dec(q).transpose(1, 2)[0].float().cpu().numpy()          # (12, 126)
    x = np.zeros((len(rec), 330), np.float32)
    x[:, part.cols.cpu().numpy()] = rec
    return std.inverse(x)[len(rec) // 2]


def draw_pose(xyz, mask=None, size=P):
    """Draw arms + both hands, zoomed on the hands. xyz (110,3) shoulder-normalised (y down)."""
    img = np.full((size, size, 3), 255, np.uint8)
    pts = xyz[:, :2]
    ok = np.ones(len(pts), bool) if mask is None else mask.astype(bool)
    focus = [i for i in HAND_PTS + [5, 6] if ok[i]]
    if not focus:
        cv2.putText(img, "no hands", (30, size // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1, cv2.LINE_AA)
        return img
    lo, hi = pts[focus].min(0), pts[focus].max(0)
    c, span = (lo + hi) / 2, max(float((hi - lo).max()), 0.6) * 1.15
    to = lambda p: (int((p[0] - c[0]) / span * size + size / 2), int((p[1] - c[1]) / span * size + size / 2))
    for a, b in BODY_EDGES:
        if ok[a] and ok[b]:
            cv2.line(img, to(pts[a]), to(pts[b]), GREY, 3, cv2.LINE_AA)
    for h0, col in ((R0, BLUE), (L0, RED)):
        if not ok[h0:h0 + 21].any():
            continue
        for a, b in HAND_EDGES:
            cv2.line(img, to(pts[h0 + a]), to(pts[h0 + b]), col, 2, cv2.LINE_AA)
        for i in range(21):
            cv2.circle(img, to(pts[h0 + i]), 2, col, -1, cv2.LINE_AA)
    return img


def fit(frame, size=P):
    h, w = frame.shape[:2]
    s = size / max(h, w)
    small = cv2.resize(frame, (max(1, int(w * s)), max(1, int(h * s))))
    out = np.full((size, size, 3), 255, np.uint8)
    y, x = (size - small.shape[0]) // 2, (size - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


class Videos:
    def __init__(self, roots):
        self.roots, self.cache = [Path(r) for r in roots], {}

    def path(self, vid, source):
        src = source or re.sub(r"_\d{8}_\d{3}$", "", vid)
        for r in self.roots:
            p = r / "01_interim" / src / vid / "crop.mp4"
            if p.exists():
                return p
        return None

    def frame(self, vid, source, t):
        if vid not in self.cache:
            p = self.path(vid, source)
            self.cache[vid] = cv2.VideoCapture(str(p)) if p else None
        cap = self.cache[vid]
        if cap is None:
            return None
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
        ok, fr = cap.read()
        return fr if ok else None


def load_tokens(wd, seg, vq, std, dev):
    p = wd / "tokens" / "segments.jsonl"
    if p.exists():
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        return {r["id"]: np.asarray(r["tokens"])[:, 0] for r in rows}
    print("  tokens/segments.jsonl alga: hand codes are computed now (tokenize_poses.py is faster next time)")
    out = {}
    for i, r in enumerate(seg.rows):
        xyz, mask = seg.get(i)
        x, _ = std(xyz, mask)
        out[r["id"]] = vq.encode(torch.from_numpy(x)[None].to(dev))[0, :, 0].cpu().numpy()
    return out


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--videos", nargs="*", default=["C:/msl/msl-data"],
                    help="extra msl-data folders to look for 01_interim/<source>/<vid>/crop.mp4 (raw_roots are searched too)")
    ap.add_argument("--shift", type=float, help="seconds added to unverified sentences (default: lag_shift[0] of the config)")
    ap.add_argument("--codes", help="comma list of codes to show (default: all)")
    ap.add_argument("--cand", type=int, default=300, help="real candidates checked per code")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    wd, dev = work_dir(cfg), device()
    out = wd / "hand_codes"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)

    vq = load_vq(wd, dev)
    K = vq.K
    std = Standardizer(wd / "stats.npz")
    seg = Store(wd / "segments")
    toks = load_tokens(wd, seg, vq, std, dev)
    shift = args.shift if args.shift is not None else float((cfg.get("lag_shift") or [0.5])[0])

    starts = {}
    sj = Path(cfg["data_root"]) / "03_processed" / "segments.jsonl"
    if sj.exists():
        for l in sj.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                starts[r["segment_id"]] = r["start_ms"]
    videos = Videos(list(args.videos or []) + list(cfg.get("raw_roots") or []))

    # where each hand code occurs: (store row, token position)
    occ = [[] for _ in range(K)]
    for i, r in enumerate(seg.rows):
        t = toks.get(r["id"])
        if t is None:
            continue
        for pos, k in enumerate(t):
            occ[int(k)].append((i, pos))
    used = np.array([len(o) for o in occ], float)
    total = max(1.0, used.sum())

    codes = [int(c) for c in args.codes.split(",")] if args.codes else list(range(K))
    codes.sort(key=lambda k: -used[k])
    cells, table = [], []
    with torch.no_grad():
        for n, k in enumerate(codes, 1):
            dec = decode_hand(vq, std, k, dev)
            best, miss_n = None, 0
            cand = occ[k] if len(occ[k]) <= args.cand else [occ[k][j] for j in rng.choice(len(occ[k]), args.cand, replace=False)]
            for i, pos in cand:
                xyz, m = seg.get(i, start=min(pos * 4 + 2, seg.rows[i]["length"] - 1), length=1)
                if not m[0, HAND_PTS].any():
                    miss_n += 1
                    continue
                hm = m[0, HAND_PTS]
                d = float(np.abs(xyz[0, HAND_PTS][hm, :2] - dec[HAND_PTS][hm, :2]).mean())
                if best is None or d < best[0]:
                    best = (d, i, pos, xyz[0], m[0])
            miss = miss_n / max(1, len(cand))
            panels = [draw_pose(dec)]
            frame_t, vid = None, ""
            if best:
                _, i, pos, xyz, m = best
                row = seg.rows[i]
                vid = row.get("video_id", "")
                panels.append(draw_pose(xyz, m))
                if row["id"] in starts:
                    frame_t = (starts[row["id"]] + (0 if row.get("verified") else shift * 1000)) / 1000 + (pos * 4 + 2) / 25
                    fr = videos.frame(vid, row.get("source", ""), frame_t)
                    panels.append(fit(fr) if fr is not None else np.full((P, P, 3), 235, np.uint8))
                else:
                    panels.append(np.full((P, P, 3), 235, np.uint8))
            else:
                panels += [np.full((P, P, 3), 235, np.uint8)] * 2
            cell = np.full((P + 22, 3 * P + 12, 3), 255, np.uint8)
            for j, pnl in enumerate(panels):
                cell[22:, j * (P + 4):j * (P + 4) + P] = pnl
            label = f"#{k}  {100 * used[k] / total:.2f}%" + (f"  miss {100 * miss:.0f}%" if used[k] else "  unused")
            col = (0, 0, 200) if (miss > 0.5 or not used[k]) else (0, 0, 0)
            cv2.putText(cell, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
            cells.append(cell)
            table.append({"code": k, "used": int(used[k]), "used_pct": round(100 * used[k] / total, 3),
                          "miss_pct": round(100 * miss, 1), "example_video": vid,
                          "example_time_s": round(frame_t, 2) if frame_t is not None else ""})
            if n % 64 == 0:
                print(f"  {n}/{len(codes)}", flush=True)

    ch, cw = cells[0].shape[:2]
    per = COLS * ROWS
    pages = 0
    for p0 in range(0, len(cells), per):
        rows = (min(per, len(cells) - p0) + COLS - 1) // COLS
        page = np.full((rows * (ch + 8) + 30, COLS * (cw + 10), 3), 255, np.uint8)
        cv2.putText(page, "hand codes: model | real skeleton | real video   (blue=right, red=left)", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        for j, cell in enumerate(cells[p0:p0 + per]):
            y, x = 30 + (j // COLS) * (ch + 8), (j % COLS) * (cw + 10)
            page[y:y + ch, x:x + cw] = cell
        pages += 1
        cv2.imwrite(str(out / f"page_{pages:02d}.png"), page)
    with open(out / "codes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    n_used = int((used > 0).sum())
    n_bad = sum(1 for r in table if r["used"] and r["miss_pct"] > 50)
    n_vid = sum(1 for r in table if r["example_time_s"] != "" and videos.cache.get(r["example_video"]) is not None)
    print(f"Done: {pages} pages -> {out}")
    print(f"  used codes {n_used}/{K}, 'no hands' codes (miss>50%) {n_bad}, cells with a real video frame {n_vid}/{len(table)}")


if __name__ == "__main__":
    main()
