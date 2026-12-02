"""Текстээс дохионы поз үүсгэх (өгүүллийн VII бүлгийн 9-р хэсэг).

  python generate.py --text "Өнөөдөр Улаанбаатарт цас орно." --out out.pose
  python generate.py --file news.txt --out-dir out/ --signer 1 --beam 4 --video
Үр дүн: .pose (MediaPipe Holistic бүтэцтэй, msl_tools/pose_view.py болон аватарт шууд ашиглана), --video бол .mp4
"""
from pathlib import Path

import numpy as np
import torch

from data.dataset import Standardizer
from data.keypoints import holistic_index
from data.normalize_text import normalize, split_long
from eval.common import tokens_to_pose
from utils import base_parser, device, load_ckpt, load_config, work_dir


def add_transitions(xyz, rest, n=5):
    """Өгүүлбэрийн эхэнд, төгсгөлд амрах байрлал руу шилжих n кадр."""
    w = np.linspace(0, 1, n + 2)[1:-1][:, None, None]
    head = rest[None] * (1 - w) + xyz[:1] * w
    tail = xyz[-1:] * (1 - w) + rest[None] * w
    return np.concatenate([head, xyz, tail]).astype(np.float32)


def write_pose(xyz, reference, out_path, fps=25):
    """Мөрөөр нормчилсон (T,110,3) позыг reference.pose-ийн толгойтой .pose файл болгон бичнэ."""
    from pose_format import Pose
    from pose_format.numpy import NumPyPoseBody
    with open(reference, "rb") as f:
        ref = Pose.read(f.read())
    W, H = ref.header.dimensions.width or 512, ref.header.dimensions.height or 512
    P = sum(len(c.points) for c in ref.header.components)
    D = ref.body.data.shape[-1]
    idx = holistic_index(ref.header)
    S = 0.28 * W
    center = np.array([W / 2, 0.62 * H, 0.0], np.float32)
    T = len(xyz)
    data = np.zeros((T, 1, P, D), np.float32)
    conf = np.zeros((T, 1, P), np.float32)
    pix = xyz * S + center
    for j, h in enumerate(idx):
        if h < 0:
            continue
        data[:, 0, h, :] = pix[:, j, :D]
        conf[:, 0, h] = 1.0
    body = NumPyPoseBody(fps=fps, data=data, confidence=conf)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        Pose(ref.header, body).write(f)


def write_video(pose_path, mp4_path):
    """Араг ясны видео (opencv-python шаардлагатай; ffmpeg хэрэггүй)."""
    import cv2
    from pose_format import Pose
    from pose_format.pose_visualizer import PoseVisualizer
    with open(pose_path, "rb") as f:
        pose = Pose.read(f.read())
    fps = float(pose.body.fps or 25)
    writer = None
    for frame in PoseVisualizer(pose).draw():
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(frame)
    if writer is not None:
        writer.release()


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--text")
    ap.add_argument("--file", help="мөр бүрт нэг өгүүлбэр")
    ap.add_argument("--out", default="out.pose")
    ap.add_argument("--out-dir")
    ap.add_argument("--signer", type=int, default=1, help="signers.json дахь хэлмэрчийн дугаар")
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--video", action="store_true", help="араг ясны .mp4 видео бас хадгалах")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    wd = work_dir(cfg)
    dev = device()
    from models.t2t import Text2Token
    from models.text_encoder import load_tokenizer
    from tokenize_poses import load_vq
    ck = load_ckpt(wd / "t2t" / "best.pt")
    model = Text2Token(**ck["cfg"]).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    tok = load_tokenizer(ck["cfg"]["text_model"])
    vq = load_vq(wd, dev)
    std = Standardizer(wd / "stats.npz")
    rest = std.inverse(np.zeros((1, 330), np.float32))[0]

    texts = [args.text] if args.text else [l.strip() for l in Path(args.file).read_text(encoding="utf-8").splitlines() if l.strip()]
    for n, text in enumerate(texts):
        parts = split_long(normalize(text))
        seqs = []
        for p in parts:
            enc = tok([p], max_length=64, truncation=True, return_tensors="pt")
            with torch.no_grad():
                t = model.generate(enc["input_ids"].to(dev), enc["attention_mask"].to(dev),
                                   torch.tensor([args.signer], device=dev), beam=args.beam)[0]
            seqs.append(add_transitions(tokens_to_pose(vq, std, t.cpu().numpy(), dev), rest))
        xyz = np.concatenate(seqs)
        out = Path(args.out_dir) / f"{n:03d}.pose" if args.out_dir else Path(args.out)
        write_pose(xyz, wd / "reference.pose", out)
        print(f"✔ {out}  ({len(xyz) / 25:.1f} сек)  {text}")
        if args.video:
            write_video(out, out.with_suffix(".mp4"))
            print(f"  видео: {out.with_suffix('.mp4')}")


if __name__ == "__main__":
    main()
