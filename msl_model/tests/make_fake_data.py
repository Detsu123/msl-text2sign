"""Кодыг шалгах жижиг хуурамч өгөгдөл үүсгэх (бодит өгөгдөлгүйгээр бүх дамжлагыг туршина).

  python tests/make_fake_data.py tests/fake
Үүсгэнэ: fake/final (data_root), fake/drive1 (raw_root, full.pose), fake/mnsl, fake/verified.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
from pose_format import Pose
from pose_format.numpy import NumPyPoseBody
from pose_format.pose_header import PoseHeader, PoseHeaderComponent, PoseHeaderDimensions

BODY = ["NOSE", "LEFT_EYE_INNER", "LEFT_EYE", "LEFT_EYE_OUTER", "RIGHT_EYE_INNER", "RIGHT_EYE", "RIGHT_EYE_OUTER",
        "LEFT_EAR", "RIGHT_EAR", "MOUTH_LEFT", "MOUTH_RIGHT", "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW",
        "RIGHT_ELBOW", "LEFT_WRIST", "RIGHT_WRIST", "LEFT_PINKY", "RIGHT_PINKY", "LEFT_INDEX", "RIGHT_INDEX",
        "LEFT_THUMB", "RIGHT_THUMB", "LEFT_HIP", "RIGHT_HIP", "LEFT_KNEE", "RIGHT_KNEE", "LEFT_ANKLE",
        "RIGHT_ANKLE", "LEFT_HEEL", "RIGHT_HEEL", "LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX"]
HAND = ["WRIST", "THUMB_CMC", "THUMB_MCP", "THUMB_IP", "THUMB_TIP", "INDEX_FINGER_MCP", "INDEX_FINGER_PIP",
        "INDEX_FINGER_DIP", "INDEX_FINGER_TIP", "MIDDLE_FINGER_MCP", "MIDDLE_FINGER_PIP", "MIDDLE_FINGER_DIP",
        "MIDDLE_FINGER_TIP", "RING_FINGER_MCP", "RING_FINGER_PIP", "RING_FINGER_DIP", "RING_FINGER_TIP",
        "PINKY_MCP", "PINKY_PIP", "PINKY_DIP", "PINKY_TIP"]
WORDS = ["өнөөдөр", "улаанбаатарт", "цас", "орно", "засгийн", "газар", "хурал", "болно", "сургууль", "эмнэлэг",
         "цаг", "агаар", "дулаан", "хүйтэн", "мэдээ", "иргэд", "төсөв", "хууль", "баталлаа", "салхи"]


def header():
    comps = [PoseHeaderComponent("POSE_LANDMARKS", BODY, [(11, 12)], [(255, 0, 0)], "XYZC"),
             PoseHeaderComponent("FACE_LANDMARKS", [str(i) for i in range(468)], [], [(128, 0, 0)], "XYZC"),
             PoseHeaderComponent("LEFT_HAND_LANDMARKS", HAND, [(0, 1)], [(0, 255, 0)], "XYZC"),
             PoseHeaderComponent("RIGHT_HAND_LANDMARKS", HAND, [(0, 1)], [(0, 0, 255)], "XYZC"),
             PoseHeaderComponent("POSE_WORLD_LANDMARKS", BODY, [], [(255, 0, 0)], "XYZC")]
    return PoseHeader(0.1, PoseHeaderDimensions(512, 512, 512), comps)


def fake_motion(T, rng, words):
    """Үг бүрт өөрийн гарын хөдөлгөөний хэв маяг."""
    P = 33 + 468 + 21 + 21 + 33
    data = np.zeros((T, 1, P, 3), np.float32)
    base = rng.uniform(100, 400, (P, 3)).astype(np.float32)
    base[11] = [200, 300, 0]
    base[12] = [312, 300, 0]
    t = np.arange(T, dtype=np.float32)[:, None, None]                       # (T,1,1)
    seg = np.linspace(0, len(words), T, endpoint=False).astype(int)
    freq = np.array([1 + (sum(map(ord, w)) % 7) for w in words], np.float32)[seg][:, None, None]
    phase = (np.arange(P, dtype=np.float32) * 0.1)[None, :, None]            # (1,P,1)
    data[:, 0] = base[None] + 8 * np.sin(t * 0.2 * freq + phase)
    conf = np.ones((T, 1, P), np.float32)
    drop = rng.random(T) < 0.05
    conf[drop, 0, 501:522] = 0           # зүүн гар заримдаа алга
    data[drop, 0, 501:522] = 0
    return data, conf


def write(path, data, conf):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        Pose(header(), NumPyPoseBody(fps=25, data=data, confidence=conf)).write(f)


def main(out):
    out = Path(out)
    rng = np.random.default_rng(0)
    final, drive = out / "final", out / "drive1"
    rows, texts = [], []
    vids = [f"mnb_tsagiin_khurd_202510{d:02d}_001" for d in range(1, 9)]
    for v in vids:
        sents = [[WORDS[i] for i in rng.integers(0, len(WORDS), rng.integers(3, 7))] for _ in range(12)]
        durs = [len(s) * 0.6 + 0.5 for s in sents]
        T = int((sum(durs) + 4) * 25)
        allw = [w for s in sents for w in s]
        data, conf = fake_motion(T, rng, allw)
        write(drive / "01_interim" / "mnb_tsagiin_khurd" / v / "pose" / "full.pose", data, conf)
        t = 1.0
        for i, (s, d) in enumerate(zip(sents, durs), 1):
            sid = f"{v}_s{i:04d}"
            a, b = int(t * 25), int((t + d) * 25) + 1
            write(final / "03_processed" / "segments" / f"{sid}.pose", data[a:b], conf[a:b])
            text = " ".join(s).capitalize() + "."
            if i == 1:
                text = "2025 оны 10 дугаар сарын 31-нд " + text
            rows.append({"segment_id": sid, "video_id": v, "source": "mnb_tsagiin_khurd",
                         "signer_id": f"signer_00{1 + (i % 3)}", "start_ms": int(t * 1000), "end_ms": int((t + d) * 1000),
                         "duration_s": d, "fps": 25, "text_mn": text, "usable": True,
                         "pose_file": f"segments/{sid}.pose"})
            texts.append(text)
            t += d
    (final / "03_processed" / "segments.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    sp = final / "splits" / "v1"
    sp.mkdir(parents=True, exist_ok=True)
    for name, vs in (("train", vids[:6]), ("dev", vids[6:7]), ("test", vids[7:])):
        (sp / f"{name}.txt").write_text("\n".join(r["segment_id"] for r in rows if r["video_id"] in vs) + "\n", encoding="utf-8")
    (out / "verified.txt").write_text("\n".join(vids[:6]) + "\n", encoding="utf-8")
    # mnsl
    mrows = []
    for i, w in enumerate(WORDS):
        data, conf = fake_motion(30, rng, [w])
        write(out / "mnsl" / "pose" / f"mnsl_{i:04d}_sign.pose", data, conf)
        mrows.append({"segment_id": f"mnsl_{i:04d}_sign", "video_id": f"mnsl_{i:04d}", "source": "mnsl_dict",
                      "start_ms": 0, "end_ms": 1160, "kind": "sign", "text_mn": w, "usable": True,
                      "pose_file": f"pose/mnsl_{i:04d}_sign.pose"})
    (out / "mnsl" / "segments.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in mrows), encoding="utf-8")
    # жижиг Unigram токенчлогч (HF hub-гүй туршилтад)
    from tokenizers import SentencePieceUnigramTokenizer
    from tokenizers.processors import TemplateProcessing
    from transformers import PreTrainedTokenizerFast
    sp = SentencePieceUnigramTokenizer()
    sp.train_from_iterator(texts + WORDS * 3, vocab_size=150, special_tokens=["<pad>", "</s>", "<unk>"],
                           unk_token="<unk>", show_progress=False)
    sp.post_processor = TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
    tok = PreTrainedTokenizerFast(tokenizer_object=sp, pad_token="<pad>", eos_token="</s>", unk_token="<unk>")
    tok.save_pretrained(str(out / "tokenizer"))
    print(f"✔ {out}: {len(rows)} өгүүлбэр, {len(vids)} видео, {len(mrows)} толийн дохио")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tests/fake")
