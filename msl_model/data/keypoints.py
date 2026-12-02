"""MediaPipe Holistic-ийн цэгүүдээс дохионы хэлэнд чухал 110 цэгийг сонгох.

Дараалал (өгүүллийн VII бүлгийн 2-р хэсэг, хүснэгт "Сонгосон түлхүүр цэгүүд"):
  0-7     дээд бие (8):  хамар, зүүн/баруун мөр, тохой, бугуй, хүзүү (мөрний дунд)
  8-28    баруун гар (21)
  29-49   зүүн гар (21)
  50-109  нүүр (60):  уруул 20, хөмсөг 10, нүд 16, нүүрний хүрээ 14
"""
import numpy as np

BODY_NAMES = ["NOSE", "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
              "LEFT_WRIST", "RIGHT_WRIST"]          # + хүзүү (тооцоолно)
NECK = 7
L_SHOULDER, R_SHOULDER = 1, 2

LIPS = [61, 40, 37, 0, 267, 270, 291, 321, 17, 91,          # гадна уруул
        78, 81, 13, 311, 308, 402, 14, 178, 82, 312]        # дотор уруул
BROWS = [46, 53, 52, 65, 70, 276, 283, 282, 295, 300]
EYES = [33, 160, 158, 133, 153, 144, 159, 145,
        263, 387, 385, 362, 380, 373, 386, 374]
OVAL = [10, 338, 297, 389, 454, 361, 397, 152, 172, 132, 234, 162, 67, 109]
FACE_IDX = LIPS + BROWS + EYES + OVAL                       # 60

N_POINTS = 110
PARTS = {                      # VQ-VAE-ийн хэсгүүд: цэгийн индексүүд
    "hands": list(range(8, 50)),
    "body": list(range(0, 8)),
    "face": list(range(50, 110)),
}
PART_NAMES = ["hands", "body", "face"]
HAND_R = list(range(8, 29))
HAND_L = list(range(29, 50))


def part_dims(part):
    return len(PARTS[part]) * 3


def _offsets(header):
    off, start = {}, 0
    for c in header.components:
        off[c.name] = (start, c.points)
        start += len(c.points)
    return off


def holistic_index(header):
    """110 цэгийн holistic доторх индекс. Хүзүүний оронд -1 буцаана."""
    off = _offsets(header)
    if "POSE_LANDMARKS" not in off:
        raise ValueError("pose файлд POSE_LANDMARKS алга: MediaPipe Holistic-аар гаргасан эсэхийг шалгана уу")
    ps, pnames = off["POSE_LANDMARKS"]
    idx = [ps + pnames.index(n) for n in BODY_NAMES] + [-1]
    for comp in ("RIGHT_HAND_LANDMARKS", "LEFT_HAND_LANDMARKS"):
        s, names = off[comp]
        idx += [s + i for i in range(len(names))][:21]
    fs, fnames = off["FACE_LANDMARKS"]
    idx += [fs + i for i in FACE_IDX]
    assert len(idx) == N_POINTS
    return np.array(idx)


def select_points(pose):
    """pose_format.Pose -> (xyz (T,110,3) float32, conf (T,110) float32). Эхний хүнийг авна."""
    idx = holistic_index(pose.header)
    data = np.asarray(pose.body.data.filled(0) if hasattr(pose.body.data, "filled") else pose.body.data)
    conf = np.asarray(pose.body.confidence)
    data, conf = data[:, 0], conf[:, 0]
    if data.shape[-1] == 2:
        data = np.concatenate([data, np.zeros_like(data[..., :1])], -1)
    data = data[..., :3]
    safe = np.where(idx < 0, 0, idx)
    xyz = data[:, safe].astype(np.float32)
    c = conf[:, safe].astype(np.float32)
    ls, rs = xyz[:, L_SHOULDER], xyz[:, R_SHOULDER]
    xyz[:, NECK] = (ls + rs) / 2
    c[:, NECK] = np.minimum(c[:, L_SHOULDER], c[:, R_SHOULDER])
    return xyz, c
