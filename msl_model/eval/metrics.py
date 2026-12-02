"""Үнэлгээний хэмжүүр: DTW-MJE (бүх / гар), BLEU-4, chrF (өгүүллийн IX бүлгийн 2-р хэсэг)."""
import numpy as np

from data.keypoints import HAND_L, HAND_R

HANDS = HAND_R + HAND_L


def dtw_path_cost(cost):
    """cost (N,M) -> (нийт өртөг, замын урт)."""
    N, M = cost.shape
    D = np.full((N + 1, M + 1), np.inf)
    D[0, 0] = 0.0
    L = np.zeros((N + 1, M + 1), np.int32)
    for i in range(1, N + 1):
        ci = cost[i - 1]
        Di, Dp, Li, Lp = D[i], D[i - 1], L[i], L[i - 1]
        for j in range(1, M + 1):
            a, b, c = Dp[j - 1], Dp[j], Di[j - 1]
            if a <= b and a <= c:
                Di[j], Li[j] = a + ci[j - 1], Lp[j - 1] + 1
            elif b <= c:
                Di[j], Li[j] = b + ci[j - 1], Lp[j] + 1
            else:
                Di[j], Li[j] = c + ci[j - 1], Li[j - 1] + 1
    return D[N, M], max(1, L[N, M])


def dtw_mje(pred, gt, gt_mask=None, points=None):
    """pred (N,110,3), gt (M,110,3) мөрөөр нормчилсон координат. Үений дундаж Евклидийн зай, DTW-ээр тааруулна."""
    if points is not None:
        pred, gt = pred[:, points], gt[:, points]
        gt_mask = gt_mask[:, points] if gt_mask is not None else None
    if gt_mask is None:
        gt_mask = np.ones(gt.shape[:2], bool)
    w = gt_mask[None].astype(np.float32)                     # (1, M, J)
    cost = np.empty((len(pred), len(gt)), np.float32)
    for a in range(0, len(pred), 64):                         # санах ой хэмнэх: 64 мөрөөр
        d = np.linalg.norm(pred[a:a + 64, None] - gt[None], axis=-1)
        cost[a:a + 64] = (d * w).sum(-1) / np.maximum(w.sum(-1), 1)
    total, n = dtw_path_cost(cost.astype(np.float64))
    return float(total / n)


def text_metrics(hyps, refs):
    import sacrebleu
    bleu = sacrebleu.corpus_bleu(hyps, [refs])
    chrf = sacrebleu.corpus_chrf(hyps, [refs])
    return {"BLEU4": round(bleu.score, 2), "chrF": round(chrf.score, 2)}
