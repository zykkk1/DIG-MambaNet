import os
import csv
import argparse
from PIL import Image
import numpy as np
import torch

from metrics import iou_score, dice_coef, get_F1, get_accuracy, get_recall, get_precision, get_specificity

EPS = 1e-7


class AverageMeter:
    def __init__(self):
        self.sum = 0.0
        self.count = 0
        self.avg = 0.0

    def update(self, val, n=1):
        val = float(val)
        self.sum += val * n
        self.count += n
        self.avg = self.sum / max(1, self.count)


def _basename_no_ext(p: str) -> str:
    name = os.path.basename(p)
    stem, _ = os.path.splitext(name)
    return stem


def _build_map(folder: str, exts=(".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")):
    """
    返回: {basename: full_path}
    如果同名出现多个后缀，优先按 exts 顺序保留第一个命中的。
    """
    m = {}
    if not os.path.isdir(folder):
        return m

    files = os.listdir(folder)

    def _rank(fn):
        ext = os.path.splitext(fn)[1].lower()
        return exts.index(ext) if ext in exts else 10**9

    files = sorted(files, key=_rank)

    for fn in files:
        ext = os.path.splitext(fn)[1].lower()
        if ext not in exts:
            continue
        stem = os.path.splitext(fn)[0]
        if stem.endswith("_prob"):
            continue
        if stem not in m:
            m[stem] = os.path.join(folder, fn)
    return m


def _read_gray(path: str) -> np.ndarray:
    img = Image.open(path).convert("L")
    arr = np.asarray(img, dtype=np.float32)
    return arr


def _to_prob01(arr: np.ndarray) -> np.ndarray:
    """
    把灰度图稳定转换到 [0,1]。
    - 若最大值 > 1，认为是 0..255，除以255
    - 否则认为已经是 0..1
    """
    if arr.max() > 1.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _resize_like(prob: np.ndarray, h: int, w: int) -> np.ndarray:
    """
    prob: [H,W] 概率图，resize 到 (h,w)。
    概率图用双线性；如果保存的是硬 mask，也不影响，后面会再阈值化。
    """
    if prob.shape[0] == h and prob.shape[1] == w:
        return prob
    img = Image.fromarray((prob * 255.0).astype(np.uint8))
    img = img.resize((w, h), resample=Image.BILINEAR)
    out = np.asarray(img, dtype=np.float32) / 255.0
    return np.clip(out, 0.0, 1.0)


def _default_csv_path(pred_dir: str, thr: float) -> str:
    return os.path.join(pred_dir, f"per_image_metrics_thr{thr:.2f}.csv")


def eval_split(gt_dir: str, pred_dir: str, thr: float, save_csv: bool = True, csv_path: str = None):
    gt_map = _build_map(gt_dir)
    pred_map = _build_map(pred_dir)

    keys = sorted(set(gt_map.keys()) & set(pred_map.keys()))
    miss_pred = sorted(set(gt_map.keys()) - set(pred_map.keys()))
    miss_gt = sorted(set(pred_map.keys()) - set(gt_map.keys()))

    print(f"[GT ] {len(gt_map)} files | [PRED] {len(pred_map)} files | [MATCH] {len(keys)}")
    if len(miss_pred) > 0:
        print(f"[WARN] missing pred for {len(miss_pred)} gts. example: {miss_pred[:10]}")
    if len(miss_gt) > 0:
        print(f"[WARN] missing gt for {len(miss_gt)} preds. example: {miss_gt[:10]}")

    iou_m = AverageMeter()
    dice_m = AverageMeter()
    prec_m = AverageMeter()
    rec_m = AverageMeter()
    acc_m = AverageMeter()
    f1_m = AverageMeter()

    per_image_rows = []

    for k in keys:
        gt = _to_prob01(_read_gray(gt_map[k]))
        pred = _to_prob01(_read_gray(pred_map[k]))

        h, w = gt.shape[:2]
        pred = _resize_like(pred, h, w)

        gt_t = torch.from_numpy(gt).float().unsqueeze(0).unsqueeze(0)   # [1,1,H,W]
        pred_t = torch.from_numpy(pred).float().unsqueeze(0).unsqueeze(0)  # [1,1,H,W]

        # 这里保持和你当前正确结果一致
        from_logits = False

        iou = iou_score(pred_t, gt_t, thr=thr, from_logits=from_logits)
        dice = dice_coef(pred_t, gt_t, thr=thr, from_logits=from_logits)
        precision = get_precision(pred_t, gt_t, thr=thr, from_logits=from_logits)
        recall = get_recall(pred_t, gt_t, thr=thr, from_logits=from_logits)
        acc = get_accuracy(pred_t, gt_t, thr=thr, from_logits=from_logits)
        f1 = get_F1(pred_t, gt_t, thr=thr, from_logits=from_logits)

        iou_m.update(iou)
        dice_m.update(dice)
        prec_m.update(precision)
        rec_m.update(recall)
        acc_m.update(acc)
        f1_m.update(f1)

        per_image_rows.append([
            k,                  # basename，无后缀
            os.path.basename(gt_map[k]),
            os.path.basename(pred_map[k]),
            float(dice),
            float(iou),
            float(recall),
            float(precision),
            float(acc),
            float(f1),
        ])

    if save_csv:
        if csv_path is None:
            csv_path = _default_csv_path(pred_dir, thr)

        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "id",
                "gt_file",
                "pred_file",
                "dice",
                "iou",
                "recall",
                "precision",
                "acc",
                "f1"
            ])
            writer.writerows(per_image_rows)

        print(f"[CSV ] saved to: {csv_path}")

    return {
        "iou": iou_m.avg,
        "dice": dice_m.avg,
        "precision": prec_m.avg,
        "recall": rec_m.avg,
        "acc": acc_m.avg,
        "f1": f1_m.avg,
        "n_match": len(keys),
        "n_gt": len(gt_map),
        "n_pred": len(pred_map),
        "csv_path": csv_path if save_csv else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--testpath", type=str, default="./results", help="pred root, contains split subfolders")
    parser.add_argument("--path", type=str, default="./data/2018DSB_prepared", help="dataset root, contains split/masks")
    parser.add_argument("--splits", type=str, default="test,val", help="comma separated: test,val,train")
    parser.add_argument("--thr", type=float, default=0.5, help="hard threshold for pred")
    parser.add_argument("--save_csv", action="store_true", help="whether to save per-image metrics csv")
    parser.add_argument("--csv_name", type=str, default="", help="custom csv file name, e.g. my_metrics.csv")
    args = parser.parse_args()

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    for split in splits:
        gt_dir = os.path.join(args.path, split, "masks")
        pred_dir = args.testpath

        print("##" * 20)
        print(f"[Split] {split}")
        print("GT  :", gt_dir)
        print("PRED:", pred_dir)

        if not os.path.isdir(gt_dir):
            print(f"[SKIP] GT dir not found: {gt_dir}")
            continue
        if not os.path.isdir(pred_dir):
            print(f"[SKIP] PRED dir not found: {pred_dir}")
            continue

        csv_path = None
        if args.save_csv:
            if args.csv_name.strip():
                csv_path = os.path.join(pred_dir, args.csv_name)
            else:
                csv_path = _default_csv_path(pred_dir, args.thr)

        stats = eval_split(
            gt_dir=gt_dir,
            pred_dir=pred_dir,
            thr=args.thr,
            save_csv=args.save_csv,
            csv_path=csv_path
        )

        print(f"Dice      : {stats['dice']:.6f}")
        print(f"IoU       : {stats['iou']:.6f}")
        print(f"Recall    : {stats['recall']:.6f}")
        print(f"Precision : {stats['precision']:.6f}")
        print(f"Acc       : {stats['acc']:.6f}")
        print(f"F1        : {stats['f1']:.6f}")
        print(f"Matched   : {stats['n_match']} / GT {stats['n_gt']} / PRED {stats['n_pred']}")
        if args.save_csv:
            print(f"CSV       : {stats['csv_path']}")

    print("Done.")


if __name__ == "__main__":
    main()
