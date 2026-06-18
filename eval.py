import argparse
import os

import numpy as np
from PIL import Image

from metrics import dice_coef, get_F1, get_accuracy, get_precision, get_recall, iou_score
from utils.Evalutils import AverageMeter


def _prediction_dir(testpath, dataname):
    if os.path.basename(os.path.normpath(testpath)) == dataname:
        return testpath
    return os.path.join(testpath, dataname)


if __name__ == '__main__':
    parse = argparse.ArgumentParser()
    parse.add_argument('--testpath', type=str, default='./results',
                       help='prediction root, or a direct dataset prediction directory such as ./results/test')
    parse.add_argument('--path', type=str, default='./data/2018DSB_prepared',
                       help='dataset root containing test/masks and optional val/masks')
    args = parse.parse_args()

    dataname = os.listdir(args.path)

    for _dataname in ['test', 'val']:
        if _dataname not in dataname:
            continue

        gtpath = os.path.join(args.path, _dataname, 'masks')
        prepath = _prediction_dir(args.testpath, _dataname)
        files = os.listdir(gtpath)
        lens = len(files)
        print('##' * 20)
        print(_dataname, 'length: ', lens)
        print('##' * 20)

        iou = AverageMeter()
        dice = AverageMeter()
        f1 = AverageMeter()
        acc = AverageMeter()
        recall = AverageMeter()
        precision = AverageMeter()

        for file in files:
            gtfile = os.path.join(gtpath, file)
            prefile = os.path.join(prepath, file)
            gt = Image.open(gtfile).convert('L')
            pre = Image.open(prefile).convert('L')
            gt = np.asarray(gt)
            pre = np.asarray(pre)
            h, w = gt.shape[:2]
            gt = gt.reshape(h, w, 1) / 255.0
            pre = pre.reshape(h, w, 1) / 255.0

            iou.update(iou_score(pre, gt))
            dice.update(dice_coef(pre, gt))
            f1.update(get_F1(pre, gt))
            acc.update(get_accuracy(pre, gt))
            recall.update(get_recall(pre, gt))
            precision.update(get_precision(pre, gt))

        print('Dice', dice.avg)
        print('Iou', iou.avg)
        print('recall', recall.avg)
        print('precision', precision.avg)
        print('acc:', acc.avg)
        print('f1', f1.avg)
