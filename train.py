# -*- coding: utf-8 -*-
import gc
import time
from tabnanny import verbose
import wandb
import torch
from torch import nn
from torch.autograd import Variable
import os

import argparse
from datetime import datetime

from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR

from tools.metrics import iou_score
from tools.utils import AverageMeter
from utils.dataloader import get_loader, test_dataset
from utils.utils import clip_gradient, AvgMeter
import torch.nn.functional as F
import numpy as np
from tools.iou_add_bce_loss import IOU_add_bce_Loss
# from torchstat import stat

### import models ...
from model.dig_mamba import DIGMamba


# 调节学习率
def adjust_learnrate(optims, lr):
    for param_groups in optims.param_groups:
        param_groups['lr'] = lr

# 测试代码
def test(model, path):

    ##### put ur data_path of TestDataSet/Kvasir here #####
    data_path = path
    # print("test path : ",data_path)
    #####                                             #####

    model.eval()
    # 路径
    image_root = '{}/images/'.format(data_path)
    gt_root = '{}/masks/'.format(data_path)
    # 封装成test_loader
    test_loader = test_dataset(image_root, gt_root, 256)
    b = 0.0
    print('[test_size]', test_loader.size)
    for i in range(test_loader.size):
        print("test img:{}".format(i))
        image, gt, name = test_loader.load_data()
        gt = np.asarray(gt, np.float32)
        gt /= (gt.max() + 1e-8)
        image = image.cuda()

        res5 = model(image)
        res = res5
        res = F.interpolate(res, size=gt.shape,
                            mode='bilinear', align_corners=False)
        #  F.upsample(res, size=gt.shape, mode='bilinear', align_corners=False)
        res = res.sigmoid().data.cpu().numpy().squeeze()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)

        input = res
        target = np.array(gt)
        N = gt.shape
        smooth = 1
        input_flat = np.reshape(input, (-1))
        target_flat = np.reshape(target, (-1))

        intersection = (input_flat*target_flat)

        loss = (2 * intersection.sum() + smooth) / \
            (input.sum() + target.sum() + smooth)

        a = '{:.4f}'.format(loss)
        a = float(a)
        b = b + a

    return b/test_loader.size

# 训练脚本
def train(name, train_loader, model, optimizer, epoch, test_path):
    model.train()
    # ---- loss function ---- 损失函数
    criterion = IOU_add_bce_Loss()
    # ---- multi-scale training ---- 扩充数据集
    size_rates = [0.75,1,1.25]
    loss_record5 = AvgMeter()
    avgmeter1 = AverageMeter()
    avgmeter2 = AverageMeter()
    # 遍历
    for i, pack in enumerate(train_loader, start=1):
        print("train img:{}".format(i))
        for rate in size_rates:
            optimizer.zero_grad()
            # ---- data prepare ----
            images, gts = pack
            dev = next(model.parameters()).device
            images = Variable(images).to(dev)
            gts = Variable(gts).to(dev)
            # images = Variable(images).cuda()
            # gts = Variable(gts).cuda()
            # images = Variable(images)
            # gts = Variable(gts)
            # ---- rescale ----
            trainsize = int(round(opt.trainsize*rate/32)*32)
            if rate != 1:
                images = F.interpolate(images, size=(
                    trainsize, trainsize), mode='bilinear', align_corners=True)
                gts = F.interpolate(gts, size=(
                    trainsize, trainsize), mode='bilinear', align_corners=True)
            # ---- forward ----
            lateral_map_5 = model(images)
            # ---- loss function ----
            loss5 = criterion(lateral_map_5, gts)
            loss = loss5
            iou = iou_score(lateral_map_5, gts)
            # dice = dice_coef(lateral_map_5, gts)
            avgmeter1.update(iou, opt.batchsize)
            # avgmeter2.update(dice, opt.batchsize)
            loss_record5.update(loss5.data, opt.batchsize)

            # ---- backward ----
            loss.backward()
            clip_gradient(optimizer, opt.clip)
            optimizer.step()

        # ---- train visualization ----
        if i % 5 == 0 or i == total_step:
            print('{} Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], '
                  ' lateral-5: {:0.4f}]'.
                  format(datetime.now(), epoch, opt.epoch, i, total_step,
                         loss_record5.show()))
        del images, gts, lateral_map_5
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    save_path = 'snapshots/{}/'.format(opt.train_save)
    os.makedirs(save_path, exist_ok=True)

    if (epoch+1) % 1 == 0:
        meandice = test(model, test_path)
        if getattr(opt, "use_wandb", False):
            wandb.log({
                "mean dice": meandice,
                "Train loss": loss.item(),
                "loss": loss_record5.show(),
                "iou": iou
            })
        fp = open('./log/log-'+name+'.txt', 'a')
        fp.write(str(meandice)+'\n')
        fp.close()

        fp = open('./log/best-'+name+'.txt', 'r')
        best = fp.read()
        fp.close()

        if meandice > float(best):
            if getattr(opt, "use_wandb", False) and wandb.run is not None:
                wandb.run.summary["best meandice"] = meandice
                wandb.run.summary["best epoch"] = epoch
            fp = open('./log/best-'+name+'.txt', 'w')
            fp.write(str(meandice))
            fp.close()
            fp = open('./log/best-'+name+'.txt', 'r')
            best = fp.read()
            fp.close()
            torch.save(model.state_dict(), save_path + name+'.pth')
            print('[Saving Snapshot:]', save_path +
                  name+'.pth', meandice, '[best:]', best)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', type=int,
                        default=400, help='epoch number')

    parser.add_argument('--lr', type=float,
                        default=1e-4, help='learning rate')

    parser.add_argument('--optimizer', type=str,
                        default='Adam', help='choosing optimizer Adam or SGD')

    parser.add_argument('--augmentation',
                        default=True, help='choose to do random flip rotation')

    parser.add_argument('--batchsize', type=int,
                        default=12, help='training batch size')

    parser.add_argument('--trainsize', type=int,
                        default=256, help='training dataset size')

    parser.add_argument('--clip', type=float,
                        default=0.5, help='gradient clipping margin')

    parser.add_argument('--decay_rate', type=float,
                        default=0.1, help='decay rate of learning rate')

    parser.add_argument('--decay_epoch', type=int,
                        default=50, help='every n epochs decay learning rate')

    parser.add_argument('--train_path', type=str,
                        default='./data/2018DSB_prepared/train', help='path to train dataset')

    parser.add_argument('--test_path', type=str,
                        default='./data/2018DSB_prepared/test', help='path to test dataset')

    parser.add_argument('--train_save', type=str,
                        default='mpfc_or',help='SE you te zheng rong he')
    parser.add_argument('--model_name', type=str, default='DIGMamba',
                        help='please input your model')
    parser.add_argument('--use_wandb', action='store_true',
                        help='enable Weights & Biases logging')
    parser.add_argument('--wandb_project', type=str, default='DIG-MambaNet',
                        help='Weights & Biases project name')
    parser.add_argument('--wandb_name', type=str, default=None,
                        help='Weights & Biases run name')
    opt = parser.parse_args()

    if opt.use_wandb:
        wandb.init(project=opt.wandb_project, name=opt.wandb_name or opt.train_save)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)
    A = [DIGMamba(in_chans=3, out_chans=1)]
    print(len((A)))
    num = -1
    for i in range(len(A)):
        tmp = A[i].__class__.__name__
        if tmp == opt.model_name:
            num = i
            break
    print(num)
    if num == -1:
        raise RuntimeError('model Error!')
    # weights = torch.load('./snapshots/DIGMamba/DIGMamba.pth', map_location='cpu')
    # from collections import OrderedDict
    #
    # new_state_dict = OrderedDict()
    # # print("k:")
    # for k, v in weights.items():
    #     if 'total_ops' not in k and 'total_params' not in k:
    #         # print(k)
    #         name = k
    #         new_state_dict[name] = v
    #
    # # for name, para in A[0].named_parameters():
    # #     # 除head, pre_logits外，其他权重全部冻结
    # #     if "att" not in name:
    # #         para.requires_grad_(False)
    # #     else:
    # #         print("training {}".format(name))
    #
    # A[0].load_state_dict(new_state_dict)
    model = A[num].to(device)

    # model = A[num]
    name = model.__class__.__name__

    flname = opt.train_save
    print("train: ", name)
    fp = open('./log/best-'+flname+'.txt', 'w')
    fp.write('0\n')
    fp.close()

    params = model.parameters()

    if opt.optimizer == 'Adam':
        optimizer = torch.optim.Adam(params, opt.lr)
    else:
        optimizer = torch.optim.SGD(
            params, opt.lr, weight_decay=5e-4, momentum=0.9)

    image_root = '{}/images/'.format(opt.train_path)
    gt_root = '{}/masks/'.format(opt.train_path)

    train_loader = get_loader(image_root, gt_root, batchsize=opt.batchsize,
                              trainsize=opt.trainsize, augmentation=opt.augmentation)
    total_step = len(train_loader)

    print("#"*20, "Start Training", "#"*20)
    print("#"*20, "Train params", "#"*20)
    print("model: ", model.__class__.__name__)
    print("batch size: ", opt.batchsize)
    print("train size: ", opt.trainsize)
    print("init lr: ", opt.lr)
    print("train path : ", opt.train_path)
    print("test path : ", opt.test_path)
    print("#"*20, "Training", "#"*20)
    # time.sleep(10)
    lrs=CosineAnnealingLR(optimizer,T_max=40)
    for epoch in range(1, opt.epoch):
        # adjust_learnrate(optimizer,lr)
        print("epoch:", epoch)
        print("lr: ", optimizer.param_groups[0]['lr'])
        train(flname, train_loader, model, optimizer, epoch, opt.test_path)
        lrs.step()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
