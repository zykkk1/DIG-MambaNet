#!/usr/bin/env python
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import torch
import torch.nn.functional as F
from torch.autograd import Variable
import numpy as np

def _iou(pred, target, size_average = True):

    b = pred.shape[0]
    IoU = 0.0
    for i in range(0,b):
        #compute the IoU of the foreground
        Iand1 = torch.sum(target[i,:,:,:]*pred[i,:,:,:])
        Ior1 = torch.sum(target[i,:,:,:]) + torch.sum(pred[i,:,:,:])-Iand1
        IoU1 = Iand1/Ior1

        #IoU loss is (1-IoU1)
        IoU = IoU + (1-IoU1)

    return IoU/b

class IOU(torch.nn.Module):
    def __init__(self, size_average = True):
        super(IOU, self).__init__()
        self.size_average = size_average

    def forward(self, pred, target):
        pred = F.sigmoid(pred)
        return _iou(pred, target, self.size_average)




def make_one_hot(input, num_classes):
    """Convert class index tensor to one hot encoding tensor.
    Args:
         input: A tensor of shape [N, 1, *]
         num_classes: An int of number of class
    Returns:
        A tensor of shape [N, num_classes, *]
    """
    shape = np.array(input.shape)
    shape[1] = num_classes
    shape = tuple(shape)
    result = torch.zeros(shape)
    result = result.scatter_(1, input.cpu(), 1)

    return result


class BinaryDiceLoss(nn.Module):
    """Dice loss of binary class
    Args:
        smooth: A float number to smooth loss, and avoid NaN error, default: 1
        p: Denominator value: \sum{x^p} + \sum{y^p}, default: 2
        predict: A tensor of shape [N, *]
        target: A tensor of shape same with predict
        reduction: Reduction method to apply, return mean over batch if 'mean',
            return sum if 'sum', return a tensor of shape [N,] if 'none'
    Returns:
        Loss tensor according to arg reduction
    Raise:
        Exception if unexpected reduction
    """
    def __init__(self, smooth=1, p=2, reduction='mean'):
        super(BinaryDiceLoss, self).__init__()
        self.smooth = smooth
        self.p = p
        self.reduction = reduction

    def forward(self, predict, target):
        assert predict.shape[0] == target.shape[0], "predict & target batch size don't match"
        predict = predict.contiguous().view(predict.shape[0], -1)
        target = target.contiguous().view(target.shape[0], -1)

        num = torch.sum(torch.mul(predict, target), dim=1) + self.smooth
        den = torch.sum(predict.pow(self.p) + target.pow(self.p), dim=1) + self.smooth

        loss = 1 - num / den

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        elif self.reduction == 'none':
            return loss
        else:
            raise Exception('Unexpected reduction {}'.format(self.reduction))


class DiceLoss(nn.Module):
    """Dice loss, need one hot encode input
    Args:
        weight: An array of shape [num_classes,]
        ignore_index: class index to ignore
        predict: A tensor of shape [N, C, *]
        target: A tensor of same shape with predict
        other args pass to BinaryDiceLoss
    Return:
        same as BinaryDiceLoss
    """
    def __init__(self, weight=None, ignore_index=None, **kwargs):
        super(DiceLoss, self).__init__()
        self.kwargs = kwargs
        self.weight = weight
        self.ignore_index = ignore_index

    def forward(self, predict, target):
        assert predict.shape == target.shape, 'predict & target shape do not match'
        dice = BinaryDiceLoss(**self.kwargs)
        total_loss = 0
        predict = F.sigmoid(predict)
        # predict = F.softmax(predict,dim=1)
        # print(predict.shape)
        for i in range(target.shape[1]):
            if i != self.ignore_index:
                dice_loss = dice(predict[:, i], target[:, i])
                if self.weight is not None:
                    assert self.weight.shape[0] == target.shape[1], \
                        'Expect weight shape [{}], get[{}]'.format(target.shape[1], self.weight.shape[0])
                    dice_loss *= self.weights[i]
                total_loss += dice_loss

        return total_loss/target.shape[1]


class Dice_add_bce_Loss(nn.Module):
    def __init__(self, weight=None, ignore_index=None, **kwargs):
        super(Dice_add_bce_Loss, self).__init__()
        self.criterion1 = DiceLoss()
        self.criterion2=nn.BCEWithLogitsLoss()
    def forward(self, predict, target):

        loss1 = self.criterion1(predict,target)

        loss2=self.criterion2(predict,target)
        loss=0.5*loss1+0.5*loss2

        return loss


class Iou_add_bce_Loss(nn.Module):
    def __init__(self, weight=None, ignore_index=None, **kwargs):
        super(Iou_add_bce_Loss, self).__init__()
        self.criterion1 = IOU()
        self.criterion2=nn.BCEWithLogitsLoss()
    def forward(self, predict, target):

        loss1 = self.criterion1(predict,target)

        loss2=self.criterion2(predict,target)
        loss=0.5*loss1+0.5*loss2

        return loss
# #
# class Iou_add_bce_Loss(nn.Module):
#     def __init__(self, weight=None, ignore_index=None, **kwargs):
#         super(Iou_add_bce_Loss, self).__init__()
#         # self.criterion1 = IOU()
#         # self.criterion2=nn.BCEWithLogitsLoss()
    # def forward(self, predict, target):
    #
    #     # loss1 = self.criterion1(predict,target)
    #     #
    #     # loss2=self.criterion2(predict,target)
    #     # loss=0.5*loss1+0.5*loss2
    #     weit = 1 + 5 * torch.abs(F.avg_pool2d(target, kernel_size=31, stride=1, padding=15) - target)
    #     wbce = F.binary_cross_entropy_with_logits(predict, target, reduce='none')
    #     wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))
    #
    #     pred = torch.sigmoid(predict)
    #     inter = ((pred * target) * weit).sum(dim=(2, 3))
    #     union = ((pred + target) * weit).sum(dim=(2, 3))
    #     wiou = 1 - (inter + 1) / (union - inter + 1)
    #     return (wbce + wiou).mean()
    #     # loss=wbce*0.5+wbce*0.5
    #     # return loss

if __name__ == "__main__":

    label = torch.ones((2,1,512,512))
    pre = torch.zeros((2,1,512,512))

    criterion = Iou_add_bce_Loss()
    loss = criterion(pre,label)
    print(loss)