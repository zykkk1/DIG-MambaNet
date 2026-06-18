import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

import torch
import torch.nn.functional as F
import numpy as np
import os, argparse

import imageio
from utils.dataloader import test_dataset
from collections import OrderedDict
from skimage import img_as_ubyte

from model.dig_mamba import DIGMamba

# from demo330.unet5_M2_2_add import Unet # mei you te zhenf rong he
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)

parser = argparse.ArgumentParser()
parser.add_argument('--testsize', type=int, default=256, help='testing size')
parser.add_argument('--pth_path', type=str, default='./snapshots/DIGMamba/DIGMamba.pth',
                    help='path to the trained checkpoint')
parser.add_argument('--test_path', type=str, default='./data/2018DSB_prepared',
                    help='dataset root containing test/images and test/masks')
parser.add_argument('--train_save', type=str, default='')
parser.add_argument('--save_path', type=str, default='./results',
                    help='directory for predicted masks')
opt = parser.parse_args()

for _data_name in ['test']:
    targetdir = os.listdir(opt.test_path)

    if (_data_name not in targetdir):
        continue

    data_path = os.path.join(opt.test_path, _data_name)
    print("#" * 20)
    print("Now test dir is: ", data_path)
    print("#" * 20)

    save_path = os.path.join(opt.save_path, _data_name)
    model = DIGMamba(in_chans=3, out_chans=1)

    ckpt = torch.load(opt.pth_path, map_location="cpu")
    # 兼容有人保存 {"state_dict": ...} 的情况
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]

    new_state_dict = OrderedDict()
    for k, v in ckpt.items():
        if ("total_ops" not in k) and ("total_params" not in k):
            new_state_dict[k] = v

    model.load_state_dict(new_state_dict, strict=True)
    model.to(device)
    model.eval()

    os.makedirs(save_path, exist_ok=True)
    image_root = os.path.join(data_path, 'images') + os.sep
    gt_root = os.path.join(data_path, 'masks') + os.sep
    test_loader = test_dataset(image_root, gt_root, opt.testsize)

    for i in range(test_loader.size):
        image, gt, name = test_loader.load_data()
        gt = np.asarray(gt, np.float32)
        gt /= (gt.max() + 1e-8)
        image = image.to(device)
        res = model(image)
        print(res.shape)
        res = F.interpolate(res, size=(gt.shape), mode='bilinear', align_corners=False)
        res = res.sigmoid().data.cpu().numpy().squeeze()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)

        imageio.imsave(os.path.join(save_path, name), img_as_ubyte(res))
