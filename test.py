import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import argparse
import torch
import torch.nn.functional as F
import numpy as np
import imageio
from utils.dataloader import test_dataset
from collections import OrderedDict

from model.dig_mamba import DIGMamba
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)

parser = argparse.ArgumentParser()
parser.add_argument('--testsize', type=int, default=256)
parser.add_argument('--pth_path', type=str, default='./snapshots/DIGMamba/DIGMamba.pth')
parser.add_argument('--test_path', type=str, default='./data/2018DSB_prepared')
parser.add_argument('--save_dir', type=str, default='./results')
parser.add_argument('--model_name', type=str, default='DIGMamba')
parser.add_argument('--split', type=str, default='test', choices=['train','val','test'])
opt = parser.parse_args()

data_path = os.path.join(opt.test_path, opt.split)
print("#" * 20)
print("Now test dir is:", data_path)
print("#" * 20)

save_path = os.path.join(opt.save_dir, opt.split)
os.makedirs(save_path, exist_ok=True)

# model
model = DIGMamba(in_chans=3, out_chans=1).to(device)

weights = torch.load(opt.pth_path, map_location='cpu')
if isinstance(weights, dict) and "state_dict" in weights:
    weights = weights["state_dict"]
new_state_dict = OrderedDict()
for k, v in weights.items():
    if 'total_ops' not in k and 'total_params' not in k:
        new_state_dict[k] = v
model.load_state_dict(new_state_dict, strict=True)
model.eval()

image_root = f'{data_path}/images/'
gt_root = f'{data_path}/masks/'
loader = test_dataset(image_root, gt_root, opt.testsize)

for i in range(loader.size):
    image, gt, name = loader.load_data()
    gt = np.asarray(gt, np.float32)
    gt /= (gt.max() + 1e-8)

    image = image.to(device)
    with torch.no_grad():
        logits = model(image)                  # DIGMamba: only image
        logits = F.interpolate(logits, size=gt.shape, mode='bilinear', align_corners=False)
        prob = torch.sigmoid(logits).detach().cpu().numpy().squeeze()
        prob = (prob - prob.min()) / (prob.max() - prob.min() + 1e-8)

    prob_u8 = (prob * 255.0).clip(0, 255).astype(np.uint8)  # no skimage
    imageio.imsave(os.path.join(save_path, name), prob_u8)
