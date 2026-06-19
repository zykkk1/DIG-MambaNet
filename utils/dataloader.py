# utils/dataloader.py (final recommended)
import os
import random
import numpy as np
import torch
import torch.utils.data as data
import torchvision.transforms as transforms
from PIL import Image

try:
    from torchvision.transforms import InterpolationMode
    _BILINEAR = InterpolationMode.BILINEAR
    _NEAREST = InterpolationMode.NEAREST
except Exception:
    _BILINEAR = Image.BILINEAR
    _NEAREST = Image.NEAREST

_IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
_GT_EXTS  = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def _rank_ext(fn, exts):
    ext = os.path.splitext(fn)[1].lower()
    return exts.index(ext) if ext in exts else 10**9


def _build_map(folder, exts):
    """
    {basename: full_path}
    same basename with multiple extensions -> keep by exts priority order.
    """
    m = {}
    if not os.path.isdir(folder):
        return m

    files = sorted(os.listdir(folder), key=lambda fn: _rank_ext(fn, exts))
    for fn in files:
        ext = os.path.splitext(fn)[1].lower()
        if ext not in exts:
            continue
        stem = os.path.splitext(fn)[0]
        if stem not in m:
            m[stem] = os.path.join(folder, fn)
    return m


def _random_rotation(deg, interpolation):
    try:
        return transforms.RandomRotation(deg, interpolation=interpolation)
    except TypeError:
        return transforms.RandomRotation(deg, resample=interpolation)


def _resize(size, interpolation):
    try:
        return transforms.Resize(size, interpolation=interpolation)
    except TypeError:
        return transforms.Resize(size)


def _paired_lists(image_root, gt_root, strict_match=False):
    img_map = _build_map(image_root, _IMG_EXTS)
    gt_map = _build_map(gt_root, _GT_EXTS)

    img_keys = set(img_map.keys())
    gt_keys = set(gt_map.keys())
    keys = sorted(img_keys & gt_keys)

    miss_gt = sorted(img_keys - gt_keys)
    miss_img = sorted(gt_keys - img_keys)

    if strict_match and (miss_gt or miss_img):
        raise RuntimeError(
            f"Basename mismatch. missing gts={len(miss_gt)}, missing imgs={len(miss_img)}. "
            f"example miss_gt={miss_gt[:5]}, miss_img={miss_img[:5]}"
        )
    if miss_gt:
        print(f"[WARN] missing GT for {len(miss_gt)} images. example: {miss_gt[:10]}")
    if miss_img:
        print(f"[WARN] missing image for {len(miss_img)} gts. example: {miss_img[:10]}")

    images = [img_map[k] for k in keys]
    gts    = [gt_map[k]  for k in keys]
    names  = [k + ".png" for k in keys]  # unified save name

    if len(images) == 0:
        raise RuntimeError(
            f"No paired samples found.\n"
            f"image_root={image_root}\n"
            f"gt_root={gt_root}\n"
            f"Check folder names and extensions."
        )
    return images, gts, names


class PolypDataset(data.Dataset):
    def __init__(self, image_root, gt_root, trainsize, augmentations, strict_match=False, return_name=False):
        self.trainsize = int(trainsize)
        self.augmentations = bool(augmentations)
        self.return_name = bool(return_name)

        self.images, self.gts, self.names = _paired_lists(image_root, gt_root, strict_match=strict_match)
        self.size = len(self.images)
        print(f"[TrainDataset] size={self.size} aug={self.augmentations} strict={strict_match}")

        if self.augmentations:
            self.img_transform = transforms.Compose([
                _random_rotation(90, _BILINEAR),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomHorizontalFlip(p=0.5),
                _resize((self.trainsize, self.trainsize), _BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225]),
            ])
            self.gt_transform = transforms.Compose([
                _random_rotation(90, _NEAREST),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomHorizontalFlip(p=0.5),
                _resize((self.trainsize, self.trainsize), _NEAREST),
                transforms.ToTensor(),
            ])
        else:
            self.img_transform = transforms.Compose([
                _resize((self.trainsize, self.trainsize), _BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225]),
            ])
            self.gt_transform = transforms.Compose([
                _resize((self.trainsize, self.trainsize), _NEAREST),
                transforms.ToTensor(),
            ])

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        image = Image.open(self.images[index]).convert("RGB")
        gt    = Image.open(self.gts[index]).convert("L")

        # sync random aug for (image, gt)
        seed = np.random.randint(2147483647)
        random.seed(seed); torch.manual_seed(seed)
        image = self.img_transform(image)

        random.seed(seed); torch.manual_seed(seed)
        gt = self.gt_transform(gt)

        # binarize GT to {0,1}
        gt = (gt > 0.5).float()

        if self.return_name:
            return image, gt, self.names[index]
        return image, gt


def get_loader(image_root, gt_root, batchsize, trainsize,
               shuffle=True, num_workers=4, pin_memory=True,
               augmentation=False, strict_match=False, return_name=False):
    dataset = PolypDataset(
        image_root, gt_root, trainsize,
        augmentations=augmentation,
        strict_match=strict_match,
        return_name=return_name
    )
    loader = data.DataLoader(
        dataset,
        batch_size=batchsize,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )
    return loader


class test_dataset:
    """
    Basename-paired test loader:
    - image is resized to testsize
    - gt remains original size (PIL), so caller can resize pred back to gt size
    """
    def __init__(self, image_root, gt_root, testsize, strict_match=False):
        self.testsize = int(testsize)
        self.images, self.gts, self.names = _paired_lists(image_root, gt_root, strict_match=strict_match)
        self.size = len(self.images)
        self.index = 0
        print(f"[TestDataset] size={self.size} strict={strict_match}")

        self.transform = transforms.Compose([
            _resize((self.testsize, self.testsize), _BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])

    def reset(self):
        self.index = 0

    def load_data(self):
        if self.index >= self.size:
            raise StopIteration("test_dataset index out of range. Call reset() to iterate again.")

        image = Image.open(self.images[self.index]).convert("RGB")
        image = self.transform(image).unsqueeze(0)
        gt = Image.open(self.gts[self.index]).convert("L")
        name = self.names[self.index]
        self.index += 1
        return image, gt, name
