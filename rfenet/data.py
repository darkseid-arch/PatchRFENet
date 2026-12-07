"""Image/mask datasets for RFENet with synchronized transforms.

Indexed masks use 0..K-1 and ignore_index. RGB masks require an explicit
data.palette list of {rgb:[r,g,b], id:class_id}; unknown colors are rejected.
"""
from pathlib import Path
import random
import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch.utils.data import Dataset


class AerialDataset(Dataset):
    def __init__(self, config, split):
        self.config, self.split = config, split
        c = config['data']
        self.root = Path(c['root']).expanduser().resolve()
        self.classes = int(config['model']['num_classes'])
        self.ignore = int(c.get('ignore_index', 255))
        self.training = split == 'train'
        size = c.get('crop_size', 512) if self.training else c.get('eval_size', [512, 512])
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        if len(self.size) != 2 or min(self.size) < 32:
            raise ValueError('crop_size/eval_size must contain positive dimensions >=32')
        image_root, mask_root = self.root/'images'/split, self.root/'masks'/split
        list_file = c.get('list_file')
        if isinstance(list_file, dict):
            list_file = list_file.get(split)
        elif list_file:
            if '{split}' not in list_file:
                raise ValueError('data.list_file must be a split mapping or contain {split}')
            list_file = list_file.format(split=split)
        if list_file:
            source = self.root/list_file
            names = [line.strip() for line in source.read_text(encoding='utf-8').splitlines() if line.strip()]
            self.images = [(self.root/name).resolve() for name in names]
            self.masks = []
            for image in self.images:
                rel = image.relative_to(self.root/'images')
                self.masks.append((self.root/'masks'/rel).with_suffix('.png'))
        else:
            self.images = sorted(p for p in image_root.rglob('*') if p.suffix.lower() in ('.png','.jpg','.jpeg','.bmp','.tif','.tiff'))
            self.masks = [(mask_root/p.relative_to(image_root)).with_suffix('.png') for p in self.images]
        if not self.images:
            raise FileNotFoundError(f'No {split} images under {image_root}')
        if len(set(self.images)) != len(self.images):
            raise ValueError('Duplicate image paths in split')
        for image, mask in zip(self.images, self.masks):
            if not image.is_file() or not mask.is_file():
                raise FileNotFoundError(f'Missing image/mask pair: {image}, {mask}')

    def __len__(self):
        return len(self.images)

    def decode(self, path):
        with Image.open(path) as image:
            labels = np.array(image)
        if labels.ndim == 3:
            palette = self.config['data'].get('palette')
            if not isinstance(palette, list) or not palette:
                raise ValueError('RGB labels need an explicit data.palette; indexed masks need palette: null')
            result = np.full(labels.shape[:2], -1, dtype=np.int64)
            for entry in palette:
                rgb, index = entry['rgb'], int(entry['id'])
                result[(labels[..., :3] == np.asarray(rgb)).all(-1)] = index
            if (result < 0).any():
                raise ValueError(f'Unknown mask color in {path}; include ignore colors in the palette')
            labels = result
        if labels.ndim != 2:
            raise ValueError('Masks must be indexed 2D or RGB arrays')
        labels = labels.astype(np.int64)
        valid = labels != self.ignore
        if ((labels[valid] < 0) | (labels[valid] >= self.classes)).any():
            raise ValueError(f'Class IDs outside 0..{self.classes-1} in {path}')
        return Image.fromarray(labels.astype(np.int32), mode='I')

    def __getitem__(self, index):
        with Image.open(self.images[index]) as source:
            image = source.convert('RGB')
        labels = self.decode(self.masks[index])
        if labels.size != image.size:
            raise ValueError('Image/mask dimensions differ')
        height, width = self.size
        if self.training:
            a, b = np.array(image), np.array(labels)
            ph, pw = max(0, height-b.shape[0]), max(0, width-b.shape[1])
            a = np.pad(a, ((0,ph),(0,pw),(0,0)))
            b = np.pad(b, ((0,ph),(0,pw)), constant_values=self.ignore)
            top, left = random.randint(0,b.shape[0]-height), random.randint(0,b.shape[1]-width)
            image = Image.fromarray(a[top:top+height,left:left+width])
            labels = Image.fromarray(b[top:top+height,left:left+width].astype(np.int32), mode='I')
            for axis in (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM):
                if random.random() < .5:
                    image, labels = image.transpose(axis), labels.transpose(axis)
            delta = float(self.config['data'].get('brightness', .2))
            image = ImageEnhance.Brightness(image).enhance(random.uniform(1-delta,1+delta))
        else:
            image = image.resize((width,height),Image.Resampling.BILINEAR)
            labels = labels.resize((width,height),Image.Resampling.NEAREST)
        x = np.asarray(image,dtype=np.float32)/255
        c = self.config['data']
        if c.get('normalize',True):
            x = (x-np.asarray(c.get('mean',[.485,.456,.406]),np.float32))/np.asarray(c.get('std',[.229,.224,.225]),np.float32)
        return torch.from_numpy(x.transpose(2,0,1).copy()), torch.from_numpy(np.array(labels,dtype=np.int64)), str(self.images[index])


def build_dataset(config, split='train'):
    return AerialDataset(config, split)
