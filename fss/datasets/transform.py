"""Paired image / segmentation-mask transforms used for training and evaluation."""
import random

import torchvision as tv
import torchvision.transforms.functional as F
from torchvision.transforms.functional import InterpolationMode


class Compose:
    # Composes segtransforms: segtransform.Compose([segtransform.RandScale([0.5, 2.0]), segtransform.ToTensor()])
    def __init__(self, segtransform):
        self.segtransform = segtransform

    def __call__(self, image, label):
        for t in self.segtransform:
            image, label = t(image, label)
        return image, label

class Resize:
    def __init__(self,size):
        self.im_resize = tv.transforms.Resize(size)
        self.label_resize = tv.transforms.Resize(size,interpolation=InterpolationMode.NEAREST)

    def __call__(self, image, label):
        return self.im_resize(image), self.label_resize(label[None])[0]

class RandomHorizontalFlip(object):
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, image, label):
        if random.random() < self.p:
            image = F.hflip(image)
            label = F.hflip(label)
        return image, label


class ToTensor:
    def __init__(self) -> None:
        self.totensor = tv.transforms.ToTensor()
    def __call__(self, image, label):
        return self.totensor(image), label

class Normalize:
    # Normalize tensor with mean and standard deviation along channel: channel = (channel - mean) / std
    def __init__(self, mean, std=None):
        if std is None:
            assert len(mean) > 0
        else:
            assert len(mean) == len(std)
        self.mean = mean
        self.std = std

    def __call__(self, image, label):
        if self.std is None:
            for t, m in zip(image, self.mean):
                t.sub_(m)
        else:
            for t, m, s in zip(image, self.mean, self.std):
                t.sub_(m).div_(s)
        return image, label
