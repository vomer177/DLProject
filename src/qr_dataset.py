"""Reusable PyTorch Dataset for FET312 DeepHub QR Code Classification.

Placed in a dedicated module so Windows DataLoader multiprocessing (spawn)
can pickle the Dataset cleanly with num_workers > 0.
"""

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


class QRCodeDataset(Dataset):
    """Loads QR code images from a split CSV as 3-channel RGB PIL images or fast uint8 tensors."""

    def __init__(
        self,
        csv_path: str | Path,
        project_root: str | Path = ".",
        transform: Optional[Callable] = None,
        pre_resize: Optional[int] = 224,
        df: Optional[pd.DataFrame] = None,
        return_uint8: bool = False,
        imagenet_crop_224: bool = False,
    ) -> None:
        self.project_root = Path(project_root)
        self.transform = transform
        self.pre_resize = pre_resize
        self.return_uint8 = return_uint8
        self.imagenet_crop_224 = imagenet_crop_224

        data = df.reset_index(drop=True) if df is not None else pd.read_csv(csv_path)
        self.filepaths: list[str] = data["filepath"].tolist()
        self.labels: list[int] = data["label"].astype(int).tolist()

    def __len__(self) -> int:
        return len(self.filepaths)

    @staticmethod
    def _resize_shorter_and_center_crop(img: Image.Image, resize_size: int = 256, crop_size: int = 224) -> Image.Image:
        """Exact PIL equivalent of ResNet18_Weights.IMAGENET1K_V1.transforms() Resize(256)+CenterCrop(224)."""
        w, h = img.size
        if w <= h:
            new_w = resize_size
            new_h = int(round(h * resize_size / w))
        else:
            new_h = resize_size
            new_w = int(round(w * resize_size / h))
        img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
        left = (new_w - crop_size) // 2
        top = (new_h - crop_size) // 2
        return img.crop((left, top, left + crop_size, top + crop_size))

    def __getitem__(self, idx: int):
        img_path = self.project_root / self.filepaths[idx]
        label = self.labels[idx]

        with Image.open(img_path) as img:
            if self.return_uint8:
                if self.imagenet_crop_224:
                    if img.mode in ("1", "L"):
                        im = self._resize_shorter_and_center_crop(img.convert("L"), 256, 224)
                        arr = np.array(im, dtype=np.uint8, copy=True)
                        return torch.from_numpy(arr).unsqueeze(0), label
                    else:
                        im = self._resize_shorter_and_center_crop(img.convert("RGB"), 256, 224)
                        arr = np.array(im, dtype=np.uint8, copy=True)
                        return torch.from_numpy(arr).permute(2, 0, 1).contiguous(), label

                size = self.pre_resize or 224
                if img.mode in ("1", "L"):
                    im = img.convert("L").resize((size, size), Image.Resampling.BILINEAR)
                    arr = np.array(im, dtype=np.uint8, copy=True)
                    return torch.from_numpy(arr).unsqueeze(0), label
                else:
                    im = img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
                    arr = np.array(im, dtype=np.uint8, copy=True)
                    return torch.from_numpy(arr).permute(2, 0, 1).contiguous(), label

            if self.pre_resize is not None:
                if img.mode in ("1", "L"):
                    img = img.convert("L").resize(
                        (self.pre_resize, self.pre_resize),
                        Image.Resampling.BILINEAR,
                    )
                    img = img.convert("RGB")
                else:
                    img = img.convert("RGB").resize(
                        (self.pre_resize, self.pre_resize),
                        Image.Resampling.BILINEAR,
                    )
            else:
                img = img.convert("RGB")

        if self.transform is not None:
            img = self.transform(img)

        return img, label
