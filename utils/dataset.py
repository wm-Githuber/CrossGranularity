import json
import random
from dataclasses import asdict, dataclass
from os.path import join
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


@dataclass(frozen=True)
class SplitSample:
    name: str
    image_label: int
    has_pixel_label: bool


class MyDataset(Dataset):
    """
    Dataset layout follows the previous SFNet style:

    data_path/
        A/
        B/
        label/
        list/
            train.txt
            test.txt
    """

    def __init__(self, data_path, mode, samples=None, trainsize=256):
        self.data_path = Path(data_path)
        self.mode = mode
        self.trainsize = trainsize
        self.A = join(data_path, "A")
        self.B = join(data_path, "B")
        self.label = join(data_path, "label")
        if not Path(self.label).exists():
            self.label = join(data_path, "mask")

        if samples is None:
            items = self._read_images_list(data_path, mode)
            samples = []
            for item in items:
                image_label = item["image_label"]
                if image_label is None:
                    image_label = self._get_image_label(item["name"])
                samples.append(
                    {
                        "name": item["name"],
                        "image_label": image_label,
                        "has_pixel_label": self._mask_exists(item["name"]),
                    }
                )
        self.samples = samples

    def __getitem__(self, index):
        sample = self.samples[index]
        imgname = sample["name"]

        imageA = self._load_rgb(join(self.A, imgname))
        imageB = self._load_rgb(join(self.B, imgname))
        if self._mask_exists(imgname):
            mask = self._load_mask(join(self.label, imgname))
        else:
            mask = Image.fromarray(np.zeros((self.trainsize, self.trainsize), dtype=np.uint8))

        if self.mode == "train":
            imageA, imageB, mask = self._augment(imageA, imageB, mask)

        imageA = self._image_to_tensor(imageA)
        imageB = self._image_to_tensor(imageB)
        mask = self._mask_to_tensor(mask)

        return {
            "a": imageA,
            "b": imageB,
            "mask": mask,
            "image_label": torch.tensor(float(sample["image_label"]), dtype=torch.float32),
            "has_pixel_label": torch.tensor(bool(sample["has_pixel_label"]), dtype=torch.bool),
            "name": imgname,
        }

    def __len__(self):
        return len(self.samples)

    def _read_images_list(self, data_path, mode):
        list_file = join(data_path, "list", mode + ".txt")
        with open(list_file, "r", encoding="utf-8") as f:
            return [_parse_list_line(line) for line in f.readlines() if line.strip()]

    def _get_image_label(self, imgname):
        if not self._mask_exists(imgname):
            raise FileNotFoundError(
                "Image-level label is required in list file when mask is missing: {}".format(imgname)
            )
        mask = self._load_mask(join(self.label, imgname))
        return int(np.asarray(mask).max() > 0)

    def _mask_exists(self, imgname):
        return Path(join(self.label, imgname)).exists()

    def _load_rgb(self, path):
        img = Image.open(path).convert("RGB")
        img = img.resize((self.trainsize, self.trainsize), Image.BILINEAR)
        return img

    def _load_mask(self, path):
        mask = Image.open(path).convert("L")
        mask = mask.resize((self.trainsize, self.trainsize), Image.NEAREST)
        return mask

    def _augment(self, imageA, imageB, mask):
        if random.random() < 0.5:
            imageA = imageA.transpose(Image.FLIP_LEFT_RIGHT)
            imageB = imageB.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
        if random.random() < 0.5:
            imageA = imageA.transpose(Image.FLIP_TOP_BOTTOM)
            imageB = imageB.transpose(Image.FLIP_TOP_BOTTOM)
            mask = mask.transpose(Image.FLIP_TOP_BOTTOM)
        rotate_k = random.randint(0, 3)
        if rotate_k > 0:
            angle = 90 * rotate_k
            imageA = imageA.rotate(angle, resample=Image.BILINEAR)
            imageB = imageB.rotate(angle, resample=Image.BILINEAR)
            mask = mask.rotate(angle, resample=Image.NEAREST)
        return imageA, imageB, mask

    def _image_to_tensor(self, img):
        arr = np.asarray(img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1)
        return (tensor - IMAGENET_MEAN) / IMAGENET_STD

    def _mask_to_tensor(self, mask):
        arr = np.asarray(mask, dtype=np.float32)
        arr = (arr > 0).astype(np.float32)
        return torch.from_numpy(arr).unsqueeze(0)


def build_mixed_granularity_split(data_path, pixel_ratio=0.05, seed=2026):
    if not 0 < pixel_ratio <= 1:
        raise ValueError("pixel_ratio must be in (0, 1].")

    train_items = _read_list(data_path, "train")
    train_names = [item["name"] for item in train_items]
    rng = random.Random(seed)
    shuffled = train_names[:]
    rng.shuffle(shuffled)
    pixel_count = max(1, round(len(shuffled) * pixel_ratio))
    pixel_names = set(shuffled[:pixel_count])

    split = {
        "data_path": str(data_path),
        "pixel_ratio": pixel_ratio,
        "seed": seed,
        "train": [],
        "test": [],
    }

    for mode in ["train", "test"]:
        for item_data in _read_list(data_path, mode):
            name = item_data["name"]
            image_label = item_data["image_label"]
            mask_exists = _mask_exists(data_path, name)
            if image_label is None:
                image_label = _mask_has_change(data_path, name)
            item = SplitSample(
                name=name,
                image_label=image_label,
                has_pixel_label=mask_exists and (mode != "train" or name in pixel_names),
            )
            split[mode].append(asdict(item))
    return split


def save_split(split, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(split, f, ensure_ascii=False, indent=2)


def load_split(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _read_list(data_path, mode):
    list_file = Path(data_path) / "list" / f"{mode}.txt"
    with list_file.open("r", encoding="utf-8") as f:
        return [_parse_list_line(line) for line in f.readlines() if line.strip()]


def _parse_list_line(line):
    parts = line.strip().replace(",", " ").split()
    if len(parts) == 0:
        raise ValueError("Empty list line is not allowed.")
    name = parts[0]
    image_label = None
    if len(parts) >= 2:
        image_label = int(float(parts[1]))
    return {"name": name, "image_label": image_label}


def _mask_exists(data_path, name):
    label_dir = Path(data_path) / "label"
    if not label_dir.exists():
        label_dir = Path(data_path) / "mask"
    return (label_dir / name).exists()


def _mask_has_change(data_path, name):
    if not _mask_exists(data_path, name):
        raise FileNotFoundError(
            "Mask is missing and image-level label was not provided in list file: {}".format(name)
        )
    label_dir = Path(data_path) / "label"
    if not label_dir.exists():
        label_dir = Path(data_path) / "mask"
    mask = Image.open(label_dir / name).convert("L")
    return int(np.asarray(mask).max() > 0)
