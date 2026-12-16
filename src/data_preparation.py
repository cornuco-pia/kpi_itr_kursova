import csv
from pathlib import Path

import albumentations as A
import numpy as np
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset

data = Path(__file__).parent.parent / "data" / "rellis"
frames_dir = data / "frames"
labels_dir = data / "labels"
groups_dir = data / "groups"
splits_dir = data / "splits"
ontology_file = data / "Rellis_3D_ontology" / "Rellis_3D_ontology" / "ontology.csv"
lists_dir = data / "Rellis_3D_image_split"

groups = ["фон", "гладка", "нерівна", "горбиста", "заборонена", "перешкода"]

class_to_group = {
    "void": 255,
    "sky": 0,
    "asphalt": 1, "concrete": 1,
    "dirt": 2, "grass": 2, "uphill": 2, "downhill": 2,
    "mud": 3, "rubble": 3,
    "water": 4, "puddle": 4,
    "tree": 5, "pole": 5, "vehicle": 5, "object": 5, "building": 5, "log": 5,
    "person": 5, "fence": 5, "bush": 5, "barrier": 5,
}

size = (480, 768)


def open_dataset():
    with open(ontology_file) as f:
        ids = {row["class_name"]: int(row["output_value"]) for row in csv.DictReader(f)}
    splits = {}
    for split in ["train", "val", "test"]:
        lines = (lists_dir / f"{split}.lst").read_text().splitlines()
        splits[split] = [line.split()[0].replace("pylon_camera_node/", "").replace(".jpg", ".png") for line in lines]
    return ids, splits


def make_lut(ids):
    lut = np.full(256, 255, dtype=np.uint8)
    for name, i in ids.items():
        lut[i] = class_to_group[name]
    return lut


def to_groups(mask, lut):
    return lut[mask]


def save_groups(splits, lut):
    for names in splits.values():
        for name in names:
            (groups_dir / name).parent.mkdir(parents=True, exist_ok=True)
            group_mask = to_groups(np.array(Image.open(labels_dir / name)), lut)
            Image.fromarray(group_mask).save(groups_dir / name)


def save_splits(splits):
    splits_dir.mkdir(exist_ok=True)
    for split, names in splits.items():
        (splits_dir / f"{split}.txt").write_text("\n".join(names))


def make_transforms():
    train_transform = A.Compose([
        A.RandomResizedCrop(size=size, scale=(0.5, 1.0)),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.5),
        A.Normalize(),
        ToTensorV2(),
    ])
    eval_transform = A.Compose([
        A.Resize(*size),
        A.Normalize(),
        ToTensorV2(),
    ])
    return train_transform, eval_transform


class RellisDataset(Dataset):
    def __init__(self, split, transform):
        self.names = (splits_dir / f"{split}.txt").read_text().split("\n")
        self.transform = transform

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        image = np.array(Image.open((frames_dir / name).with_suffix(".jpg")))
        mask = np.array(Image.open(groups_dir / name))
        out = self.transform(image=image, mask=mask)
        return out["image"], out["mask"].long()


def make_datasets(rebuild=False):
    if rebuild or not splits_dir.exists():
        ids, splits = open_dataset()
        lut = make_lut(ids)
        save_groups(splits, lut)
        save_splits(splits)
    train_transform, eval_transform = make_transforms()
    return (
        RellisDataset("train", train_transform),
        RellisDataset("val", eval_transform),
        RellisDataset("test", eval_transform),
    )
