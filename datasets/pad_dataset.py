from pathlib import Path
from typing import List

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from datasets.preprocessing import MetadataProcessor


class PADUFES20Dataset(Dataset):
    def __init__(self, csv_path: str, image_root: str, image_col: str, label_col: str, class_names: List[str], metadata_processor: MetadataProcessor, transform=None) -> None:
        self.df = pd.read_csv(csv_path)
        self.image_root = Path(image_root)
        self.image_col = image_col
        self.label_col = label_col
        self.class_names = class_names
        self.class_to_idx = {name: idx for idx, name in enumerate(class_names)}
        self.metadata_processor = metadata_processor
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image_path = self.image_root / str(row[self.image_col])
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label = row[self.label_col]
        if isinstance(label, str):
            label = self.class_to_idx[label]
        metadata = torch.tensor(self.metadata_processor.transform_row(row), dtype=torch.float32)
        return {"image": image, "metadata": metadata, "label": torch.tensor(label, dtype=torch.long), "image_path": str(image_path)}
