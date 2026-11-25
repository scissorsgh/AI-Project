"""Read and validate fixed clean/occluded/mask examples for board inpainting."""
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class BoardPairs(Dataset):
    def __init__(self, root, split, kind=None):
        self.root = Path(root)
        with (self.root/"samples.csv").open(encoding="utf-8", newline="") as handle:
            self.rows = [row for row in csv.DictReader(handle) if row["split"] == split and (not kind or row["kind"] == kind)]
        if not self.rows:
            raise ValueError(f"No {split} board pairs found for {kind or 'all sources'}")

    def __len__(self):
        return len(self.rows)

    def arrays(self, index):
        row = self.rows[index]
        def pixels(category, mode):
            with Image.open(self.root/row["split"]/category/(row["id"]+".png")) as im:
                return np.array(im.convert(mode))
        return pixels("input","RGB"), pixels("clean","RGB"), pixels("mask","L")

    def __getitem__(self, index):
        input_rgb, clean, mask = self.arrays(index)
        image = torch.from_numpy(input_rgb.transpose(2,0,1)).float()/255
        hole = torch.from_numpy((mask > 0)[None]).float()
        target = torch.from_numpy(clean.transpose(2,0,1)).float()/255
        return torch.cat((image,hole),dim=0), target, hole


def audit(root):
    groups, ids, digests, report = {}, set(), {}, {}
    for split in ("train","val","test"):
        ds = BoardPairs(root,split)
        report[split] = {}
        for index, row in enumerate(ds.rows):
            if row["id"] in ids:
                raise ValueError(f"Repeated ID {row['id']}")
            ids.add(row["id"])
            for group in row["source_ids"].split("|"):
                if not group or groups.setdefault(group, split) != split:
                    raise ValueError(f"Source split overlap: {group}")
            masked, clean, mask = ds.arrays(index)
            if clean.shape != masked.shape or mask.shape != clean.shape[:2] or not np.array_equal(np.unique(mask),[0,255]):
                raise ValueError(f"Invalid pair shapes or mask in {row['id']}")
            hole = mask > 0
            if not np.array_equal(masked[~hole],clean[~hole]) or not np.any(masked[hole] != clean[hole]):
                raise ValueError(f"Invalid occlusion in {row['id']}")
            digest = hashlib.sha256(clean.tobytes()).digest()
            if digests.setdefault(digest,split) != split:
                raise ValueError("Same clean target in multiple splits")
            kind = row["kind"]
            report[split][kind]=report[split].get(kind,0)+1
    return report


if __name__ == "__main__":
    import argparse
    import json
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    print(json.dumps(audit(p.parse_args().root),indent=2))
