# -*- coding: utf-8 -*-
# Prepare MoNuSeg Dataset By converting and resorting files
#
# @ Fabian Hörst, fabian.hoerst@uk-essen.de
# Institute for Artifical Intelligence in Medicine,
# University Medicine Essen

import inspect
import os
import sys

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)
parentdir = os.path.dirname(parentdir)
sys.path.insert(0, parentdir)

import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import argparse
from nuclei_detection.utils.metrics import remap_label

# PanNuke tissue type mapping (index -> name)
TISSUE_TYPES = [
    "Breast", "Colon", "Lung", "Kidney", "Prostate",
    "Bladder", "Ovarian", "Esophagus", "Pancreatic", "Cervix",
    "Adrenal_gland", "Bile-duct", "Skin", "HeadNeck", "Liver",
    "Stomach", "Testis", "Thyroid", "Uterus"
]

# PanNuke nuclei class names (channel index -> name)
NUCLEI_CLASSES = ["Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial"]


def process_fold(fold, input_path, output_path) -> None:
    fold_path = Path(input_path) / f"Fold {fold}"
    output_fold_path = Path(output_path) / f"Fold {fold}"
    output_fold_path.mkdir(exist_ok=True, parents=True)
    (output_fold_path / "images").mkdir(exist_ok=True, parents=True)
    (output_fold_path / "labels").mkdir(exist_ok=True, parents=True)

    print(f"Fold: {fold}")
    print("Loading large numpy files, this may take a while")
    images = np.load(fold_path / "images" / f"fold{fold}" / "images.npy")
    masks = np.load(fold_path / "masks" / f"fold{fold}" / "masks.npy")

    # Load types.npy for tissue type information
    types_npy_path = fold_path / "images" / f"fold{fold}" / "types.npy"
    if types_npy_path.exists():
        types_data = np.load(types_npy_path)
        print(f"Loaded types.npy with {len(types_data)} entries")
    else:
        types_data = None
        print("WARNING: types.npy not found, types.csv will not be generated!")

    # Prepare lists for CSV generation
    types_rows = []
    cell_count_rows = []

    print("Process images")
    for i in tqdm(range(len(images)), total=len(images)):
        outname = f"{fold}_{i}.png"
        out_img = images[i]
        im = Image.fromarray(out_img.astype(np.uint8))
        im.save(output_fold_path / "images" / outname)

    print("Process masks")
    for i in tqdm(range(len(images)), total=len(images)):
        outname = f"{fold}_{i}.npy"
        img_name = f"{fold}_{i}.png"

        # need to create instance map and type map with shape 256x256
        mask = masks[i]
        inst_map = np.zeros((256, 256))
        num_nuc = 0

        # Count cells per nuclei class for cell_count.csv
        cell_counts = {}
        for cls_name in NUCLEI_CLASSES:
            cell_counts[cls_name] = 0

        for j in range(5):
            # copy value from new array if value is not equal 0
            layer_res = remap_label(mask[:, :, j])
            inst_map = np.where(layer_res != 0, layer_res + num_nuc, inst_map)
            # Count unique instances (cells) in this layer
            cell_counts[NUCLEI_CLASSES[j]] = int(np.max(layer_res))
            num_nuc = num_nuc + np.max(layer_res)
        inst_map = remap_label(inst_map)

        type_map = np.zeros((256, 256)).astype(np.int32)
        for j in range(5):
            layer_res = ((j + 1) * np.clip(mask[:, :, j], 0, 1)).astype(np.int32)
            type_map = np.where(layer_res != 0, layer_res, type_map)

        outdict = {"inst_map": inst_map, "type_map": type_map}
        np.save(output_fold_path / "labels" / outname, outdict)

        # Collect cell count row
        cell_count_rows.append({"Image": img_name, **cell_counts})

        # Collect tissue type row
        if types_data is not None:
            tissue_name = str(types_data[i])
            types_rows.append({"img": img_name, "type": tissue_name})

    # Write types.csv
    if types_rows:
        types_df = pd.DataFrame(types_rows)
        types_df.to_csv(output_fold_path / "types.csv", index=False)
        print(f"Generated types.csv with {len(types_df)} entries")

    # Write cell_count.csv
    if cell_count_rows:
        cell_count_df = pd.DataFrame(cell_count_rows)
        cell_count_df.to_csv(output_fold_path / "cell_count.csv", index=False)
        print(f"Generated cell_count.csv with {len(cell_count_df)} entries")


parser = argparse.ArgumentParser(
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    description="Perform CellViT inference for given run-directory with model checkpoints and logs",
)
parser.add_argument(
    "--input_path",
    type=str,
    help="Input path of the original PanNuke dataset",
    required=True,
)
parser.add_argument(
    "--output_path",
    type=str,
    help="Output path to store the processed PanNuke dataset",
    required=True,
)

if __name__ == "__main__":
    opt = parser.parse_args()
    configuration = vars(opt)

    input_path = Path(configuration["input_path"])
    output_path = Path(configuration["output_path"])
    #input_path = '/work/oldWork/default-ubuntu-rinaldi2-work-pvc-215307e1-04be-4abb-8a29-26eb803ad2b3/cristian/data/Pannuke'
    #output_path = '/work/cristian/data/prepared_pannuke'
    for fold in [1, 2, 3]:
        process_fold(fold, input_path, output_path)
