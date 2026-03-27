# NuLite Codebase Guide for AI Agents

## Overview
**NuLite** is a lightweight, fast U-Net-like encoder-decoder model for nuclei instance segmentation and classification in histopathology images. It leverages FastViT encoders and processes both tile-level and whole-slide image (WSI) data.

## Architecture

### Core Components
- **Model**: [models/nulite.py](models/nulite.py) - U-Net encoder-decoder with FastViT backbone (supports `fastvit_t8`, `fastvit_t12`, `fastvit_s12`, etc.)
- **Encoders**: [models/encoders/fastvit.py](models/encoders/fastvit.py) - FastViT encoder implementations
- **Dataset**: [nuclei_detection/datasets/pannuke.py](nuclei_detection/datasets/pannuke.py) - PanNuke dataset loader with 3 folds
- **Trainer**: [nuclei_detection/training/nulite_trainer.py](nuclei_detection/training/nulite_trainer.py) - Training loop with multi-task loss computation

### Data Pipeline
1. **Preprocessing**: Extract patches (1024×1024) from WSI using [preprocessing/patch_extraction/main_extraction.py](preprocessing/patch_extraction/main_extraction.py)
2. **Training Data**: PanNuke dataset organized by folds (0, 1, 2); configured via YAML with train/val/test splits
3. **Inference**: WSI inference in [run_inference_wsi.py](run_inference_wsi.py) processes patches and outputs GeoJSON results
4. **Post-processing**: [nuclei_detection/utils/post_proc_nulite.py](nuclei_detection/utils/post_proc_nulite.py) converts raw predictions to instance masks

## Configuration System

All experiments use YAML configs (see [config_examples/training_example.yaml](config_examples/training_example.yaml)):

**Key Sections**:
- `data`: Dataset selection, path, fold splits, class counts (num_nuclei_classes=6, num_tissue_classes=19 for PanNuke)
- `model`: FastViT structure selection (e.g., `fastvit_t8`)
- `loss`: Multi-task losses per branch:
  - `nuclei_binary_map`: dice + FocalTverskyLoss
  - `hv_map`: mse + msge (horizontal-vertical distance maps)
  - `nuclei_type_map`: xentropy + dice + MCFocalTverskyLoss
  - `tissue_types`: cross-entropy
- `logging`: WandB integration (project, group, tags)
- `optimizer`: Optimizer selection and hyperparameters
- `scheduler`: Learning rate scheduler (e.g., CosineAnnealingLR)

**Config Loading Flow**: CLI parser ([base_ml/base_cli.py](base_ml/base_cli.py)) → YAML load → BaseExperiment merges with checkpoint config

## Critical Workflows

### Training
```bash
python train_nulite.py --config configs/training_example.yaml [--gpu 0] [--checkpoint path/to/model.pth]
```
- **Class**: [ExperimentNuLitePanNuke](nuclei_detection/experiments/experiment_nulite_pannuke.py) - orchestrates setup → training → patch inference
- **Key Methods**: `run_experiment()` creates output dir, logs config, then calls `NuLiteTrainer.train()`
- **Checkpointing**: Automatically resumes from `--checkpoint` flag; config merges with saved state
- **Metrics**: Panoptic Quality (PQ), Dice, Accuracy tracked per epoch; early stopping on validation

### WSI Inference
```bash
python run_inference_wsi.py process_wsi --model /path/to/model --wsi_path slide.svs --outdir_subdir results
```
- **Class**: [CellSegmentationInference](nuclei_detection/inference/nuclei_detection.py)
- **Output**: Generates `cell_detection/` folder with GeoJSON (QuPath-compatible) and segmentation masks
- **Large Patch Size**: Uses 1024×1024 patches with 64-pixel overlap for efficiency

### Patch Extraction from WSI
```bash
python preprocessing/patch_extraction/main_extraction.py --config preprocessing_example.yaml
```
- **Tissue Detection**: Pre-trained `tissue_detector.pt` filters background patches
- **Output Structure**: `patched_slide_path/{wsi_name}/patches/`, `tissue_masks/`, `metadata.json`

## Project-Specific Patterns

### Multi-Task Loss Composition
Loss calculation requires explicit branch names matching model outputs:
- Model outputs: `{nuclei_binary_map, hv_map, nuclei_type_map, tissue_types}`
- Trainer applies each loss in `loss_fn_dict[branch_name]` weighted by `weight` parameter
- See [NuLiteTrainer.train_step()](nuclei_detection/training/nulite_trainer.py#L200) for loss aggregation

### Instance Segmentation Pipeline
1. **Raw Output**: Binary nuclei map + HV (distance) maps + type logits
2. **Post-Processing**: [DetectionCellPostProcessor](models/nulite.py) converts to instance masks using:
   - Binarization of nuclei map
   - Watershed segmentation using HV maps (gradient-based separability)
   - Type assignment from logits
3. **Evaluation**: Panoptic Quality (PQ) = DQ × SQ (detection quality × segmentation quality)

### Data Augmentation
Uses Albumentations; configured in experiment class:
- Random flip, rotation, elastic deformation
- Applied per-batch during training; validation uses original patches

### Dataset Class Contract
Custom datasets must inherit [CellDataset](nuclei_detection/datasets/base_cell.py) and return tuple:
```python
(image: np.array, nuclei_map: np.array, hv_map: np.array, nuclei_type_map: np.array, tissue_type: int)
```

## External Dependencies & Integration

- **PyTorch + TorchVision**: Model training, data loading
- **Albumentations**: Image augmentation
- **OpenSlide** / **CuCIM**: WSI reading (cuCIM for GPU-accelerated patch extraction)
- **FastViT** (timm): Vision Transformer encoders via [timm](https://github.com/huggingface/pytorch-image-models)
- **Shapely**: Geometry operations for instance mask polygons
- **GeoJSON**: Standardized output format for integration with QuPath or other viewing software
- **WandB**: Experiment tracking (optional but configured in YAML)

## File Organization & Naming Conventions

- **Configs**: YAML files in `configs/` subfolder per dataset (PanNuke/)
- **Weights**: Model checkpoints stored as `.pth` files in experiment output directory
- **Logs**: Structured output: `log_dir/{timestamp}_{log_comment}/model_best.pth`, `config.yaml`, logs/
- **Constants**: Color definitions (30 nuclei types) in [configs/python/config.py](configs/python/config.py)

## Common Development Tasks

**Adding a new dataset**: 
1. Create dataset class in [nuclei_detection/datasets/](nuclei_detection/datasets/) inheriting `CellDataset`
2. Register in [dataset_coordinator.py](nuclei_detection/datasets/dataset_coordinator.py) `select_dataset()` function
3. Add fold structure to `configs/datasets/{DatasetName}/`

**Modifying model**: Edit [NuLite.__init__](models/nulite.py) FastViT variant selection or decoder layer counts

**Debugging training**: Check `run_conf` dict in [experiment_nulite_pannuke.py](nuclei_detection/experiments/experiment_nulite_pannuke.py#L70) for merged config; logs saved to `{log_dir}/logging.log`

## Key Gotchas

- **GPU Device**: Must match `gpu` in YAML; defaults to cuda:0
- **WSI Handling**: Gigapixel images require patience API setup; test with provided example in `wsi_example/`
- **Fold-Specific Configs**: PanNuke folds are mutually exclusive; train_folds + val_folds + test_folds must partition {0, 1, 2}
- **Checkpoint Resume**: `--checkpoint` must have compatible model architecture; config overwrites are merged, not replaced
