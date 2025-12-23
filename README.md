# Multimodal Representation Learning for Continental-Scale Crop Mapping with Multi-Source Satellite Data
<img src="imgs/diagrams/diagrams_exp/map1.png" alt="Description" style="width:100%; max-width:800px; height:auto;">

## Artificial  Intelligence Systems MSc Thesis Project - University of Trento/University of Iceland, 2025
> **Note:** This repository contains the core implementation from my MSc thesis research conducted in Iceland on the Jülich Supercomputing Centre (JSC) HPC infrastructure. It serves as a code portfolio and documentation of the methodology.


## Overview
<img src="imgs/diagrams/diagrams_exp/scheme1.png" alt="Description" style="width:100%; max-width:800px; height:auto;">

This project addresses continental-scale crop type classification using multi-source satellite data. A custom Transformer-based architecture is developed to leverage temporal patterns from Sentinel-2, Sentinel-1, and Landsat-8 imagery across 137,000 samples from 27 European countries. Multiple fusion strategies (early, middle, late) are explored for combining modalities. PRESTO foundation model is adapted for efficient transfer learning from global pre-training. A super resolution strategy to upsample Landsat-8 data to Sentinel-2 resolution is also investigated.


## Repository Contents
- `src/rs_transformer.py` - Custom Transformer architecture implementation with Temporal Attention Block
- `src/fusion.py` - Multi-modal fusion strategies (early, middle, late)
- `src/presto_adapt.py` - PRESTO foundation model adaptation
- `src/utils/` - Data processing, model utilities, and post-processing
- `src/srb.py` - Super Resolution Block implementation (upsampling L8 to S2 inside the model)
- `src/sr_only.py` - Standalone offline Super Resolution (L8 to S2)
- `extra/attention_map.ipynb` - Attention map visualization notebook
- `imgs/` - Diagrams, confusion matrices, and attention maps

See details below for more information.


# Details

## Dataset
- **Sources:** LUCAS (Land Use/Cover Area frame Survey) in-situ data and Satellite imagery (Sentinel-2, Sentinel-1, Landsat-8)
- **Content:** ~137'000 samples (2018 and 2022 campaigns), 27 countries across Europe
- **Classes:** 16 crop classes (Wheat, Rye, Barley, Oats, Maize, Rice, Potatoes, Sugar beet, Sunflower, Rape and turnip, Soya, Cotton, Dry pulses and vegetables, Fodder crops, Fruit trees, Permanent industrial crops)


<img src="imgs/diagrams/diagrams_exp/dataset1.png" alt="Description" style="width:100%; max-width:800px; height:auto;">

<img src="imgs/diagrams/diagrams_exp/data_pip1.png" alt="Description" style="width:100%; max-width:800px; height:auto;">


## Model Architecture  
Custom Transformer-based architecture with core component the Temporal Attention Block, designed to capture growth patterns (peak vegetative periods, harvest times).  
Different encoding mechanism for patches or single pixels: Patch Encoder and Spectral Attention Block.


<img src="imgs/diagrams/diagrams_exp/model1.png" alt="Description" style="width:100%; max-width:800px; height:auto;">

<img src="imgs/diagrams/diagrams_exp/temp_att1.png" alt="Description" style="width:100%; max-width:800px; height:auto;">



## Fusion Strategies
Three fusion strategies tried to combine the three modalities (Sentinel-2, Sentinel-1, Landsat-8):
- Early Fusion: concatenation of all modalities at input level
- Middle Fusion: independent processing of each modality, concatenation at feature level
- Late Fusion: independent processing of each modality, concatenation at decision level

Best results obtained with Late Fusion, followed by Middle Fusion. S1 provides complementary information when fused with optical data.


<img src="imgs/diagrams/diagrams_exp/fusion1.png" alt="Description" style="width:100%; max-width:800px; height:auto;">


## PRESTO Foundation Model
Adaptation of the PRESTO Foundation Model (Nasa Harvest) for our crop mapping task.
Advantages of PRESTO:
- Pre-trained globally (better generalization)
- Incorporates satellite data (S2 and S1) and geographical data (location, elevation, precipitation)
- Robust to missing data
- 10x smaller model size (400k parameters vs 4.5M parameters of late fusion)

<img src="imgs/diagrams/diagrams_exp/presto2.png" alt="Description" style="width:100%; max-width:800px; height:auto;">


## Results
- For single modality, Sentinel-2 performs best, followed by Landsat-8 and Sentinel-1.
- Late Fusion outperforms other fusion strategies. All fusion strategies outperform single modalities.
- PRESTO comes close to the late fusion performance, while being much smaller and more efficient.

<img src="imgs/diagrams/diagrams_exp/results0.png" alt="Description" style="width:100%; max-width:800px; height:auto;">

<img src="imgs/diagrams/diagrams_exp/results1.png" alt="Description" style="width:100%; max-width:800px; height:auto;">

<img src="imgs/diagrams/diagrams_exp/map1.png" alt="Description" style="width:100%; max-width:800px; height:auto;">


<!--
| Model | F1-Score | Accuracy | Parameters |
|-------|----------|----------|------------|
| Late Fusion | 0.74 | 0.75 | 4.5M |
| Middle Fusion | 0.72 | 0.73 | 1.8M |
| PRESTO | 0.73 | 0.74 | 402K |
| S2 Only | 0.70 |0.71 | 1.5M |
-->