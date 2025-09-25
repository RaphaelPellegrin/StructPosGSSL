# StructPosGSSL: Graph Self-Supervised Learning with Learnable Structural and Positional Encodings

## Overview

StructPosGSSL is a Python3 implementation of a graph self-supervised learning framework that combines **learnable structural and positional encodings** with **dual-branch contrastive learning**. The framework implements a generalized k-hop message-passing GNN (GenHopNet) for both graph classification and graph regression tasks.

### Key Innovation

The core innovation lies in the **dual-branch architecture** that separately learns:
- **Structural features** (`model_1`): Captures graph topology and connectivity patterns
- **Positional features** (`model_2`): Captures positional relationships and spatial information

These features are then combined through contrastive learning to create rich graph representations.

## Architecture

### Dual-Branch Contrastive Learning Framework

```
Input Graph → Data Augmentation → Dual Processing
                    ↓
    ┌─────────────────────┬─────────────────────┐
    │   Structural Branch │   Positional Branch │
    │      (model_1)      │      (model_2)      │
    └─────────────────────┴─────────────────────┘
                    ↓
            Feature Concatenation
                    ↓
            Contrastive Learning
                    ↓
            Graph Embeddings
```

### Core Components

1. **GNN Backbone**: Generalized k-hop message-passing architecture with:
   - Configurable number of layers
   - Jumping Knowledge (JK) connections (last, concat, max, sum)
   - Virtual node support
   - Residual connections
   - Batch/layer normalization

2. **Contrastive Learning Modes**:
   - **L2L (Local-to-Local)**: Node-level contrastive learning
   - **G2G (Global-to-Global)**: Graph-level contrastive learning  
   - **G2L (Global-to-Local)**: Cross-level contrastive learning

3. **Data Augmentation**: Graph transformations for creating positive pairs in contrastive learning

## Supported Datasets

The framework supports three categories of datasets:

### 1. TU Benchmark Datasets (`TU_datasets/`)
- **MUTAG**: Mutagenicity prediction (188 graphs)
- **PROTEINS**: Protein classification (1,113 graphs) 
- **PTC_MR**: Carcinogenicity prediction (344 graphs)
- **IMDBBINARY**: Movie collaboration networks (1,000 graphs)
- **COLLAB**: Scientific collaboration networks (5,000 graphs)

### 2. Open Graph Benchmark (`OGB_datasets/`)
- **OGB Graph Property Prediction**: Large-scale molecular property prediction
- Supports multiple molecular datasets with standardized splits

### 3. Synthetic Datasets (`Synethetic_datasets/`)
- **CSL (Circular Skip Links)**: Synthetic graphs for testing expressive power
- **SR25**: Strongly regular graphs
- **Custom Graph Properties**: Generated graphs with controllable properties

## Evaluation Metrics

The framework tracks multiple metrics depending on the task:

### Classification Tasks
- **Accuracy**: Standard classification accuracy
- **ROC-AUC**: Area under the ROC curve for binary classification
- **Average Precision (AP)**: For imbalanced datasets

### Regression Tasks  
- **RMSE**: Root Mean Square Error
- **MAE**: Mean Absolute Error

### Evaluation Protocol
- **K-fold cross-validation** (typically 10-fold) for TU datasets
- **Standard train/val/test splits** for OGB datasets
- **Linear probing**: Train linear classifier on frozen embeddings
- **Grid search** for hyperparameter optimization

## Experimental Setup

### Self-Supervised Pre-training
1. **Data Augmentation**: Apply graph transformations to create augmented views
2. **Dual-Branch Encoding**: Process through structural and positional branches
3. **Contrastive Loss**: Maximize agreement between positive pairs, minimize for negatives
4. **Feature Fusion**: Concatenate structural and positional embeddings

### Downstream Evaluation
1. **Embedding Extraction**: Use pre-trained encoder to generate graph embeddings
2. **Linear Classification**: Train linear classifier on embeddings
3. **Cross-validation**: Report average performance across folds

## How to Run

### Prerequisites
```bash
pip install torch>=2.1.2
pip install torch-geometric>=2.4.0
pip install ogb>=1.3.6
pip install networkx>=3.1
pip install numpy>=1.24.3
pip install scipy>=1.11.1
pip install scikit-learn>=1.3.0
pip install cython>=3.0.8
pip install jupyter matplotlib tqdm
```

### Running Experiments

#### 1. TU Dataset Experiments
```bash
cd TU_datasets/

# Run specific dataset experiments
jupyter notebook k_fold_cross_validation_linear_classifier_mutag.ipynb
jupyter notebook k_fold_cross_validation_linear_classifier_proteins.ipynb
jupyter notebook k_fold_cross_validation_linear_classifier_ptc.ipynb
jupyter notebook k_fold_cross_validation_linear_classifier_imdbb.ipynb
jupyter notebook k_fold_cross_validation_linear_classifier_collab.ipynb
```

#### 2. OGB Dataset Experiments  
```bash
cd OGB_datasets/
jupyter notebook ogb_dataset_linear_classification_ogbg.ipynb
```

#### 3. Synthetic Dataset Experiments
```bash
cd Synethetic_datasets/
jupyter notebook csl_dataset_linear_classifier.ipynb
```

### Key Parameters

When running experiments, you can modify these parameters:

```python
# Dataset and model configuration
--dataset_name: Dataset to use (MUTAG, PROTEINS, etc.)
--hidden_size: Hidden dimension (default: 128)
--num_layer: Number of GNN layers (default: 3)

# Training configuration  
--batch_size: Batch size (default: 32-256)
--num_epochs: Training epochs (default: 100)
--lr: Learning rate (default: 0.001)
--l2_wd: L2 weight decay (default: 3e-4)
--drop_prob: Dropout probability (default: 0.5)

# Experimental setup
--seed: Random seed (default: 2)
--save_dir: Directory for saving results (default: ./save)
```

### Output Structure
```
save/[DATASET_NAME]/
├── model_checkpoints/
├── embeddings/
├── results.json
└── logs/
```

## Variants

The `Variants/` directory contains alternative implementations and ablation studies:
- Different augmentation strategies
- Alternative contrastive learning objectives
- Modified architectures

## Research Context

This implementation supports the paper:
> **Graph Self-Supervised Learning with Learnable Structural and Positional Encodings**  
> Wijesinghe, Asiri, Zhu, Hao, and Koniusz, Piotr  
> The Web Conference (WWW), 2025

The framework demonstrates how combining structural and positional information through contrastive learning can improve graph representation learning across diverse graph types and tasks.



