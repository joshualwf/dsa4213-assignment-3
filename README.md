# DSA4213 Assignment 3: Fine-tuning Pretrained Transformers

This repository contains the implementation of Assignment 3 for DSA4213, exploring fine-tuning strategies for pretrained Transformer models on sentiment classification tasks.

## Project Overview

This project implements and compares two fine-tuning strategies for adapting pretrained Transformers to sentiment analysis:

1. **Full Fine-tuning**: Updates all model parameters
2. **LoRA (Low-Rank Adaptation)**: Parameter-efficient fine-tuning that updates only a small set of adapter parameters

**Key Results**:

- LoRA achieves comparable performance (within 0.5%) to full fine-tuning
- 99.56% reduction in trainable parameters with LoRA
- 226× better parameter efficiency with LoRA

## Dataset

**IMDb Movie Reviews Dataset**

- Binary sentiment classification (positive/negative)
- 50,000 total reviews (25,000 per class)
- Automatically downloaded via HuggingFace Datasets

For efficiency, the notebook uses a subset:

- Training: 5,000 reviews
- Testing: 1,000 reviews

To use the full dataset, comment out the subset selection in the notebook.

## Model

**DistilBERT** (distilbert-base-uncased)

- 6-layer Transformer encoder
- 66M parameters
- Distilled version of BERT (40% smaller, 60% faster)
- Automatically downloaded via HuggingFace Transformers

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- (Optional) CUDA-enabled GPU for faster training

### Setup Instructions

1. **Clone the repository**:

```bash
git clone <repository-url>
cd dsa4213-assignment-3
```

2. **Create a virtual environment** (recommended):

```bash
# On macOS/Linux
python3 -m venv venv
source venv/bin/activate

# On Windows
python -m venv venv
venv\Scripts\activate
```

3. **Install dependencies**:

```bash
pip install -r requirements.txt
```

If `requirements.txt` is not present, install packages manually:

```bash
pip install torch transformers datasets scikit-learn peft accelerate matplotlib seaborn numpy pandas jupyter
```

## Usage

### Running the Notebook

1. **Start Jupyter Notebook**:

```bash
jupyter notebook
```

2. **Open `main.ipynb`** in your browser

3. **Run all cells sequentially** (Cell → Run All)

The notebook will:

- Download the IMDb dataset automatically
- Load the pretrained DistilBERT model
- Train both full fine-tuning and LoRA models
- Generate visualizations and comparison metrics
- Save results to files

### Expected Runtime

On a modern laptop (CPU):

- Full fine-tuning: ~15-30 minutes (for subset)
- LoRA: ~10-20 minutes (for subset)

With GPU (recommended):

- Full fine-tuning: ~3-5 minutes
- LoRA: ~2-4 minutes

### Using Google Colab (Recommended for GPU Access)

1. Upload `main.ipynb` to Google Colab
2. Enable GPU: Runtime → Change runtime type → Hardware accelerator → GPU
3. Run all cells

The first cell will install all required packages.

## Key Features

### Implementation Highlights

1. **Two Fine-tuning Strategies**:

   - Full fine-tuning with all parameters trainable
   - LoRA with low-rank adaptation (rank=8)

2. **Comprehensive Evaluation**:

   - Accuracy, F1 score, precision, recall
   - Confusion matrices
   - Error analysis with misclassified examples
   - Parameter efficiency comparison

3. **Visualizations**:

   - Label distribution
   - Performance metrics comparison
   - Training time comparison
   - Parameter efficiency analysis
   - Confusion matrices

4. **Inference Demo**:
   - Test both models on custom movie reviews
   - Confidence scores for predictions

### Code Organization

The notebook is structured into 10 main sections:

1. Setup and Installation
2. Dataset Loading and Exploration
3. Data Preprocessing and Tokenization
4. Evaluation Metrics Setup
5. Strategy 1: Full Fine-tuning
6. Strategy 2: LoRA
7. Comparison and Analysis
8. Detailed Error Analysis
9. Inference Demo
10. Summary and Key Findings

## Hyperparameters

### Full Fine-tuning

- Learning rate: 2e-5
- Batch size: 8
- Epochs: 3
- Weight decay: 0.01
- Early stopping patience: 2

### LoRA

- Learning rate: 3e-4
- Batch size: 8
- Epochs: 3
- Weight decay: 0.01
- LoRA rank: 8
- LoRA alpha: 16
- LoRA dropout: 0.1
- Target modules: q_lin, v_lin

## Results Summary

### Performance Metrics

| Metric           | Full Fine-tuning | LoRA  | Difference |
| ---------------- | ---------------- | ----- | ---------- |
| Accuracy         | ~0.91            | ~0.91 | < 0.5%     |
| F1 Score         | ~0.91            | ~0.91 | < 0.5%     |
| Trainable Params | 66.9M            | 294K  | 99.56% ↓   |

_Note: Actual values may vary slightly due to random initialization_

### Key Findings

1. **Comparable Performance**: LoRA matches full fine-tuning performance
2. **Massive Efficiency**: 99.56% reduction in trainable parameters
3. **Parameter Efficiency**: LoRA is 226× more efficient (F1 per million parameters)
4. **Memory Savings**: Significantly lower memory requirements with LoRA
5. **Practical Benefits**: LoRA adapters are small (~1-2 MB) and easily swappable

## Troubleshooting

### Common Issues

**1. Out of Memory Error**:

- Reduce batch size in training arguments
- Use CPU instead of GPU (will be slower)
- Use a smaller subset of the dataset

**2. Model Download Fails**:

- Check internet connection
- HuggingFace servers might be down (retry later)
- Use a VPN if behind a firewall

**3. Package Installation Issues**:

```bash
# Try upgrading pip first
pip install --upgrade pip

# Install packages one by one
pip install torch
pip install transformers
pip install datasets
# ... etc
```

**4. Jupyter Kernel Issues**:

```bash
# Ensure jupyter is installed in the same environment
pip install jupyter ipykernel
python -m ipykernel install --user --name=venv
```

## Dependencies

Main packages used:

- `torch`: PyTorch deep learning framework
- `transformers`: HuggingFace Transformers library
- `datasets`: HuggingFace Datasets library
- `peft`: Parameter-Efficient Fine-Tuning library (for LoRA)
- `scikit-learn`: Evaluation metrics
- `matplotlib`, `seaborn`: Visualization
- `numpy`, `pandas`: Data manipulation
