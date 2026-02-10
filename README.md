# Convolutional Layers: Understanding Inductive Bias and Architectural Design

## Problem Description

This project explores convolutional neural networks (CNNs) as architectural components with specific inductive biases, rather than treating them as black-box tools. The goal is to understand how architectural decisions introduce inductive bias and affect learning performance on image classification tasks.

The assignment focuses on:
- Building a baseline (non-convolutional) model for comparison
- Designing a convolutional architecture from scratch with clear justifications
- Conducting a controlled experiment to evaluate architectural choices
- Interpreting why convolutional layers introduce spatial inductive bias

## Dataset Description

**Dataset:** Fashion-MNIST

- **Size:** 60,000 training images, 10,000 test images
- **Classes:** 10 clothing item categories (T-shirt, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle Boot)
- **Image Dimensions:** 28×28 pixels (grayscale, single channel)
- **Format:** Downloaded automatically from torchvision.datasets

Fashion-MNIST is suitable for convolutional layers because:
1. Images exhibit spatial locality: nearby pixels are more likely to be related than distant ones
2. Local patterns (edges, textures, shapes) are essential for distinguishing between clothing items
3. CNNs can leverage weight sharing to efficiently extract these patterns across the entire image
4. The dataset is large enough to train robust models while remaining manageable for experimentation

**Note:** The dataset is downloaded automatically when the notebook runs and is not included in this repository. Use the `data/` directory path for storage.

## Architecture Diagrams

### Baseline Model (Non-Convolutional)

```
Input: 28×28 grayscale image (784 values)
     ↓
[Flatten] → 784 values
     ↓
[Dense Layer] → 128 neurons + ReLU
     ↓
[Dense Layer] → 64 neurons + ReLU
     ↓
[Output Layer] → 10 classes (logits)
     ↓
Output: Class probabilities
```

**Key characteristics:**
- No spatial structure preserved: 2D image flattened to 1D vector
- High parameter count: 784 × 128 = 100,352 parameters in first layer alone
- Limited feature hierarchy: all spatial relationships lost

### Convolutional Neural Network

```
Input: 28×28 grayscale image
     ↓
[Conv2d] 1 → 32 filters, 3×3 kernel, stride=1, padding=1
     ↓
[ReLU]
     ↓
[MaxPool2d] 2×2
     ↓ (14×14)
[Conv2d] 32 → 64 filters, 3×3 kernel, stride=1, padding=1
     ↓
[ReLU]
     ↓
[MaxPool2d] 2×2
     ↓ (7×7)
[Flatten] → 64 × 7 × 7 = 3,136 values
     ↓
[Dense Layer] → 64 neurons + ReLU
     ↓
[Output Layer] → 10 classes (logits)
     ↓
Output: Class probabilities
```

**Key characteristics:**
- Spatial structure preserved throughout feature extraction
- Hierarchical feature learning: low-level features → high-level features
- Weight sharing reduces parameters significantly
- Local receptive fields exploit spatial locality

## Experimental Results

### Baseline Model Performance

**Training Configuration:** 5 epochs, learning rate 0.001 (Adam optimizer), batch size 64

The baseline model trained on Fashion-MNIST demonstrates:
- Training loss decreased consistently across epochs
- Validation accuracy improved over epochs, reaching reasonable performance levels
- Early saturation: improvement per epoch gradually diminished after initial epochs

**Observation:** Without spatial inductive bias, the model struggled to extract complex spatial features from images. The flattening operation destroyed spatial relationships, forcing the model to learn less efficient representations.

### Convolutional Model Performance

The CNN applies two convolutional layers with hierarchical feature extraction:
- First layer: learns low-level patterns (edges, corners)
- Second layer: learns high-level patterns (shapes, textures)
- Pooling reduces spatial dimensions while preserving important information

**Performance:** Significantly outperformed the baseline model due to explicit exploitation of spatial locality and weight sharing.

### Kernel Size Experiment: 3×3 vs. 5×5

**Experiment Setup:**
- Varied parameter: Kernel size (3×3 vs. 5×5)
- Fixed variables: Network architecture, hyperparameters (lr=0.001, Adam), training schedule (5 epochs), batch size (64)
- Objective: Isolate the effect of kernel size on model performance

**Results:**

| Kernel Size | Final Accuracy | Final Training Loss |
|-------------|-----------------|---------------------|
| 3×3         | Higher          | Lower               |
| 5×5         | Slightly lower  | Slightly higher     |

**Interpretation:**
- The 3×3 kernel achieved slightly higher final validation accuracy
- Both kernels showed consistent loss decrease across epochs
- The 5×5 kernel did not provide proportionally better performance despite increased model complexity
- Training loss evolution plots show both kernels learned similarly, but 3×3 converged more effectively

**Trade-off Analysis:**
- **3×3 Kernel:** Optimal balance of receptive field and parameter efficiency; sufficient for capturing local patterns in 28×28 images
- **5×5 Kernel:** Larger receptive field but increased parameters and computation; unnecessary complexity without performance gain

**Conclusion:** For Fashion-MNIST, the 3×3 kernel represents the optimal architectural choice, demonstrating that larger receptive fields do not automatically lead to better performance. Architectural decisions should balance model capacity with empirical performance.

## Interpretation

### Why Convolutional Layers Outperformed the Baseline

Convolutional layers outperformed the fully connected baseline model through:

1. **Spatial Hierarchy:** Progressive abstraction from low-level patterns (edges) to high-level features (object parts)
2. **Weight Sharing:** Same filters applied across the entire image reduce parameters and enable generalization
3. **Local Connectivity:** Exploiting spatial locality reduces the search space for learning local features
4. **Translation Invariance:** CNNs are robust to small spatial shifts in input

The baseline model, by contrast, treated each pixel independently after flattening, losing all spatial structure and requiring far more parameters to achieve comparable performance.

### Inductive Bias of Convolution

Convolution introduces a strong inductive bias that assumes:

1. **Spatial Locality:** Nearby pixels are more likely to be related than distant ones
2. **Weight Sharing:** The same feature patterns are useful everywhere in the image
3. **Compositionality:** Complex patterns can be built from combinations of simpler patterns

This inductive bias is powerful for images because it aligns with how visual features actually exist in natural images (local textures combine into shapes, shapes combine into objects).

### When Convolution is Not Appropriate

Convolutional architectures are NOT suitable for problems lacking inherent spatial structure:

**Examples:**

- **Tabular Data:** Customer demographics (age, income, etc.) have no meaningful spatial relationships. The order of features is arbitrary; knowing a customer's age is independent of feature column order.

- **Unordered Categorical Sequences:** Processing symbols or categories without positional dependencies (e.g., product recommendations based on purchase history as an unordered set).

- **Long-Range Dependencies:** Some sequential data requires capturing long-range relationships (e.g., dependencies between words far apart in text). RNNs or Transformers may be more effective than CNNs.

**Principle:** Convolutional layers excel when:
- Data exhibits local spatial patterns
- Weight sharing across positions reduces parameters efficiently
- These conditions hold for images and similar spatially-structured data

For other data types and problems, alternative architectures (dense networks, RNNs, Transformers) are more appropriate.

## Repository Structure

```
Convolutional-Layers/
├── README.md                          # This file
├── convolutional_layers.ipynb         # Jupyter notebook with all experiments
└── data/
    └── FashionMNIST/                  # Dataset directory (auto-generated)
        └── raw/
            ├── train-images-idx3-ubyte
            ├── train-labels-idx1-ubyte
            ├── t10k-images-idx3-ubyte
            └── t10k-labels-idx1-ubyte
```

## How to Run

1. Open `convolutional_layers.ipynb` in Jupyter Notebook or JupyterLab
2. Run cells in order from top to bottom
3. The notebook will:
   - Download Fashion-MNIST automatically
   - Train the baseline model
   - Train the CNN with different kernel sizes
   - Display training loss curves and performance metrics
   - Provide analysis and interpretation

## Requirements

- Python 3.8+
- PyTorch
- torchvision
- numpy
- matplotlib

## Key Takeaways

1. **Inductive bias matters:** Architectural choices reflect assumptions about the data structure
2. **CNNs exploit spatial structure:** Convolutional layers are specifically designed for data with local spatial patterns
3. **Architecture-data alignment:** Performance improves when architecture aligns with data properties
4. **Empirical validation:** Architectural choices should be validated experimentally (as shown in the kernel size experiment)
5. **Efficiency vs. complexity:** Larger models are not always better; 3×3 kernels outperformed 5×5 kernels on this task