# Image Similarity Utilities

This repository contains two Python scripts that leverage a pretrained Vision Transformer (ViT) model to perform image similarity tasks:

- **`cluster_similar_images_into_groups.py`**: Extracts feature embeddings for a set of images and clusters them into groups using K-Means or DBSCAN clustering methods. :contentReference[oaicite:2]{index=2}  
- **`find_similar_images_of_a_image.py`**: Finds and copies the top-𝑘 most similar images from a dataset for each query image based on cosine similarity of ViT embeddings. :contentReference[oaicite:3]{index=3}  

## Features

- Pretrained ViT-B/16 model for robust feature extraction  
- Configurable clustering (K-Means or DBSCAN) with optional silhouette analysis  
- PCA-based dimensionality reduction for visualization  
- Fast cosine similarity search for query images  
- Automatic organization of output results into structured directories  

## Requirements

- Python 3.8 or higher  
- PyTorch  
- torchvision  
- scikit-learn  
- Pillow (PIL)  
- numpy  
- tqdm  
- matplotlib  

You can install the required packages via:

```bash
pip install torch torchvision scikit-learn pillow numpy tqdm matplotlib
```

## Usage

1. **Clustering Images into Groups**

   Edit the configuration section at the top of `cluster_similar_images_into_groups.py`:

   ```python
   # ====== Configuration ======
   INPUT_DIR = '/path/to/images'
   OUTPUT_CSV = 'clusters.csv'
   PLOT_PATH = 'cluster_plot.png'
   METHOD = 'kmeans'          # or 'dbscan'
   EPS = 0.5                  # for DBSCAN
   MIN_SAMPLES = 5            # for DBSCAN
   PCA_COMPONENTS = None      # int or None to disable
   K_MIN = 2                  # silhouette search lower bound
   K_MAX = 10                 # silhouette search upper bound
   DEFAULT_K = 5              # fallback clusters
   DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
   OUTPUT_DIR = 'clustered_images'
   # ===========================
   ```
   
   Run the script:
   ```bash
    python cluster_similar_images_into_groups.py
   ```
   - clusters.csv will list each image path and its assigned cluster label.
   - cluster_plot.png visualizes clusters in 2D after PCA reduction.
   - Images are copied into subfolders under clustered_images/cluster_<label>/.

   

2. **Finding Similar Images for Queries**

   Configure the paths and parameters at the top of `find_similar_images_of_a_image.py`:

   ```python
    # ====== Configuration ======
    INPUT_DIR     = '/path/to/dataset'
    QUERY_DIR     = '/path/to/query_images'
    TOP_K         = 5
    OUTPUT_PARENT = 'top_matches_per_query'
    DEVICE        = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # ===========================
   ```
   Run the script:
   ```bash
      python find_similar_images_of_a_image.py
   ```
   
   - A folder named top_matches_per_query/ will be created.
   - Each query image gets its own subdirectory containing the top-𝑘 similar matches.

   
   
