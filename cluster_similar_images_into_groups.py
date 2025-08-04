import os
from PIL import Image
import numpy as np
from tqdm import tqdm
import shutil

import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import ViT_B_16_Weights

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')


def get_image_paths(input_dir, extensions={'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}):
    """Recursively collect image file paths from a directory."""
    paths = []
    for root, _, files in os.walk(input_dir):
        for fname in files:
            if os.path.splitext(fname)[1].lower() in extensions:
                paths.append(os.path.join(root, fname))
    return sorted(paths)


def build_model(device):
    """Load pretrained Vision Transformer and strip classification head."""
    model = models.vit_b_16(weights=ViT_B_16_Weights.DEFAULT)
    if hasattr(model, 'heads'):
        model.heads = nn.Identity()
    elif hasattr(model, 'fc'):
        model.fc = nn.Identity()
    model.eval().to(device)
    return model


def extract_features(image_paths, model, transform, device):
    """Extract feature vectors for each image."""
    features = []
    for img_path in tqdm(image_paths, desc="Extracting features"):
        img = Image.open(img_path).convert('RGB')
        inp = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            feat = model(inp)
        features.append(feat.cpu().numpy().squeeze())
    return np.vstack(features)


def find_optimal_k(features, k_min=2, k_max=10):
    """
    Sweep k from k_min to k_max (but at most n_samples-1), compute silhouette score for each,
    and return the (k, score) with highest average silhouette.
    """
    n_samples = features.shape[0]
    if n_samples < 2:
        raise ValueError("Need at least 2 samples to form clusters.")

    max_k = min(k_max, n_samples - 1)
    if k_min > max_k:
        raise ValueError(f"k_min ({k_min}) must be <= min(k_max, n_samples-1) ({max_k})")

    scaler = StandardScaler()
    feats_scaled = scaler.fit_transform(features)

    best_k = None
    best_score = -1.0

    for k in range(k_min, max_k + 1):
        km = KMeans(n_clusters=k, random_state=42)
        labels = km.fit_predict(feats_scaled)
        n_labels = len(set(labels))
        if n_labels < 2:
            logging.info(f"Skipping k={k}: only {n_labels} cluster(s)")
            continue
        # silhouette_score requires n_labels <= n_samples-1
        score = silhouette_score(feats_scaled, labels)
        logging.info(f"k={k} -> silhouette={score:.4f}")
        if best_k is None or score > best_score:
            best_k, best_score = k, score

    if best_k is None:
        raise RuntimeError("No valid k found in the specified range.")

    logging.info(f"Selected k={best_k} with silhouette={best_score:.4f}")
    return best_k, best_score


def cluster_features(features, method='kmeans', n_clusters=5, eps=0.5,
                     min_samples=5, pca_components=None):
    """Scale (and optionally reduce) features, then cluster."""
    scaler = StandardScaler()
    feats_scaled = scaler.fit_transform(features)

    if pca_components:
        pca = PCA(n_components=pca_components)
        feats_scaled = pca.fit_transform(feats_scaled)

    if method == 'kmeans':
        clusterer = KMeans(n_clusters=n_clusters, random_state=42)
    elif method == 'dbscan':
        clusterer = DBSCAN(eps=eps, min_samples=min_samples)
    else:
        raise ValueError(f"Unsupported method: {method}")

    labels = clusterer.fit_predict(feats_scaled)
    return labels, feats_scaled


def plot_clusters(feats_2d, labels, output_path):
    """Save a 2D scatter plot of clusters."""
    plt.figure(figsize=(8, 8))
    plt.scatter(feats_2d[:, 0], feats_2d[:, 1], c=labels, cmap='tab10', s=30)
    plt.title('Image Clusters')
    plt.savefig(output_path)
    plt.close()


def save_csv(image_paths, labels, csv_path):
    import csv
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image_path', 'cluster'])
        for path, label in zip(image_paths, labels):
            writer.writerow([path, label])


if __name__ == '__main__':
    # ====== Configuration ======
    INPUT_DIR = 'C:\\Users\\cyril\\Documents\\GitHub\\Infolks_python_dev\\Training Projects\\Project 53 - Product classification\\cyril'
    OUTPUT_CSV = 'clusters.csv'
    PLOT_PATH = 'cluster_plot.png'
    METHOD = 'kmeans'          # or 'dbscan'
    EPS = 0.5
    MIN_SAMPLES = 5
    PCA_COMPONENTS = None         # set to None to disable PCA before clustering
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    OUTPUT_DIR = 'clustered_images'
    # silhouette search range
    K_MIN = 2
    K_MAX = 25
    # default fallback if not using silhouette search
    DEFAULT_K = 5
    # ===========================

    image_paths = get_image_paths(INPUT_DIR)
    if not image_paths:
        raise RuntimeError(f"No images found in {INPUT_DIR}")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    model = build_model(DEVICE)
    feats = extract_features(image_paths, model, transform, DEVICE)

    if METHOD == 'kmeans':
        optimal_k, optimal_score = find_optimal_k(feats, k_min=K_MIN, k_max=K_MAX)
        n_clusters = optimal_k
    else:
        n_clusters = DEFAULT_K

    labels, feats_scaled = cluster_features(
        feats, method=METHOD, n_clusters=n_clusters,
        eps=EPS, min_samples=MIN_SAMPLES, pca_components=PCA_COMPONENTS
    )

    save_csv(image_paths, labels, OUTPUT_CSV)
    logging.info(f"Clusters saved to {OUTPUT_CSV}")

    pca2 = PCA(n_components=2)
    feats_2d = pca2.fit_transform(feats_scaled)
    plot_clusters(feats_2d, labels, PLOT_PATH)
    logging.info(f"Plot saved to {PLOT_PATH}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for img_path, label in zip(image_paths, labels):
        folder = os.path.join(OUTPUT_DIR, f"cluster_{label}")
        os.makedirs(folder, exist_ok=True)
        shutil.copy(img_path, folder)
    logging.info(f"Images copied into {OUTPUT_DIR}/cluster_<label> folders.")
