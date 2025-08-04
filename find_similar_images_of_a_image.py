import os
import shutil
import logging
from PIL import Image
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import ViT_B_16_Weights

from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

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
    # remove classification head
    if hasattr(model, 'heads'):
        model.heads = nn.Identity()
    elif hasattr(model, 'fc'):
        model.fc = nn.Identity()
    model.eval().to(device)
    return model

def extract_features(image_paths, model, transform, device):
    """Extract feature vectors for each image path list."""
    feats = []
    for p in tqdm(image_paths, desc="Extracting features"):
        img = Image.open(p).convert('RGB')
        inp = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            feat = model(inp)
        feats.append(feat.cpu().numpy().squeeze())
    return np.vstack(feats)

def find_top_k_similar(query_feat, dataset_feats, top_k=10):
    """Compute cosine similarity of single query_feat to all dataset_feats."""
    sims = cosine_similarity(query_feat[None, :], dataset_feats)[0]
    idxs = np.argsort(sims)[::-1][:top_k]
    return idxs, sims[idxs]

if __name__ == '__main__':
    # ====== Configuration ======
    # Folder containing the ‘database’ of images to search in
    INPUT_DIR      = r'\\192.168.3.249\d\Aftershoot\New folder\Client Data\part_16'
    # Folder containing the query images
    QUERY_DIR      = r'sample'
    # Number of similar images to copy per query
    TOP_K          = 2
    # Where to create per-query subfolders
    OUTPUT_PARENT  = 'top_matches_per_query'
    DEVICE         = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # ===========================

    # 1. Gather and featurize the full dataset once
    dataset_paths = get_image_paths(INPUT_DIR)
    if not dataset_paths:
        raise RuntimeError(f"No images found in dataset folder {INPUT_DIR}")
    model     = build_model(DEVICE)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    logging.info("Extracting features for dataset images...")
    dataset_feats = extract_features(dataset_paths, model, transform, DEVICE)

    # 2. Process each query image
    logging.info(f"Processing query images in {QUERY_DIR}")
    query_paths = get_image_paths(QUERY_DIR)
    if not query_paths:
        raise RuntimeError(f"No query images found in {QUERY_DIR}")

    os.makedirs(OUTPUT_PARENT, exist_ok=True)

    for qpath in tqdm(query_paths, desc="Queries"):
        qname = os.path.splitext(os.path.basename(qpath))[0]
        out_dir = os.path.join(OUTPUT_PARENT, qname)
        os.makedirs(out_dir, exist_ok=True)

        # a) extract feature for this query
        img = Image.open(qpath).convert('RGB')
        inp = transform(img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            qfeat = model(inp).cpu().numpy().squeeze()

        # b) find top-K similar
        idxs, sims = find_top_k_similar(qfeat, dataset_feats, top_k=TOP_K)

        # c) copy into its folder
        for rank, (i, score) in enumerate(zip(idxs, sims), start=1):
            src = dataset_paths[i]
            dst_name = f"{rank:02d}_{os.path.basename(src)}"
            dst = os.path.join(out_dir, dst_name)
            shutil.copy(src, dst)

    logging.info("Done. All query results are in “%s”.", OUTPUT_PARENT)
