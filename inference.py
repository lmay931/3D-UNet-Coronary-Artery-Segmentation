import os

# GPU SELECTION
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import sys
import numpy as np
import torch
import torch.nn as nn
import nibabel as nib
import torchio as tio
from torch.utils.data import DataLoader
import gc

# CONFIGURATION

USE_GEO = True  
MODEL_PATH = '/group/donut/metalearner/predictions_fullres/fusion_model_with_geo_patch128x128x64.pth'

# PATHS
FULL_RES_DIR = '/group/donut/final_folder/fullres_predictions/fold_0'
LOW_RES_DIR  = '/group/donut/final_folder/lowres_predictions/fold_0'
GEO_DIR      = '/group/donut/final_folder/geodesic_results'
IMAGES_DIR   = "/group/donut/metalearner/renamed_test_images"

OUTPUT_DIR = '/group/donut/final_folder/metamodel_predictions'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# PARAMETER
PATCH_SIZE = (128, 128, 64)
OVERLAP    = (16, 16, 16)
BATCH_SIZE = 1 
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"--- INFERENCE MODE (DUAL SAVE: NPZ + NII.GZ) ---")
print(f"Model: {os.path.basename(MODEL_PATH)}")

# DATA LOADING

def load_npz_probs(path):
    try: data = np.load(path)['probabilities']
    except: data = np.load(path)['softmax']
    if data.ndim == 4 and data.shape[1] < data.shape[2]:
        data = np.transpose(data, (0, 3, 2, 1))
    if data.max() > 1.05: data = data / 255.0
    return torch.tensor(data[1:2].astype(np.float32)), torch.eye(4)

def load_image(path):
    img = nib.load(path)
    data = img.get_fdata().astype(np.float32)
    if data.ndim == 3: data = data[np.newaxis, ...]
    data = np.clip(data, -500, 1000)
    data = (data + 500) / 1500
    return torch.tensor(data), torch.eye(4)

def load_geo(path):
    path = str(path)
    if path.endswith('.npz'):
        try: data = np.load(path)['probabilities'] 
        except: data = np.load(path)['map']
    else:
        img = nib.load(path)
        data = img.get_fdata()

    if data.ndim == 3: data = data[np.newaxis, ...]
    if data.shape[0] > 1: data = data[1:2]
    
    if data.ndim == 4 and data.shape[1] < data.shape[2]:
        data = np.transpose(data, (0, 3, 2, 1))
        
    if data.max() > 1.05: data = data / (data.max() + 1e-8)
    return torch.tensor(data.astype(np.float32)), torch.eye(4)

# MODEL

class ResidualBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_c), nn.ReLU(inplace=True),
            nn.Conv3d(out_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_c)
        )
        self.relu = nn.ReLU(inplace=True)
        self.downsample = nn.Conv3d(in_c, out_c, kernel_size=1) if in_c != out_c else nn.Identity()
    def forward(self, x): return self.relu(self.conv(x) + self.downsample(x))

class VoxelMoE(nn.Module):
    def __init__(self, use_geo=False):
        super().__init__()
        self.use_geo = use_geo
        input_channels = 4 if self.use_geo else 3
        num_weights    = 3 if self.use_geo else 2
        
        self.encoder = nn.Sequential(
            nn.Conv3d(input_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            ResidualBlock(32, 64),
            ResidualBlock(64, 32)
        )
        self.weight_head = nn.Conv3d(32, num_weights, kernel_size=1)

    def forward(self, high, low, ct, geo=None):
        if self.use_geo:
            if geo is None: raise ValueError("Geo input missing")
            x = torch.cat([high, low, geo, ct], dim=1)
        else:
            x = torch.cat([high, low, ct], dim=1)
            
        features = self.encoder(x)
        weights = torch.softmax(self.weight_head(features), dim=1)
        
        w_high = weights[:, 0:1, ...]
        w_low  = weights[:, 1:2, ...]
        
        if self.use_geo:
            w_geo = weights[:, 2:3, ...]
            weighted_sum = (w_high * high) + (w_low * low) + (w_geo * geo)
        else:
            weighted_sum = (w_high * high) + (w_low * low)
            
        weighted_sum = torch.clamp(weighted_sum, min=1e-7, max=1.0-1e-7)
        return weighted_sum, weights

# DATASET PREP

print("Scanning files...")
raw_files = sorted([f for f in os.listdir(FULL_RES_DIR) if f.endswith('.npz')])
subjects = []

for filename in raw_files:
    case_id = filename.replace('.npz', '')
    
    p_high  = os.path.join(FULL_RES_DIR, case_id + ".npz")
    p_low   = os.path.join(LOW_RES_DIR, case_id + ".npz")
    p_geo   = os.path.join(GEO_DIR, case_id + ".img.npz")
    
    p_image = os.path.join(IMAGES_DIR, case_id + "_0000.nii.gz")
    if not os.path.exists(p_image):
        p_image = os.path.join(IMAGES_DIR, case_id + ".nii.gz")

    valid = os.path.exists(p_high) and os.path.exists(p_low) and \
            os.path.exists(p_image)
            
    if USE_GEO and not os.path.exists(p_geo):
        valid = False
        
    if valid:
        subject_dict = {
            'high_probs': tio.ScalarImage(path=p_high, reader=load_npz_probs),
            'low_probs':  tio.ScalarImage(path=p_low, reader=load_npz_probs),
            'ct_image':   tio.ScalarImage(path=p_image, reader=load_image),
            'case_id':    case_id
        }
        if USE_GEO:
            subject_dict['geo_probs'] = tio.ScalarImage(path=p_geo, reader=load_geo)
        subjects.append(tio.Subject(**subject_dict))

print(f"--- Dataset Ready ---")
print(f"Total case found: {len(subjects)}")

if len(subjects) == 0:
    raise ValueError("No cases found, wrog paths.")

# INFERENCE LOOP

model = VoxelMoE(use_geo=USE_GEO).to(DEVICE)
if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
else:
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model.eval()

print("\n--- Start prediction ---")

with torch.no_grad():
    for i, subject in enumerate(subjects):
        case_id = subject['case_id']
        
        nii_path = os.path.join(OUTPUT_DIR, f"{case_id}.nii.gz")
        npz_path = os.path.join(OUTPUT_DIR, f"{case_id}.npz")
        
        if os.path.exists(nii_path) and os.path.exists(npz_path):
            print(f"[{i+1}/{len(subjects)}] {case_id} -> Completed. Skip.")
            continue

        print(f"[{i+1}/{len(subjects)}] Processing {case_id}...", end='')

        try:
            subject.load()
            ref_affine = subject['ct_image'].affine
            subject['high_probs'].affine = ref_affine
            subject['low_probs'].affine = ref_affine
            if USE_GEO: subject['geo_probs'].affine = ref_affine
            
            grid_sampler = tio.inference.GridSampler(subject, patch_size=PATCH_SIZE, patch_overlap=OVERLAP)
            grid_aggregator = tio.inference.GridAggregator(grid_sampler)
            loader = DataLoader(grid_sampler, batch_size=BATCH_SIZE)
            
            for batch in loader:
                high = batch['high_probs']['data'].to(DEVICE)
                low  = batch['low_probs']['data'].to(DEVICE)
                ct   = batch['ct_image']['data'].to(DEVICE)
                loc  = batch[tio.LOCATION]
                
                if USE_GEO:
                    geo = batch['geo_probs']['data'].to(DEVICE)
                    preds, _ = model(high, low, ct, geo=geo)
                else:
                    preds, _ = model(high, low, ct)
                grid_aggregator.add_batch(preds, loc)
            
            output_tensor = grid_aggregator.get_output_tensor()
            
            # SAVE PROBABILITIES
            prob_map = output_tensor.float().cpu().numpy().astype(np.float16)
            np.savez_compressed(npz_path, probabilities=prob_map)
            
            # SAVE MASK
            pred_mask = (prob_map > 0.5).astype(np.uint8)
            if pred_mask.shape[0] == 1: pred_mask = pred_mask[0]
            
            nib.save(nib.Nifti1Image(pred_mask, ref_affine), nii_path)
            
            print(f" -> Saved (NII + NPZ)")
            
            del output_tensor, prob_map, pred_mask, grid_aggregator, loader, grid_sampler
            subject.unload()
            del subject
            gc.collect()
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"\n!!! ERROR on {case_id}: {e}")
            gc.collect()
            torch.cuda.empty_cache()

print("\n--- Finished ---")