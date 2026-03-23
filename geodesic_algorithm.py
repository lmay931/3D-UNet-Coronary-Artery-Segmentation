import os
import gc
import numpy as np
import nibabel as nib
from scipy.ndimage import zoom
from skimage.filters import frangi
from skimage.morphology import remove_small_objects
from skimage.measure import label, regionprops
from skimage.graph import MCP_Geometric
from tqdm import tqdm

# CONFIGURATION
CT_DIR = "/data/test_set"
OUTPUT_DIR = "/group/donut/final_folder/geodesic_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

DOWNSAMPLE_FACTOR = 0.5 
FRANGI_SCALE = range(1, 4) 
DECAY_ALPHA = 1.5 

def get_robust_seeds(vesselness_map):
    """
    Multi strategy to find seeds
    """
    shape = vesselness_map.shape
    d, h, w = shape
    
    # TRY 1: SEARCH ONLY IN THE HEART (HIGH THRESHOLD)
    mask = np.zeros_like(vesselness_map, dtype=bool)
    mask[int(d*0.1):int(d*0.9), int(h*0.25):int(h*0.75), int(w*0.25):int(w*0.75)] = True
    
    masked_v = vesselness_map * mask
    vals = masked_v[masked_v > 0]
    
    if len(vals) > 0:
        thresh = np.percentile(vals, 99.5)
        seeds = (masked_v > thresh)
        seeds = remove_small_objects(seeds, min_size=10)
        if np.sum(seeds) > 0:
            return _keep_largest(seeds)

    # TRY 2: SEARCH EVERYWHERE (HIGH THRESHOLD)
    vals = vesselness_map[vesselness_map > 0]
    if len(vals) > 0:
        thresh = np.percentile(vals, 99.0)
        seeds = (vesselness_map > thresh)
        seeds = remove_small_objects(seeds, min_size=20) 
        if np.sum(seeds) > 0:
            return _keep_largest(seeds)
            
    # TRY 3: SEARCH EVERYWHERE (LOW THRESHOLD)
    if len(vals) > 0:
        thresh = np.percentile(vals, 98.0)
        seeds = (vesselness_map > thresh)
        seeds = remove_small_objects(seeds, min_size=30)
        if np.sum(seeds) > 0:
            return _keep_largest(seeds)

    # FAIL CASE (SHOULD NEVER HAPPEN)
    return np.zeros_like(vesselness_map, dtype=bool)

def _keep_largest(binary_map):
    lbl = label(binary_map)
    if lbl.max() == 0: return binary_map
    largest = max(regionprops(lbl), key=lambda x: x.area)
    return (lbl == largest.label)

def run():
    print(f"Start job on {CT_DIR}")
    files = sorted([f for f in os.listdir(CT_DIR) if f.endswith('.nii.gz')])

    for fname in tqdm(files, desc="Processing"):
        case_id = fname.replace('_0000.nii.gz', '').replace('.nii.gz', '')
        out_path = os.path.join(OUTPUT_DIR, f"{case_id}.npz")
        
        if os.path.exists(out_path):
            if os.path.getsize(out_path) > 10000: 
                continue

        try:
            img = nib.load(os.path.join(CT_DIR, fname))
            data_full = img.get_fdata()
            original_shape = data_full.shape
            
            # Windowing [-50, 500] 
            data_full = np.clip(data_full, -50, 500)
            
            # Downsample
            data_small = zoom(data_full, DOWNSAMPLE_FACTOR, order=1)
            del data_full; gc.collect()
            
            # Frangi
            vesselness = frangi(data_small, sigmas=FRANGI_SCALE, black_ridges=False)
            v_min, v_max = vesselness.min(), vesselness.max()
            if v_max > 0: vesselness = (vesselness - v_min) / (v_max - v_min)
                
            # Robust seeding
            seeds = get_robust_seeds(vesselness)
            seed_coords = np.argwhere(seeds)
            
            if len(seed_coords) == 0:
                geo_prob_small = np.zeros_like(data_small)
                print(f"Impossible to find seeds for {case_id}")
            else:
                cost_map = np.power(1.0 - vesselness, 4) + 1e-4
                mcp = MCP_Geometric(cost_map)
                cumulative_costs, _ = mcp.find_costs(seed_coords)
                geo_prob_small = np.exp(-DECAY_ALPHA * cumulative_costs)
            
            del vesselness, cost_map; gc.collect()

            # Upsample
            zoom_back = np.array(original_shape) / np.array(geo_prob_small.shape)
            geo_prob_full = zoom(geo_prob_small, zoom_back, order=1)
            
            # Save
            fake_probs = np.zeros((2, *original_shape), dtype=np.float16)
            fake_probs[1] = geo_prob_full.astype(np.float16)
            fake_probs[0] = 1.0 - fake_probs[1]
            
            np.savez_compressed(out_path, probabilities=fake_probs)
            
            del geo_prob_full, geo_prob_small, fake_probs; gc.collect()
            
        except Exception as e:
            print(f"Error {case_id}: {e}")
            gc.collect()

if __name__ == "__main__":
    run()