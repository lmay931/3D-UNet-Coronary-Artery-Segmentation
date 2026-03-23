import os
import glob
import numpy as np
import nibabel as nib
from skimage.morphology import remove_small_objects
from skimage.filters import apply_hysteresis_threshold
from tqdm import tqdm

# CONFIGURATION
# Cartelle
PRED_FOLDER = '/group/donut/metalearner/predictions_fullres/meta_predictions/patch128x128x64'
OUTPUT_FOLDER = '/group/donut/metalearner/predictions_fullres/postprocessing/last_try'

# POST PROCESSING PARAMETERS
LOW_THRESHOLD   = 0.30
HIGH_THRESHOLD  = 0.70
MIN_SIZE_VOXELS = 4000 


def load_data(case_id):
    # Load Probabilities (.npz)
    npz_path = os.path.join(PRED_FOLDER, f"{case_id}.npz")
    if not os.path.exists(npz_path): 
        print(f"NPZ file missing for {case_id}")
        return None, None
    
    try:
        prob = np.load(npz_path)['probabilities']
        if prob.ndim == 4:
            prob = prob[0] if prob.shape[0] == 1 else prob[1]
    except Exception as e: 
        print(f"Reading error NPZ {case_id}: {e}")
        return None, None

    # Load Affine
    nii_path = os.path.join(PRED_FOLDER, f"{case_id}.nii.gz")
    if not os.path.exists(nii_path):
        nii_path = os.path.join(PRED_FOLDER, f"{case_id}.label.nii.gz")
    
    if not os.path.exists(nii_path):
        print(f"Nifti missing (for the affine) for {case_id}")
        return None, None
        
    img_ref = nib.load(nii_path)
    affine = img_ref.affine
    
    return prob, affine

def apply_winning_strategy(prob):
    # Hysteresis Thresholding
    mask = apply_hysteresis_threshold(prob, LOW_THRESHOLD, HIGH_THRESHOLD)
    
    # Aggressive Cleaning
    clean_mask = remove_small_objects(mask.astype(bool), min_size=MIN_SIZE_VOXELS, connectivity=3)
    
    return clean_mask.astype(np.uint8)

# MAIN

def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    
    files = sorted(glob.glob(os.path.join(PRED_FOLDER, "*.npz")))
    case_ids = [os.path.basename(f).split('.')[0] for f in files]
    
    print(f"Post-processing for {len(case_ids)} patients...")
    print(f"Hysteresis ({LOW_THRESHOLD}-{HIGH_THRESHOLD}) + Clean ({MIN_SIZE_VOXELS})")
    
    for case in tqdm(case_ids):
        prob, affine = load_data(case)
        
        if prob is None or affine is None:
            continue
        
        final_mask = apply_winning_strategy(prob)
        
        out_name = f"{case}.label.nii.gz"
        out_path = os.path.join(OUTPUT_FOLDER, out_name)
        
        nib.save(nib.Nifti1Image(final_mask, affine), out_path)

    print("\n Computation finished.")

if __name__ == "__main__":
    main()