import os

#GPU SELECTION
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import nibabel as nib
import torchio as tio
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from torch.cuda.amp import GradScaler
import torch.optim.lr_scheduler as lr_scheduler
from tqdm import tqdm
import gc

# CONFIGURATION

BASE_PATH = '/group/donut/nnunet_results'
FULL_RES_DIR = f'{BASE_PATH}/Dataset001_Task/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/validation'
LOW_RES_DIR  = f'{BASE_PATH}/Dataset001_Task/nnUNetTrainer__nnUNetPlans__3d_lowres/fold_0/validation'
GEO_DIR      = '/group/donut/pipeline_seg_algorithm/geodesic_features' 

IMAGES_DIR   = "/group/donut/nnunet_data/nnUNet_raw/Dataset001_Task/imagesTr"
LABELS_DIR   = "/group/donut/nnunet_data/nnUNet_raw/dataset001_task/labelsTr"

MODEL_SAVE_PATH = '/group/donut/metalearner/predictions_fullres/fusion_model_with_geo_patch128x128x64.pth'

# LOG
class Logger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "a")
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()
    def flush(self):
        self.terminal.flush()
        self.log.flush()

os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
log_path = os.path.join(os.path.dirname(MODEL_SAVE_PATH), "training_log_geo_patch128x128x64.txt")
sys.stdout = Logger(log_path)
sys.stderr = sys.stdout

# PARAMETER
BATCH_SIZE = 2
ACCUMULATION_STEPS = 2
LR = 1e-3  
LR_END = 1e-4 
PATCH_SIZE = (128, 128, 64)
SAMPLES_PER_VOLUME = 8
NUM_WORKERS = 4 
MAX_QUEUE_LENGTH = 24
EPOCHS = 100


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Target: Coronary Arteries | Input: High + Low + Geo + CT | GPU: {os.environ.get('CUDA_VISIBLE_DEVICES')}")

# 2. DATA LOADING

def load_npz_probs(path):
    path = str(path)
    try:
        data = np.load(path)['probabilities']
    except:
        data = np.load(path)['softmax']
    
    # FIX DIMENSIONI: Input (C, Z, X, Y) -> Output (C, X, Y, Z)
    if data.ndim == 4 and data.shape[1] < data.shape[2]:
        data = np.transpose(data, (0, 3, 2, 1))
        
    if data.max() > 1.05: data = data / 255.0
    return torch.tensor(data[1:2].astype(np.float32)), torch.eye(4)

def load_geo(path):
    path = str(path)
    if path.endswith('.npz'):
        try: data = np.load(path)['probabilities'] 
        except: data = np.load(path)['map']
    else:
        img = nib.load(path)
        data = img.get_fdata()

    # if data (X, Y, Z) add channel -> (1, X, Y, Z)
    if data.ndim == 3: 
        data = data[np.newaxis, ...]
        
    # if data (C, X, Y, Z) or (C, Z, X, Y) and C > 1 (background and foreground probability), we just take second channel (foreground)
    if data.shape[0] > 1:
        data = data[1:2]
    
    # Transposition
    if data.ndim == 4 and data.shape[1] < data.shape[2]:
        data = np.transpose(data, (0, 3, 2, 1))
        
    # Normalization
    if data.max() > 1.05: 
        data = data / (data.max() + 1e-8)
        
    return torch.tensor(data.astype(np.float32)), torch.eye(4)

def load_image(path):
    path = str(path)
    img = nib.load(path)
    data = img.get_fdata().astype(np.float32)
    if data.ndim == 3: data = data[np.newaxis, ...]
    
    # CT normalization
    data = np.clip(data, -500, 1000)
    data = (data + 500) / 1500
    return torch.tensor(data), torch.eye(4)

def load_label(path):
    path = str(path)
    img = nib.load(path)
    data = img.get_fdata().astype(np.int32)
    if data.ndim == 3: data = data[np.newaxis, ...]
    return torch.tensor(data, dtype=torch.int64), torch.eye(4)

print("Scanning files...")
raw_files = sorted([f for f in os.listdir(FULL_RES_DIR) if f.endswith('.npz')])
subjects = []

for filename in raw_files:
    case_id = filename.replace('.npz', '')
    p_high  = os.path.join(FULL_RES_DIR, case_id + ".npz")
    p_low   = os.path.join(LOW_RES_DIR, case_id + ".npz")
    p_geo   = os.path.join(GEO_DIR, case_id + ".npz")
    p_label = os.path.join(LABELS_DIR, case_id + ".nii.gz")
    p_image = os.path.join(IMAGES_DIR, case_id + "_0000.nii.gz")
    
    if os.path.exists(p_high) and os.path.exists(p_low) and \
       os.path.exists(p_geo) and \
       os.path.exists(p_label) and os.path.exists(p_image):
        
        subjects.append(tio.Subject(
            high_probs = tio.ScalarImage(path=p_high, reader=load_npz_probs),
            low_probs  = tio.ScalarImage(path=p_low, reader=load_npz_probs),
            geo_probs  = tio.ScalarImage(path=p_geo, reader=load_geo), 
            ct_image   = tio.ScalarImage(path=p_image, reader=load_image),
            label      = tio.LabelMap(path=p_label, reader=load_label),
            case_id    = case_id
        ))

print(f"Dataset created: {len(subjects)} valid subjects.")
train_subjects, val_subjects = train_test_split(subjects, test_size=0.2, random_state=42)

# Sampler training
train_sampler = tio.LabelSampler(patch_size=PATCH_SIZE, label_name='label', label_probabilities={0: 0.05, 1: 0.95})
train_loader = DataLoader(
    tio.Queue(tio.SubjectsDataset(train_subjects), max_length=MAX_QUEUE_LENGTH, samples_per_volume=SAMPLES_PER_VOLUME, sampler=train_sampler, num_workers=NUM_WORKERS, shuffle_patches=True),
    batch_size=BATCH_SIZE, pin_memory=False 
)

# 4 CHANNEL MODEL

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
    def __init__(self):
        super().__init__()
        # Encoder: 4 Input (High, Low, Geo, CT) -> 32 Features
        self.encoder = nn.Sequential(
            nn.Conv3d(4, 32, kernel_size=3, padding=1), 
            nn.ReLU(inplace=True),
            ResidualBlock(32, 64),
            ResidualBlock(64, 32)
        )
        # Head: Produce 3 weights (High, Low, Geo)
        self.weight_head = nn.Conv3d(32, 3, kernel_size=1)

    def forward(self, high, low, geo, image):
        # 4 input concat
        x = torch.cat([high, low, geo, image], dim=1)
        
        features = self.encoder(x)
        weights = torch.softmax(self.weight_head(features), dim=1)
        
        w_high = weights[:, 0:1, ...]
        w_low  = weights[:, 1:2, ...]
        w_geo  = weights[:, 2:3, ...]
        
        # Weighted sum
        weighted_sum = (w_high * high) + (w_low * low) + (w_geo * geo)
        weighted_sum = torch.clamp(weighted_sum, min=1e-7, max=1.0-1e-7)
        return weighted_sum, weights

class DC_and_CE_loss(nn.Module):
    def __init__(self):
        super().__init__()
        self.ce = nn.BCELoss()
    def forward(self, net_output, target):
        ce_loss = self.ce(net_output, target)
        probs = net_output 
        smooth = 1e-5
        intersection = (probs * target).sum()
        denominator = probs.sum() + target.sum()
        dice_loss = 1 - (2 * intersection + smooth) / (denominator + smooth)
        return ce_loss + dice_loss

model = VoxelMoE().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR_END)
criterion = DC_and_CE_loss()
try: scaler = torch.amp.GradScaler('cuda')
except: scaler = torch.cuda.amp.GradScaler()

# TRAINING LOOP

print("\n--- Start Training) ---")
ema_dice = 0.0
alpha = 0.9
best_ema_dice = 0.0

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    steps = 0
    avg_weights = torch.zeros(3).to(device)
    
    pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Ep {epoch+1}")
    
    for i, batch in pbar:
        high = batch['high_probs']['data'][:, 0:1].to(device)
        low  = batch['low_probs']['data'][:, 0:1].to(device)
        geo  = batch['geo_probs']['data'].to(device)
        image= batch['ct_image']['data'].to(device)
        labels = batch['label']['data'].to(device).float()
        
        try:
            with torch.amp.autocast('cuda'):
                probs, weights = model(high, low, geo, image)
        except:
            with torch.cuda.amp.autocast():
                probs, weights = model(high, low, geo, image)
                
        loss = criterion(probs.float(), labels.float())
        loss = loss / ACCUMULATION_STEPS
        scaler.scale(loss).backward()
        
        with torch.no_grad():
            avg_weights += weights.mean(dim=(0, 2, 3, 4))
            preds_bin = (probs > 0.5).float()
            inter = (preds_bin * labels).sum()
            union = preds_bin.sum() + labels.sum()
            batch_dice = (2. * inter) / (union + 1e-6)
            
            if ema_dice == 0.0: ema_dice = batch_dice.item()
            else: ema_dice = alpha * ema_dice + (1 - alpha) * batch_dice.item()
        
        if (i + 1) % ACCUMULATION_STEPS == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            
        train_loss += loss.item() * ACCUMULATION_STEPS
        steps += 1
        pbar.set_postfix({'DiceEMA': f"{ema_dice:.4f}"})

    epoch_loss = train_loss / steps if steps > 0 else 0
    epoch_weights = (avg_weights / steps).cpu().numpy() if steps > 0 else [0,0,0]
    current_lr = scheduler.get_last_lr()[0]
    
    print(f"End Ep {epoch+1} | Loss: {epoch_loss:.4f} | LR: {current_lr:.6f}")
    print(f"  > Weights: [H: {epoch_weights[0]:.2f}, L: {epoch_weights[1]:.2f}, G: {epoch_weights[2]:.2f}]")

    # SAVE CHECKPOINT
    if ema_dice > best_ema_dice:
        best_ema_dice = ema_dice
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"  --> Saved (EMA Dice: {best_ema_dice:.4f})")
            
    scheduler.step()