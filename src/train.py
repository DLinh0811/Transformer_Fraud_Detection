import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import pickle
import os
import sys
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, average_precision_score

# Add current directory to path
sys.path.append(os.getcwd())
try:
    from src.model import FraudTransformer
    from src.dataset import FraudSSLDataset, FraudSFTDataset
except ImportError:
    # Fallback if running from src directory
    from model import FraudTransformer
    from dataset import FraudSSLDataset, FraudSFTDataset

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def collate_ssl(batch):
    """
    Collate function for SSL.
    Batch items: (input_dict, target_dict, mask_label)
    """
    inputs = [b[0] for b in batch]
    targets = [b[1] for b in batch]
    masks = [b[2] for b in batch]
    
    # Stack Inputs
    input_dict = {
        'profile_cat': torch.stack([x['profile_cat'] for x in inputs]),
        'profile_num': torch.stack([x['profile_num'] for x in inputs]),
        'trans_cat': torch.stack([x['trans_cat'] for x in inputs]),
        'trans_num': torch.stack([x['trans_num'] for x in inputs])
    }
    
    # Stack Targets
    target_dict = {
        'profile_cat': torch.stack([x['profile_cat'] for x in targets]),
        'profile_num': torch.stack([x['profile_num'] for x in targets]),
        'trans_cat': torch.stack([x['trans_cat'] for x in targets]),
        'trans_num': torch.stack([x['trans_num'] for x in targets])
    }
    
    mask_labels = torch.stack(masks)
    
    return input_dict, target_dict, mask_labels

def collate_sft(batch):
    """
    Collate function for SFT.
    Batch items: (input_dict, label)
    """
    inputs = [b[0] for b in batch]
    labels = [b[1] for b in batch]
    
    input_dict = {
        'profile_cat': torch.stack([x['profile_cat'] for x in inputs]),
        'profile_num': torch.stack([x['profile_num'] for x in inputs]),
        'trans_cat': torch.stack([x['trans_cat'] for x in inputs]),
        'trans_num': torch.stack([x['trans_num'] for x in inputs])
    }
    
    labels = torch.stack(labels)
    
    return input_dict, labels

def train_ssl(model, train_loader, val_loader, optimizer, epochs=5):
    print("\n[Stage 1] Self-Supervised Pre-training (SSL)")
    criterion_cat = nn.CrossEntropyLoss()
    criterion_num = nn.MSELoss()
    
    model.set_pretraining(True)
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"SSL Epoch {epoch+1}")
        
        for input_dict, target_dict, mask in pbar:
            # Move to device
            input_dict = {k: v.to(device) for k, v in input_dict.items()}
            target_dict = {k: v.to(device) for k, v in target_dict.items()}
            mask = mask.to(device) # [B, S] boolean
            
            optimizer.zero_grad()
            outputs = model(input_dict)
            
            # Loss Calculation
            # 1. Profile Categorical
            loss_p_cat = 0
            for i, head_out in enumerate(outputs['profile_cat']):
                # head_out: [B, S, Vocab]
                # target: [B, S] (feature i)
                # Only loss on MASKED positions
                if mask.sum() > 0:
                    logits = head_out[mask] # [N_masked, Vocab]
                    targets = target_dict['profile_cat'][:, :, i][mask] # [N_masked]
                    loss_p_cat += criterion_cat(logits, targets)
            
            # 2. Profile Numerical
            if mask.sum() > 0:
                pred_num = outputs['profile_num'][mask]
                targ_num = target_dict['profile_num'][mask]
                loss_p_num = criterion_num(pred_num, targ_num)
            else:
                loss_p_num = 0.0

            # 3. Trans Categorical
            loss_t_cat = 0
            for i, head_out in enumerate(outputs['trans_cat']):
                if mask.sum() > 0:
                    logits = head_out[mask]
                    targets = target_dict['trans_cat'][:, :, i][mask]
                    loss_t_cat += criterion_cat(logits, targets)
            
            # 4. Trans Numerical
            if mask.sum() > 0:
                pred_num = outputs['trans_num'][mask]
                targ_num = target_dict['trans_num'][mask]
                loss_t_num = criterion_num(pred_num, targ_num)
            else:
                loss_t_num = 0.0
            
            loss = loss_p_cat + loss_p_num + loss_t_cat + loss_t_num
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': total_loss / (pbar.n + 1)})
            
        print(f"Epoch {epoch+1} SSL Loss: {total_loss / len(train_loader):.4f}")
        
        # Save checkpoint
        torch.save(model.state_dict(), f'data/processed/ssl_model_epoch_{epoch+1}.pt')

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.bce = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

def train_sft(model, train_loader, val_loader, optimizer, epochs=5, pos_weight_val=None):
    print("\n[Stage 2] Supervised Fine-Tuning (SFT)")
    
    # Use Focal Loss
    # Alpha can be set to inverse class frequency or pos_weight related.
    # pos_weight calculated earlier was Neg/Pos
    # For Focal Loss, alpha is the weight for the positive class.
    # A common heuristic is alpha = 0.25 (or inverse frequency).
    # Since we passed pos_weight_val = Neg/Pos (high value), standard BCE uses it to scale up POSITIVE loss.
    
    criterion = FocalLoss(alpha=0.75, gamma=2.0)
    
    model.set_pretraining(False)
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"SFT Epoch {epoch+1}")
        
        for input_dict, labels in pbar:
            input_dict = {k: v.to(device) for k, v in input_dict.items()}
            labels = labels.to(device) # [B, S]
            
            optimizer.zero_grad()
            logits = model(input_dict).squeeze() # [B, S]
            
            # Mask padding/ignore labels (-1)
            # Labels: -1 is pad
            mask = (labels != -1)
            
            if mask.sum() > 0:
                masked_logits = logits[mask]
                masked_labels = labels[mask]
                loss = criterion(masked_logits, masked_labels)
                
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            pbar.set_postfix({'loss': total_loss / (pbar.n + 1)})
            
        # Validation
        model.eval()
        all_preds = []
        all_targets = []
        with torch.no_grad():
            for input_dict, labels in val_loader:
                input_dict = {k: v.to(device) for k, v in input_dict.items()}
                labels = labels.to(device)
                
                logits = model(input_dict).squeeze()
                probs = torch.sigmoid(logits)
                
                mask = (labels != -1)
                if mask.sum() > 0:
                    all_preds.extend(probs[mask].cpu().numpy())
                    all_targets.extend(labels[mask].cpu().numpy())
        
        if len(all_targets) > 0:
            roc = roc_auc_score(all_targets, all_preds)
            ap = average_precision_score(all_targets, all_preds)
            print(f"Epoch {epoch+1} Val ROC-AUC: {roc:.4f}, PR-AUC: {ap:.4f}")
        else:
             print(f"Epoch {epoch+1} No validation samples found.")

def main():
    # 1. Load Data
    data_path = 'data/processed'
    if not os.path.exists(os.path.join(data_path, 'sequences.pkl')):
        print("Processed data not found. Please run src/data_preprocessing.py first.")
        return

    print("Loading datasets...")
    with open(os.path.join(data_path, 'sequences.pkl'), 'rb') as f:
        sequences = pickle.load(f)
    with open(os.path.join(data_path, 'metadata.pkl'), 'rb') as f:
        metadata = pickle.load(f)
        
    feature_metadata = metadata['feature_metadata']
        
    # Split
    split_idx = int(0.8 * len(sequences))
    train_seqs = sequences[:split_idx]
    val_seqs = sequences[split_idx:]
    
    # 2. Model Setup
    print("Initializing Model...")
    model = FraudTransformer(
        feature_metadata=feature_metadata,
        d_model=128,
        num_layers=2,
        nhead=4
    ).to(device)
    
    # 3. SSL Training
    # Create SSL Datasets
    # We use subsets for speed if needed, but here assuming full
    train_ssl_ds = FraudSSLDataset(train_seqs, feature_metadata)
    val_ssl_ds = FraudSSLDataset(val_seqs, feature_metadata)
    
    train_ssl_loader = DataLoader(train_ssl_ds, batch_size=32, shuffle=True, collate_fn=collate_ssl)
    val_ssl_loader = DataLoader(val_ssl_ds, batch_size=32, shuffle=False, collate_fn=collate_ssl)
    
    optimizer_ssl = optim.AdamW(model.parameters(), lr=1e-3)
    train_ssl(model, train_ssl_loader, val_ssl_loader, optimizer_ssl, epochs=2)
    
    # 4. SFT Training
    print("Preparing for Fine-tuning...")
    # Calculate pos_weight for imbalance
    # Flatten all labels to count
    all_labels = np.concatenate([s['label'] for s in train_seqs])
    valid_labels = all_labels[all_labels != -1]
    n_pos = np.sum(valid_labels == 1)
    n_neg = len(valid_labels) - n_pos
    pos_weight = n_neg / (n_pos + 1e-5)
    print(f"Class Imbalance: Pos={n_pos}, Neg={n_neg}, Weight={pos_weight:.2f}")
    
    train_sft_ds = FraudSFTDataset(train_seqs, feature_metadata)
    val_sft_ds = FraudSFTDataset(val_seqs, feature_metadata)
    
    train_sft_loader = DataLoader(train_sft_ds, batch_size=32, shuffle=True, collate_fn=collate_sft)
    val_sft_loader = DataLoader(val_sft_ds, batch_size=32, shuffle=False, collate_fn=collate_sft)
    
    optimizer_sft = optim.AdamW(model.parameters(), lr=1e-4) # Lower LR for finetuning
    train_sft(model, train_sft_loader, val_sft_loader, optimizer_sft, epochs=3, pos_weight_val=pos_weight)

if __name__ == "__main__":
    main()
