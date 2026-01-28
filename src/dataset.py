import torch
from torch.utils.data import Dataset
import numpy as np

class FraudSSLDataset(Dataset):
    """
    Dataset for Self-Supervised Learning (Stage 1).
    Dynamically masks features for Masked Language Modeling (MLM).
    """
    def __init__(self, sequences, feature_metadata, mask_prob=0.15):
        self.sequences = sequences
        self.metadata = feature_metadata
        self.mask_prob = mask_prob
        
        # Get feature dimensions/counts to know what to mask
        self.cat_counts = feature_metadata['cat_counts']
        
        self.profile_cat_cols = feature_metadata['profile_cat']
        self.profile_num_cols = feature_metadata['profile_num']
        self.trans_cat_cols = feature_metadata['trans_cat']
        self.trans_num_cols = feature_metadata['trans_num']

    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        # 1. Get raw sequence (already preprocessed/scaled/padded)
        item = self.sequences[idx]
        
        # Convert to tensors
        p_cat = torch.tensor(item['profile_cat'], dtype=torch.long) # (S, n_p_cat)
        p_num = torch.tensor(item['profile_num'], dtype=torch.float) # (S, n_p_num)
        t_cat = torch.tensor(item['trans_cat'], dtype=torch.long)   # (S, n_t_cat)
        t_num = torch.tensor(item['trans_num'], dtype=torch.float)   # (S, n_t_num)
        
        # Target is the original data
        target = {
            'profile_cat': p_cat.clone(),
            'profile_num': p_num.clone(),
            'trans_cat': t_cat.clone(),
            'trans_num': t_num.clone()
        }
        
        # 2. Generate Masks
        # We mask at the "Transaction Step" level usually.
        # i.e., at step t, we might mask specific features OR the whole step.
        # Strategy: Valid mask only on non-padded elements.
        
        seq_len = p_cat.shape[0]
        

        # Actually in data_preprocessing, we pad features with 0.
        # 0 is "Padding".
        # We should NOT mask padding.
        
        # Create a boolean mask of VALID positions (Shape: S)
        # Check if first cat feature is not 0 (Padded)
      
        valid_steps = (p_cat[:, 0] != 0)
        
        # Create random mask probabilities
        prob_mask = torch.rand(seq_len)
        
        # Final mask decision: Valid AND (Prob < mask_prob)
        should_mask = valid_steps & (prob_mask < self.mask_prob)
        
        # 3. Apply Masking
        # We replace masked values with 0 (which is also PAD.. or we should have a special MASK token?)
        # For simplicity in this iteration, we use 0 as the MASK token as well (common in simple implementations if 0 is reserved)
        
        input_data = {
            'profile_cat': p_cat.clone(),
            'profile_num': p_num.clone(),
            'trans_cat': t_cat.clone(),
            'trans_num': t_num.clone()
        }
        
        if should_mask.any():
            # Apply to inputs
            input_data['profile_cat'][should_mask] = 0
            input_data['profile_num'][should_mask] = 0.0
            input_data['trans_cat'][should_mask] = 0
            input_data['trans_num'][should_mask] = 0.0

        # Create a boolean tensor indicating which steps are masked (for Loss calculation)
        mask_label = should_mask # (S,)
        
        return input_data, target, mask_label

class FraudSFTDataset(Dataset):
    """
    Dataset for Supervised Fine-Tuning (Stage 2).
    Returns Sequence and Labels (Is Fraud?).
    """
    def __init__(self, sequences, feature_metadata):
        self.sequences = sequences
        self.metadata = feature_metadata

    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        item = self.sequences[idx]
        
        input_data = {
            'profile_cat': torch.tensor(item['profile_cat'], dtype=torch.long),
            'profile_num': torch.tensor(item['profile_num'], dtype=torch.float),
            'trans_cat': torch.tensor(item['trans_cat'], dtype=torch.long),
            'trans_num': torch.tensor(item['trans_num'], dtype=torch.float)
        }
        
        # Labels: (Seq_Len,)
        labels = torch.tensor(item['label'], dtype=torch.float)
        
        return input_data, labels
