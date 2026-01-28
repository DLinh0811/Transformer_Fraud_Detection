import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        # Check standard implementation
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1) # [max_len, 1, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [seq_len, batch_size, d_model]
        return x + self.pe[:x.size(0), :]

class Time2Vec(nn.Module):
    def __init__(self, d_time):
        super().__init__()
        self.d_time = d_time
        # Weights for periodic and linear components
        # We need d_time outputs.
        # usually 1 linear + (d_time - 1) periodic
        self.linear_weight = nn.Parameter(torch.Tensor(1, 1))
        self.linear_bias = nn.Parameter(torch.Tensor(1, 1))
        
        self.periodic_weight = nn.Parameter(torch.Tensor(1, d_time - 1))
        self.periodic_bias = nn.Parameter(torch.Tensor(1, d_time - 1))
        
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.linear_weight)
        nn.init.zeros_(self.linear_bias)
        nn.init.xavier_uniform_(self.periodic_weight)
        nn.init.zeros_(self.periodic_bias)

    def forward(self, x):
        # x: [Batch, Seq, 1] (Time Delta)
        # Linear component
        time_linear = self.linear_weight * x + self.linear_bias # [B, S, 1]
        time_linear = time_linear 
        
        # Periodic component
        time_periodic = torch.sin(x @ self.periodic_weight + self.periodic_bias) # [B, S, d_time-1]
        
        return torch.cat([time_linear, time_periodic], dim=-1) # [B, S, d_time]

class FraudTransformer(nn.Module):
    def __init__(self, 
                 feature_metadata,
                 d_model=128, 
                 nhead=4, 
                 num_layers=2, 
                 dropout=0.1,
                 max_len=2048):
        super().__init__()
        
        self.d_model = d_model
        meta = feature_metadata
        counts = meta['cat_counts']
        
        # --- 1. Embeddings ---
        # Profile Categorical
        self.prof_cat_cols = meta['profile_cat']
        self.prof_cat_embs = nn.ModuleList([
            nn.Embedding(counts[col], d_model) for col in self.prof_cat_cols
        ])
        
        # Profile Numerical
        self.prof_num_cols = meta['profile_num']
        self.prof_num_proj = nn.Linear(len(self.prof_num_cols), d_model)
        
        # Transaction Categorical
        self.trans_cat_cols = meta['trans_cat']
        self.trans_cat_embs = nn.ModuleList([
            nn.Embedding(counts[col], d_model) for col in self.trans_cat_cols
        ])
        
        # Transaction Numerical (excluding time_delta)
        # We need to separate time_delta from other numerical features
        self.trans_num_cols = [c for c in meta['trans_num'] if c != 'time_delta']
        self.trans_num_proj = nn.Linear(len(self.trans_num_cols), d_model)
        
        # Time2Vec for 'time_delta'
        self.d_time = 32 # Dimension for time embedding
        self.time2vec = Time2Vec(self.d_time)
        
        # Fusion: Mapping all embeddings to a single d_model vector per step
        # Input Size: 
        # (Num_Prof_Cat * D) + D (Prof Num) + 
        # (Num_Trans_Cat * D) + D (Trans Num) + 
        # d_time (Time2Vec)
        
        total_concat_dim = (len(self.prof_cat_cols) * d_model) + d_model + \
                           (len(self.trans_cat_cols) * d_model) + d_model + \
                           self.d_time
        
        self.fusion_layer = nn.Sequential(
            nn.Linear(total_concat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # --- 2. Transformer ---
        self.pos_encoder = PositionalEncoding(d_model, max_len)
        encoder_layers = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=d_model*4, dropout=dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)
        
        # --- 3. Heads ---
        self.is_pretraining = True
        
        # SSL Heads (Reconstruction)
        
        # Profile Cat Heads
        self.ssl_prof_cat_heads = nn.ModuleList([
             nn.Linear(d_model, counts[col]) for col in self.prof_cat_cols
        ])
        # Profile Num Head
        self.ssl_prof_num_head = nn.Linear(d_model, len(self.prof_num_cols))
        
        # Trans Cat Heads
        self.ssl_trans_cat_heads = nn.ModuleList([
             nn.Linear(d_model, counts[col]) for col in self.trans_cat_cols
        ])
        # Trans Num Head (Now includes time_delta reconstruction)
        # We need to reconstruct all trans num cols including time_delta
        self.ssl_trans_num_head = nn.Linear(d_model, len(meta['trans_num']))
        
        # SFT Head
        self.sft_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )

    def forward(self, inputs, mask_token_mask=None):
        # inputs is a dict with 'profile_cat', 'profile_num', 'trans_cat', 'trans_num'
        
        # Shapes: [Batch, Seq, Feat]
        p_cat = inputs['profile_cat']
        p_num = inputs['profile_num']
        t_cat = inputs['trans_cat']
        t_num = inputs['trans_num']
        
        # Separate Time Delta from Trans Num
        # Assuming 'time_delta' is the LAST column as per preprocessing
        # We should use column names ideally, but tensors don't have names.
        # In preprocessing: trans_num_cols = ['amt', 'merch_lat', 'merch_long', 'time_delta']
        # So time_delta is index -1
        
        time_delta = t_num[:, :, -1].unsqueeze(-1) # [B, S, 1]
        other_t_num = t_num[:, :, :-1] # [B, S, 3]
        
        # --- Embeddings ---
        embs = []
        
        # Profile Cat
        for i, emb in enumerate(self.prof_cat_embs):
            embs.append(emb(p_cat[:, :, i]))
            
        # Profile Num
        embs.append(self.prof_num_proj(p_num)) # [B, S, D]
        
        # Trans Cat
        for i, emb in enumerate(self.trans_cat_embs):
            embs.append(emb(t_cat[:, :, i]))
            
        # Trans Num (Other)
        embs.append(self.trans_num_proj(other_t_num)) # [B, S, D]
        
        # Time2Vec
        time_emb = self.time2vec(time_delta) # [B, S, d_time]
        embs.append(time_emb)
        
        # Concat
        concat_embs = torch.cat(embs, dim=2) # [B, S, total_dim]
        
        # Fuse
        src = self.fusion_layer(concat_embs) # [B, S, D]
        
        # Transformer Input
        src = src.permute(1, 0, 2) # [S, B, D]
        src = self.pos_encoder(src)
        
        # Encode
        encoded = self.transformer_encoder(src) # [S, B, D]
        encoded = encoded.permute(1, 0, 2) # [B, S, D]
        
        if self.is_pretraining:
            # SSL Outputs
            out_p_cats = [head(encoded) for head in self.ssl_prof_cat_heads] # List of [B, S, Vocab]
            out_p_num = self.ssl_prof_num_head(encoded) # [B, S, n_p_num]
            
            out_t_cats = [head(encoded) for head in self.ssl_trans_cat_heads]
            out_t_num = self.ssl_trans_num_head(encoded)
            
            return {
                'profile_cat': out_p_cats,
                'profile_num': out_p_num,
                'trans_cat': out_t_cats,
                'trans_num': out_t_num
            }
        else:
            # SFT Output (Per Transaction)
            logits = self.sft_head(encoded) # [B, S, 1]
            return logits

    def set_pretraining(self, mode=True):
        self.is_pretraining = mode
