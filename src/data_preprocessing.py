import pandas as pd
import numpy as np
import pickle
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_and_preprocess_data(file_path, max_len=2048, save_path='data/processed'):
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)
    
    # --- 1. Date/Time Engineering ---
    print("Feature Engineering: Time...")
    df['trans_date_trans_time'] = pd.to_datetime(df['trans_date_trans_time'])
    df['dob'] = pd.to_datetime(df['dob'])
    
    # Sort by User and Time (Crucial for time_delta)
    df = df.sort_values(['cc_num', 'trans_date_trans_time'])
    
    # Calculate Time Delta (Seconds since previous transaction)
    # We group by user to ensure delta is per-user
    df['time_delta'] = df.groupby('cc_num')['trans_date_trans_time'].diff().dt.total_seconds().fillna(0)
    
    # Extract cyclical/categorical time features
    df['hour'] = df['trans_date_trans_time'].dt.hour
    df['day_of_week'] = df['trans_date_trans_time'].dt.dayofweek
    df['day'] = df['trans_date_trans_time'].dt.day
    df['month'] = df['trans_date_trans_time'].dt.month
    df['year'] = df['trans_date_trans_time'].dt.year
    
    # Calculate Age (Profile feature)
    df['age'] = (df['trans_date_trans_time'] - df['dob']).dt.days // 365
    
    # --- 2. Feature Grouping ---
    
    # A. User Profile Features (Static per User)
    profile_cat_cols = ['gender', 'job', 'state', 'city', 'zip'] 
    profile_num_cols = ['lat', 'long', 'city_pop', 'age']
    
    # B. Transaction Features (Dynamic)
    trans_cat_cols = ['merchant', 'category', 'hour', 'day_of_week', 'day', 'month']
    # Added 'time_delta' to numerical features
    trans_num_cols = ['amt', 'merch_lat', 'merch_long', 'time_delta']
    
    target_col = 'is_fraud'

    # --- 3. Preprocessing (Scaling & Encoding) ---
    print("Preprocessing: Scaling and Encoding...")
    
    # Log transform Amount and TimeDelta to reduce skew
    df['amt'] = np.log1p(df['amt'])
    df['time_delta'] = np.log1p(df['time_delta'])
    
    # Initialize encoders/scalers
    label_encoders = {}
    
    # Encode Categorical Features
    all_cat_cols = profile_cat_cols + trans_cat_cols
    for col in all_cat_cols:
        df[col] = df[col].astype(str)
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col]) + 1 # Start from 1
        label_encoders[col] = le
        
    # Scale Numerical Features
    all_num_cols = profile_num_cols + trans_num_cols
    scaler = StandardScaler()
    df[all_num_cols] = scaler.fit_transform(df[all_num_cols])
    
    # --- 4. Sequence Generation (Full History per User) ---
    print(f"Generating Sequences (Max Len: {max_len})...")
    
    sequences = []
    
    feature_metadata = {
        'profile_cat': profile_cat_cols,
        'profile_num': profile_num_cols,
        'trans_cat': trans_cat_cols,
        'trans_num': trans_num_cols,
        'cat_counts': {col: len(label_encoders[col].classes_) + 1 for col in all_cat_cols}
    }
    
    grouped = df.groupby('cc_num')
    
    count = 0
    for user_id, group in grouped:
        # Data is already sorted
        
        # Extract data arrays
        p_cat_data = group[profile_cat_cols].values
        p_num_data = group[profile_num_cols].values
        t_cat_data = group[trans_cat_cols].values
        t_num_data = group[trans_num_cols].values
        labels_data = group[target_col].values
        
        # Truncate if longer than max_len (Take most recent)
        curr_len = len(labels_data)
        if curr_len > max_len:
            p_cat_data = p_cat_data[-max_len:]
            p_num_data = p_num_data[-max_len:]
            t_cat_data = t_cat_data[-max_len:]
            t_num_data = t_num_data[-max_len:]
            labels_data = labels_data[-max_len:]
            
        sequences.append({
            'profile_cat': p_cat_data, # (seq_len, n_prof_cat)
            'profile_num': p_num_data, # (seq_len, n_prof_num)
            'trans_cat': t_cat_data,   # (seq_len, n_trans_cat)
            'trans_num': t_num_data,   # (seq_len, n_trans_num)
            'label': labels_data       # (seq_len,)
        })
        
        count += 1
        if count % 100 == 0:
            print(f"Processed {count} users...", end='\r')
            
    print(f"\nTotal Sequences Created: {len(sequences)}")
    
    # Save
    if not os.path.exists(save_path):
        os.makedirs(save_path)
        
    with open(os.path.join(save_path, 'sequences.pkl'), 'wb') as f:
        pickle.dump(sequences, f)
        
    with open(os.path.join(save_path, 'metadata.pkl'), 'wb') as f:
        pickle.dump({
            'label_encoders': label_encoders,
            'scaler': scaler,
            'feature_metadata': feature_metadata
        }, f)
        
    return sequences, feature_metadata

if __name__ == "__main__":
    # Ensure correct path
    DATA_PATH = 'data/fraudTrain.csv'
    if os.path.exists(DATA_PATH):
        load_and_preprocess_data(DATA_PATH, seq_len=64, step_size=32)
    else:
        print(f"File not found: {DATA_PATH}")
