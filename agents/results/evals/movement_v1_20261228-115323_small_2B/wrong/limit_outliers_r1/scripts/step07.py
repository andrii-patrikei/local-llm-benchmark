import numpy as np

with np.load("movement_dev.npz") as f:
    print("Keys:", list(f.keys()))
    
    # Access the data properly
    data_rqa = f['X_rqa']
    print(f"X_rqa shape: {data_rqa.shape}")
    
    y_rqa = f['y']
    print(f"y_rqa shape: {y_rqa.shape}")
    
    child_rqa = f['child']
    print(f"child_rqa type: {type(child_rqa)}, length: {len(child_rqa)}")