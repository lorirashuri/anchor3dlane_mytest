export_onnx=True
full=True  


change_model=True

import numpy as np
import os

def save_ndarray(array: np.ndarray, file_path: str):
    if not file_path.endswith(".npy"):
        file_path += ".npy"
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    np.save(file_path, array)
    print(f"✅ 数组已保存到: {file_path}, shape={array.shape}, dtype={array.dtype}")
    
def load_ndarray(file_path: str) -> np.ndarray:
    array = np.load(file_path)
    print(f"✅ 成功加载数组，shape={array.shape}, dtype={array.dtype}")
    return array
