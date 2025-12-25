import pickle
import sys
sys.path.insert(0, '/root/autodl-tmp/Anchor3DLane')  # 添加你的项目路径

# 从你的数据列表中读取第一个样本的anno_file路径
data_root = '/root/autodl-tmp/data/Openlanev2'
with open(f'{data_root}/data_lists/train.txt', 'r') as f:
    first_id = f.readline().strip()
    if first_id.startswith('/'):
        first_id = first_id[1:]
    pkl_path = f'{data_root}/cache_dense/{first_id.replace(".jpg", ".pkl")}'

print(f"查看文件: {pkl_path}")
with open(pkl_path, 'rb') as f:
    data = pickle.load(f)
    print("=== PKL文件包含的键 ===")
    for key in data.keys():
        print(f"'{key}': {type(data[key])}, 形状/长度: {data[key].shape if hasattr(data[key], 'shape') else len(data[key])}")
    print("\n=== 完整内容（前几个元素示例）===")
    for key, value in data.items():
        print(f"{key}: {value}")