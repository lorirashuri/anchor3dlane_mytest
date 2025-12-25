#!/bin/bash

# 激活Conda环境
source activate lane3d

# 进入项目目录
cd /root/autodl-tmp/Anchor3DLane

# 设置Python环境变量
export PYTHONPATH=$PYTHONPATH:/root/autodl-tmp/Anchor3DLane

# 执行测试命令
# python ./tools/pytorch2onnx.py \
#   /root/autodl-tmp/Anchor3DLane/configs/once/anchor3dlane.py \
#   --checkpoint /root/autodl-tmp/Anchor3DLane/output/once_2/anchor3dlane/iter_59350.pth \
#   --output-file ./onnx_model/full_59350.onnx \
#   --input-img /root/autodl-tmp/data/ONCE/raw_data/000028/cam01/1616102048799.jpg

python ./tools/pytorch2onnx.py \
  /root/autodl-tmp/Anchor3DLane/configs/once/anchor3dlane_openlane2.py \
  --checkpoint /root/autodl-tmp/Anchor3DLane/output/av2_once_mix.pth \
  --output-file ./onnx_model/once_full.onnx \
  --input-img /root/autodl-tmp/data/Openlanev2/raw_data/00005/cam01/315969563849927217.jpg