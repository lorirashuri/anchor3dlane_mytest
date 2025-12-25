#!/bin/bash

# 激活Conda环境
source activate lane3d

# 进入项目目录
cd /root/autodl-tmp/Anchor3DLane

# 设置Python环境变量
export PYTHONPATH=$PYTHONPATH:/root/autodl-tmp/Anchor3DLane

# 执行测试命令
# python tools/test.py \
#   configs/openlane/anchor3dlane.py \
#   output/openlane/anchor3dlane/iter_9500.pth \
#   --show-dir appollo-output2/ \
#   --show 
  
# python tools/test.py \
#     /root/autodl-tmp/Anchor3DLane/configs/once/anchor3dlane_change.py \
#     /root/autodl-tmp/Anchor3DLane/output/once_2/anchor3dlane/iter_59350.pth \
#     --show-dir /root/autodl-tmp/Anchor3DLane/once-output2/ \
#     --show
    
python tools/test.py \
    /root/autodl-tmp/Anchor3DLane/configs/once/anchor3dlane_openlane2.py \
    /root/autodl-tmp/Anchor3DLane/output/openlane_v2/anchor3dlane/iter_118825.pth \
    --show-dir /root/autodl-tmp/Anchor3DLane/openlanev2-output/ \
    --show