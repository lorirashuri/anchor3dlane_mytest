anchor_y_steps = [  2,  5,  8,  10,  15,  20,  25,  30,  40,  50]
feat_y_steps =   [  2,  5,  8,  10,  15,  20,  25,  30,  40,  50]
anchor_len = len(anchor_y_steps)

# dataset settings
dataset_type = 'ONCEDataset'
data_root = '/root/autodl-tmp/data/Openlanev2'
img_norm_cfg = dict(
    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], to_rgb=True)
input_size = (320, 480)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', img_scale=(input_size[1], input_size[0]), keep_ratio=False),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='MaskGenerate', input_size=input_size),
    dict(type='LaneFormat'),
    dict(type='Collect', keys=['img', 'img_metas','gt_3dlanes', 'gt_project_matrix', 'mask', 'targets','image_id']),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', img_scale=(input_size[1], input_size[0]), keep_ratio=False),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='MaskGenerate', input_size=input_size),
    dict(type='LaneFormat'),
    dict(type='Collect', keys=['img', 'img_metas','gt_3dlanes', 'gt_project_matrix', 'mask', 'targets','image_id']),
]

dataset_config = dict(
    max_lanes = 8,
    input_size = input_size,
)

test_config = dict(
    side_range_l = -10,
    side_range_h = 10,
    fwd_range_l = 0,
    fwd_range_h = 50,
    height_range_l = 0,
    height_range_h = 5,
    res = 0.05,
    lane_width_x = 30,
    lane_width_y = 10,
    iou_thresh = 0.3,
    distance_thresh = 0.3,
    process_num = 10,
    score_l = 0.10,
    score_h = 1,
    score_step = 0.05,
    exp_name = 'evaluation')

data = dict(
    samples_per_gpu=32,
    workers_per_gpu=8,
    persistent_workers=True,
    train=dict(
        type=dataset_type,
        data_root=data_root,
        data_list='train.txt',
        y_steps = anchor_y_steps,
        dataset_config=dataset_config,
        pipeline=train_pipeline),
    test=dict(
        type=dataset_type,
        data_root=data_root,
        data_list='val.txt',
        dataset_config=dataset_config,
        test_config=test_config,
        y_steps=anchor_y_steps,
        test_mode=True,
        pipeline=test_pipeline),
        pin_memory=True)

# model setting
model = dict(
    type = 'Anchor3DLane',
    backbone=dict(
    type='ResNetV1c',
    depth=18,
    num_stages=4,
    out_indices=(0, 1, 2, 3),
    dilations=(1, 1, 2, 4),
    strides=(1, 2, 1, 1),
    style='pytorch'),
    pretrained = '/root/autodl-tmp/Anchor3DLane/resnet18_v1c-b5776b93.pth',
    y_steps = anchor_y_steps,
    feat_y_steps = feat_y_steps,
    anchor_cfg = dict(pitches = [5, 2, 1, 0, -1, -2, -5],
        yaws = [30, 20, 15, 10, 7, 5, 3, 1, 0, -1, -3, -5, -7, -10, -15, -20, -30],
        num_x = 45,
        start_z = -1.5),
    db_cfg = dict(
        org_h = 1020,
        org_w = 1920,
        resize_h = 320,
        # resize_h = 360,
        resize_w = 480,
        ipm_h = 208,
        ipm_w = 128,
        pitch = 3,
        cam_height = 1.55,
        crop_y = 0,
        top_view_region = [[-10, 103], [10, 103], [-10, 3], [10, 3]],
    ),
    attn_dim = 64,
    # drop_out=0.,
    # num_heads = 2,
    # dim_feedforward = 128,
    # pre_norm = False,
    
    # feat_size = (45, 60),
    feat_size = (80, 120),
    num_category = 2,
    loss_lane = dict(
        type = 'LaneLoss',
        loss_weights = dict(cls_loss = 1,
                            reg_losses_x = 1,
                            reg_losses_z = 1,
                            reg_losses_vis = 1),
        assign_cfg = dict(
            type = 'TopkAssigner',
            pos_k = 3,
            neg_k = 450,
            anchor_len = anchor_len,
            metric = 'Euclidean'
        ),
        anchor_len = anchor_len,
        anchor_steps = anchor_y_steps,
        gt_anchor_len = 50,
    ),
    train_cfg = dict(
        nms_thres = 0,
        conf_threshold = 0),
    test_cfg = dict(
        nms_thres = 2,
        conf_threshold = 0.2,
        test_conf = 0.2,
        refine_vis = True,
        vis_thresh = 0.2
    )
)

# training setting
data_shuffle = True
optimizer = dict(
    type='AdamW',
    lr=2e-4,
    weight_decay=1e-5,  # 添加权重衰减，抑制过拟合
    betas=(0.9, 0.999)  # Adam 默认参数，增强梯度平滑性
)
optimizer_config = dict(
    grad_clip=dict(max_norm=35, norm_type=2)  # 梯度裁剪，防止爆炸
)

# learning policy
lr_config = dict(
    policy='step', 
    step=[212830,239434],
    gamma=0.1,
    by_epoch=False,
    warmup='linear',  # 线性 warmup
    warmup_iters=5000,  # warmup 5000 步
    warmup_ratio=1e-3  
)

# runtime settings
runner = dict(type='IterBasedRunner', max_iters=266038)
checkpoint_config = dict(by_epoch=False, interval=26604)

log_config = dict(
    interval=10,
    hooks=[
        dict(type='TextLoggerHook', by_epoch=False),
        dict(type='TensorboardLoggerHook')
    ])

# yapf:enable
dist_params = dict(backend='nccl')
log_level = 'INFO'
load_from = None
resume_from = None
workflow = [('train', 10000000)]
cudnn_benchmark = True
fp16 = dict(loss_scale=512.)
work_dir = 'output/openlane_v2/anchor3dlane'