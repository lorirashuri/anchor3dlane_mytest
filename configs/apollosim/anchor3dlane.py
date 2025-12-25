# KITTI for Monoflex setting
PATHS_CATALOG = "/home2/wr21125091/Anchor3DLane2/config/paths_catalog.py"
DATASETS =dict(
    DETECT_CLASSES=("Car", "Pedestrian", "Cyclist"),
    TRAIN=("kitti_train",),
    TEST=("kitti_train",),
    TRAIN_SPLIT="train",
    TEST_SPLIT="val",
    USE_RIGHT_IMAGE=False,
    CONSIDER_OUTSIDE_OBJS=True,
    FILTER_ANNO_ENABLE=True,
    FILTER_ANNOS = [0.9, 20],
    MAX_OBJECTS = 40,
    MIN_RADIUS = 0.0,
    MAX_RADIUS = 0.0,
    CENTER_RADIUS_RATIO = 0.1
)

DATALOADER = dict(
    NUM_WORKERS=4,
    SIZE_DIVISIBILITY = 0,
    ASPECT_RATIO_GROUPING = False,

)

INPUT = dict(
    TO_BGR = False,
    PIXEL_MEAN=[0.485, 0.456, 0.406],
    PIXEL_STD=[0.229, 0.224, 0.225],
    # Size of the smallest side of the image during training
    HEIGHT_TRAIN = 384,
    # Maximum size of the side of the image during training
    WIDTH_TRAIN = 1280,
    # Size of the smallest side of the image during testing
    HEIGHT_TEST=384,
    # Maximum size of the side of the image during testing
    WIDTH_TEST=1280,

    HEATMAP_CENTER='3D',
    AUG_PARAMS=[[0.5]],

    ORIENTATION='multi-bin',
    MODIFY_ALPHA=False,

    ORIENTATION_BIN_SIZE=4,
    APPROX_3D_CENTER='intersect',

    ADJUST_BOUNDARY_HEATMAP=True,
    KEYPOINT_VISIBLE_MODIFY=True,
    USE_APPROX_CENTER=False,
    ADJUST_DIM_HEATMAP = False,
    HEATMAP_RATIO = 0.5,
    ELLIP_GAUSSIAN = False,
    IGNORE_DONT_CARE = False,
)

MODEL = dict(
    INPLACE_ABN=True,
    BACKBONE=dict(
        CONV_BODY = "dla34",
        # Add StopGrad at a specified stage so the bottom layers are frozen
        FREEZE_CONV_BODY_AT = 0,
        # Normalization for backbone
        DOWN_RATIO = 4
    ),
    HEAD=dict(
        REGRESSION_HEADS=[['2d_dim'], ['3d_offset'], ['corner_offset'], ['corner_uncertainty'], ['3d_dim'],
                   ['ori_cls', 'ori_offset'], ['depth'], ['depth_uncertainty']],
        REGRESSION_CHANNELS=[[4, ], [2, ], [20], [3], [3, ], [8, 8], [1, ], [1, ]],

        ENABLE_EDGE_FUSION=True,
        TRUNCATION_OUTPUT_FUSION='add',
        EDGE_FUSION_NORM='BN',
        TRUNCATION_OFFSET_LOSS='log',

        BN_MOMENTUM=0.1,
        USE_NORMALIZATION="BN",
        LOSS_TYPE=["Penalty_Reduced_FocalLoss", "L1", "giou", "L1"],

        MODIFY_INVALID_KEYPOINT_DEPTH=True,
        CORNER_LOSS_DEPTH='soft_combine',
        LOSS_NAMES=['hm_loss', 'bbox_loss', 'depth_loss', 'offset_loss', 'orien_loss', 'dims_loss', 'corner_loss',
             'keypoint_loss', 'keypoint_depth_loss', 'trunc_offset_loss', 'weighted_avg_depth_loss'],
        LOSS_UNCERTAINTY=[True, True, False, True, True, True, True, True, False, True, True],
        INIT_LOSS_WEIGHT=[1, 1, 1, 0.5, 1, 1, 0.2, 1.0, 0.2, 0.1, 0.2],

        CENTER_MODE='max',
        HEATMAP_TYPE='centernet',
        DIMENSION_REG=['exp', True, False],
        USE_UNCERTAINTY=False,
        DEPTH_MODE='inv_sigmoid',
        OUTPUT_DEPTH='soft',
        DIMENSION_WEIGHT=[1, 1, 1],
        UNCERTAINTY_INIT=True,
        REDUCE_LOSS_NORM=True,
        USE_SYNC_BN=True,

        DIMENSION_MEAN=((3.8840, 1.5261, 1.6286),
                        (0.8423, 1.7607, 0.6602),
                        (1.7635, 1.7372, 0.5968)),

        DIMENSION_STD=((0.4259, 0.1367, 0.1022),
                       (0.2349, 0.1133, 0.1427),
                       (0.1766, 0.0948, 0.1242)),

    )

)

SOLVER=dict(
    OPTIMIZER='adamw',
    BASE_LR=3e-4,
    WEIGHT_DECAY=1e-5,
    LR_WARMUP=False,
    WARMUP_STEPS=2000,
    # for 1 GPU
    LR_DECAY=0.1,
    EVAL_AND_SAVE_EPOCH=True,
    EVAL_EPOCH_INTERVAL=1,
    SAVE_CHECKPOINT_EPOCH_INTERVAL=2,
    MAX_EPOCHS=100,
    DECAY_EPOCH_STEPS=[80, 90],
    IMS_PER_BATCH=8,
    EVAL_INTERVAL=1000
)


TEST = dict(
    IMS_PER_BATCH=1,
    UNCERTAINTY_AS_CONFIDENCE=True,
    DETECTIONS_THRESHOLD=0.2,
    METRIC=['R40']
)

OUTPUT_DIR = "./output/toy_experiments"



# Anchor3DLane data setting
dataset_type = 'APOLLOSIMDataset'
data_root = '/home2/wr21125091/Anchor3DLane2/data/Apollosim'
split = 'standard'
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
input_size = (384, 1280)

feat_y_steps = [5,  10,  15,  20,  30,  40,  50,  60,  80,  100]
anchor_y_steps = [5,  10,  15,  20,  30,  40,  50,  60,  80,  100]
anchor_len = len(anchor_y_steps)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', img_scale=(input_size[1], input_size[0]), keep_ratio=False),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='MaskGenerate', input_size=input_size),
    dict(type='LaneFormat'),
    dict(type='Collect', keys=['img', 'img_metas', 'gt_3dlanes', 'gt_project_matrix', 'mask']),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', img_scale=(input_size[1], input_size[0]), keep_ratio=False),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='MaskGenerate', input_size=input_size),
    dict(type='LaneFormat'),
    dict(type='Collect', keys=['img', 'img_metas', 'gt_3dlanes', 'gt_project_matrix', 'mask']),
]

dataset_config = dict(
    max_lanes = 7,
    input_size = input_size,
)

data = dict(
    samples_per_gpu=8,
    workers_per_gpu=4,
    train=dict(
        type=dataset_type,
        data_root=data_root,
        data_list='train.txt',
        y_steps=anchor_y_steps,
        dataset_config=dataset_config,
        split=split,
        pipeline=train_pipeline),
    test=dict(
        type=dataset_type,
        data_root=data_root,
        data_list='test.txt',
        dataset_config=dataset_config,
        y_steps=anchor_y_steps,
        split=split,
        pipeline=test_pipeline,
        test_mode=True))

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
    pretrained = '/home2/wr21125091/Anchor3DLane2/resnet18_v1c-b5776b93.pth',
    y_steps = anchor_y_steps,
    feat_y_steps = feat_y_steps,
    anchor_cfg = dict(pitches = [5, 2, 1, 0, -1, -2, -5],
        yaws = [30, 20, 15, 10, 7, 5, 3, 1, 0, -1, -3, -5, -7, -10, -15, -20, -30],
        num_x = 45, distances=[3,]),
    db_cfg = dict(
        org_h = 1080,
        org_w = 1920,
        # resize_h = 360,
        resize_h = 384,
        resize_w = 480,
        ipm_h = 208,
        ipm_w = 128,
        pitch = 3,
        cam_height = 1.55,
        crop_y = 0,
        K = [[2015., 0., 960.], [0., 2015., 540.], [0., 0., 1.]],
        top_view_region = [[-10, 103], [10, 103], [-10, 3], [10, 3]],
        max_2dpoints = 10,
    ),
    attn_dim = 64,
    iter_reg = 0,
    # drop_out=0.,
    # num_heads = 2,
    # dim_feedforward = 128,
    # pre_norm = False,
    # feat_size = (45, 60),
    feat_size = (96, 120),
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
        anchor_steps=anchor_y_steps,
    ),
    train_cfg = dict(
        nms_thres = 0,
        conf_threshold = 0),
    test_cfg = dict(
        nms_thres = 2,
        conf_threshold = 0.5,
        test_conf = 0.7,
        refine_vis = True,
        vis_thresh = 0.5
    )
)

# training setting
data_shuffle = True
optimizer = dict(type='AdamW', lr=1e-5, weight_decay=1e-5,)
optimizer_config = dict()

# learning policy
lr_config = dict(policy='step', step=[45000,], by_epoch=False)

# runtime settings
runner = dict(type='IterBasedRunner', max_iters=50000)
checkpoint_config = dict(by_epoch=False, interval=2500)

log_config = dict(
    interval=10,
    hooks=[
        dict(type='TextLoggerHook', by_epoch=False),
        dict(type='TensorboardLoggerHook')
    ])
dist_params = dict(backend='nccl')
log_level = 'INFO'
load_from = None
resume_from = None
workflow = [('train', 10000000)]
workflow_monoflex = [('train', 10000000)]
cudnn_benchmark = True
work_dir = 'output/apollosim/anchor3dlane'

