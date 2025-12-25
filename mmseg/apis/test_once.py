import os
import pdb
import os.path as osp
import torch
import cv2
import json
import time
import numpy as np
from torch.autograd import Variable
import torch.nn.functional as F
from torch import nn
import mmcv
from mmcv.runner import get_dist_info
from mmcv.engine import collect_results_cpu
from data.datasets.evaluation import evaluate_python
import tqdm
from config_g import save_ndarray,load_ndarray

from mmseg.datasets.tools.vis_once import LaneVis


def postprocess(output, anchor_len=10):
    # proposals_list: list([n, 35])
    proposals = output[0]
    proposals[:, 5 + 3 * anchor_len:] = F.softmax(proposals[:, 5 + 3 * anchor_len:], dim=1)   # [N, 2]
    proposals[:, 1] = proposals[:, -1]
    results = {'proposals_list': proposals.cpu().numpy()}
    return results 


def test_once(model,
              data_loader,
              eval=False,
              show=False,
              out_dir=None,
              **kwargs):
    """Test with single GPU by progressive mode.

    Args:
        model (nn.Module): Model to be tested.
        data_loader (utils.data.Dataloader): Pytorch data loader.
        show (bool): Whether show results during inference. Default: False.
        out_dir (str, optional): If specified, the results will be dumped into
            the directory to save output results.
        eval (bool): Whether to evalutate the prediction. Default: True.
    Returns:
        list: list of evaluation pre-results or list of save file names.
    """
    # when none of them is set true, return segmentation results as
    # a list of np.array.
    model.eval()
    results = []
    dataset = data_loader.dataset
    loader_indices = data_loader.batch_sampler
    print("#################")
    print(loader_indices)
    print(len(data_loader))
    prob_th=model.module.test_cfg.test_conf
    prob_th=0.1
    
    pred_dir = osp.join(out_dir, 'lane3d_prediction')
    
    print("testing model...")
    # for batch_indices, data in tqdm.tqdm(zip(loader_indices, data_loader)):
    for batch_indices, data in enumerate(data_loader):
        with torch.no_grad():
            # print(batch_indices,"------------")
            outputs = model(return_loss=False, **data)
            for output in outputs['proposals_list']:
                result = postprocess(output, anchor_len=dataset.anchor_len)
                results.append(result)
        
    dataset.format_results(results, pred_dir)
    # evaluating
    # eval = False
    
    # result, ret_dict = evaluate_python(label_path='/root/autodl-tmp/data/Openlanev2/label/raw_data',
    #                                    result_path='/root/autodl-tmp/Anchor3DLane/output/once/kitti',
    #                                    label_split_file='/root/autodl-tmp/data/Openlanev2/data_lists/val.txt',
    #                                    current_class=("Car", "Pedestrian", "Cyclist"),
    #                                    metric='R40')
    # print("Object Detection result is /n")
    # print(ret_dict)
    # print(result)
    
    if eval:
        print("evaluating results...",pred_dir)
        test_result = dataset.eval(pred_dir)
        # print("===> Evaluation on validation set: \n"
        #         "laneline F-measure {:.4} \n"
        #         "laneline Recall  {:.4} \n"
        #         "laneline Precision  {:.4} \n"
        #         "laneline Category Accuracy  {:.4} \n"
        #         "laneline x error (close)  {:.4} m\n"
        #         "laneline x error (far)  {:.4} m\n"
        #         "laneline z error (close)  {:.4} m\n"
                # "laneline z error (far)  {:.4} m\n".format(test_result['F_score'], test_result['recall'],
                #                                              test_result['precision'], test_result['cate_acc'],
                #                                              test_result['x_error_close'], test_result['x_error_far'],
                #                                              test_result['z_error_close'], test_result['z_error_far']))
        print("save test result to", osp.join(out_dir, 'evaluation_result.csv'))
        with open(osp.join(out_dir, 'evaluation_result.csv'), 'w') as f:
            f.write(test_result)

    # visualizing
    if show:
        save_dir = osp.join(out_dir, 'vis')
        mmcv.mkdir_or_exist(save_dir)
        print("visualizing results at", save_dir)
        visualizer = LaneVis(dataset)
        visualizer.visualize(os.path.join(pred_dir, 'prediction_3d.json'), gt_file = dataset.eval_file, img_dir = dataset.data_root,                                                                       save_dir = save_dir, prob_th=prob_th)
        
def test_once_multigpu(model,
                       data_loader,
                       eval=True,
                       show=False,
                       out_dir=None,
                       **kwargs):
    """Test with single GPU by progressive mode.

    Args:
        model (nn.Module): Model to be tested.
        data_loader (utils.data.Dataloader): Pytorch data loader.
        show (bool): Whether show results during inference. Default: False.
        out_dir (str, optional): If specified, the results will be dumped into
            the directory to save output results.
        eval (bool): Whether to evalutate the prediction. Default: True.
    Returns:
        list: list of evaluation pre-results or list of save file names.
    """
    # when none of them is set true, return segmentation results as
    # a list of np.array.
    rank, world_size = get_dist_info()
    tmpdir = os.path.join(out_dir, 'tmp')

    model.eval()
    results = []
    dataset = data_loader.dataset
    loader_indices = data_loader.batch_sampler

    pred_dir = osp.join(out_dir, 'lane3d_prediction')
    
    print("testing model...")
    if rank == 0:
        prog_bar = mmcv.ProgressBar(len(dataset))
    for batch_indices, data in tqdm.tqdm(zip(loader_indices, data_loader)):
        with torch.no_grad():
            outputs = model(return_loss=False, **data)
            for output in outputs['proposals_list']:
                result = postprocess(output, anchor_len=dataset.anchor_len)
                results.append(result)
        if rank == 0:
            batch_size = len(result) * world_size
            for _ in range(batch_size):
                prog_bar.update()
    results = collect_results_cpu(results, len(dataset), tmpdir)
    
    if rank == 0:
        dataset.format_results(results, pred_dir)
    else:
        return
    evaluating
    if eval:
        print("evaluating results...")
        test_result = dataset.eval(pred_dir)
        print("save test result to", osp.join(out_dir, 'evaluation_result.csv'))
        with open(osp.join(out_dir, 'evaluation_result.csv'), 'w') as f:
            f.write(test_result)

    # visualizing
    if show:
        save_dir = osp.join(out_dir, 'vis')
        mmcv.mkdir_or_exist(save_dir)
        print("visualizing results at", save_dir)
        visualizer = LaneVis(dataset)
        visualizer.visualize(os.path.join(pred_dir, 'prediction_3d.json'), gt_file = dataset.eval_file, img_dir = dataset.data_root,
                             save_dir = save_dir, prob_th=prob_th)
        