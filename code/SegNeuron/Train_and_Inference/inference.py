import os
import yaml
import argparse
import imageio
import numpy as np
from attrdict import AttrDict
from collections import OrderedDict
from tqdm import tqdm
import warnings
import torch
import torch.nn as nn
from inference_provider import Provider_valid
from model.Mnet import MNet

os.environ['CUDA_VISIBLE_DEVICES'] = "0"
warnings.filterwarnings("ignore")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--cfg', type=str, default='SegNeuron', help='path to config file')
    args = parser.parse_args()
    cfg_arg = args.cfg

    # If user passed a path, keep it
    if os.path.isabs(cfg_arg):
        cfg_path = cfg_arg
        print(cfg_path)
    else:
        # strip extension if user included it
        if cfg_arg.endswith('.yaml'):
            cfg_arg = cfg_arg[:-5]

        SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
        cfg_path = os.path.join(SCRIPT_DIR, 'config', cfg_arg + '.yaml') 
    print("Using config:", cfg_path)

    with open(cfg_path, 'r') as f:
        cfg = AttrDict(yaml.safe_load(f))

    # with open('./config/' + cfg_file, 'r') as f:
    # cfg = AttrDict(yaml.safe_load(f))

    #pth = "/gpfs/radev/project/kuan/ntl5/segneuron/weights/SegNeuronModel.ckpt"
    #pth = "/gpfs/radev/project/kuan/ntl5/segneuron/code/SegNeuron/Train_and_Inference/models/masked/2026-02-19--19-35-19_SegNeuron/model-400000.ckpt"
    #pth = "/gpfs/radev/project/kuan/ntl5/segneuron/code/SegNeuron/Train_and_Inference/models/2026-02-19--13-35-09_SegNeuron/model-001000.ckpt"
   # pth = "/gpfs/radev/project/kuan/ntl5/segneuron/code/SegNeuron/Train_and_Inference/models/dilated/2026-02-25--01-57-30_SegNeuron/model-002000.ckpt" 
    #bmask = bmask * (lb != 0)
    #pth = "/gpfs/radev/project/kuan/ntl5/segneuron/code/SegNeuron/Train_and_Inference/models/small_data/2026-03-03--19-50-51_SegNeuron/model-003000.ckpt"
    #pth = "/gpfs/radev/project/kuan/ntl5/segneuron/code/SegNeuron/Train_and_Inference/models/small_data/2026-03-03--16-04-17_SegNeuron/model-002000.ckpt"
    #pth = "/gpfs/radev/project/kuan/ntl5/segneuron/code/SegNeuron/Train_and_Inference/models/dilated_short/2026-02-25--02-11-39_SegNeuron/model-000500.ckpt"        
    #pth = "/gpfs/radev/project/kuan/ntl5/segneuron/code/SegNeuron/Train_and_Inference/models/2026-03-04--16-18-34_SegNeuron/model-100000.ckpt"
    pth = "/gpfs/radev/project/kuan/ntl5/segneuron/code/SegNeuron/Train_and_Inference/models/small_data/2026-03-04--16-06-04_SegNeuron/model-188000.ckpt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    model = MNet(1, kn=(32, 64, 96, 128, 256), FMU='sub').to(device)
    # model = MNet(1, kn=(32, 64, 96, 128, 256), FMU='sub').cuda()
    checkpoint = torch.load(pth, map_location=torch.device('cpu'))
    new_state_dict = OrderedDict()
    state_dict = checkpoint['model_weights']
    for k, v in state_dict.items():
        name = k.replace('module.', '') if 'module' in k else k
        new_state_dict[name] = v
    print('load mnet!')
    model.load_state_dict(new_state_dict)
    # model = model.cuda()
    model = model.to(device)

    model.eval()
    valid_provider = Provider_valid(cfg, valid_data='IONSEM')
    criterion = nn.BCELoss()
    dataloader = torch.utils.data.DataLoader(valid_provider, batch_size=1, num_workers=0,
                                             shuffle=False, drop_last=False, pin_memory=True)

    pbar = tqdm(total=len(valid_provider))
    losses_valid = []
    for k, batch in enumerate(dataloader, 0):
        inputs, target, _ = batch
        inputs = inputs.to(device)
        target = target.to(device)
        with torch.no_grad():
            pred, bound = model(inputs)
        valid_provider.add_vol(np.squeeze(pred.data.cpu().numpy()))
        valid_provider.add_bound(np.squeeze(bound.data.cpu().numpy()))
        pbar.update(1)
    pbar.close()

    out_affs = valid_provider.get_results()
    out_bounds = valid_provider.get_results_bound()

    gt_affs = valid_provider.get_gt_affs()
    gt_seg = valid_provider.get_gt_lb()
    valid_provider.reset_output()

    np.save(cfg.OUTPUT.affinities, out_affs)
    imageio.volwrite(cfg.OUTPUT.bounds, out_bounds.squeeze())
