import os
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
import yaml

import utils
from net_stdf import MFVQE


OPT_PATH = 'option_R3_mfqev2_1G.yml'
ORIGINAL_MODEL_PATH = 'exp/STDF_Original/ckp_290000.pt'
PRUNED_MODEL_PATH = 'exp/Taylor_Ratio_0.5_finetuned/ckp_405000_full.pth'

raw_yuv_path = '/data/Datasets/MFQEv2/test/raw/BasketballDrive_1920x1080_500.yuv'
lq_yuv_path = '/data/Datasets/MFQEv2/test/HEVC/QP37/BasketballDrive_1920x1080_500.yuv'

# Test video parameters
h, w, nfs = 1080, 1920, 300


def load_config():
    if not os.path.exists(OPT_PATH):
        raise FileNotFoundError(f"Config file not found: {OPT_PATH}")
    with open(OPT_PATH, 'r') as fp:
        return yaml.load(fp, Loader=yaml.FullLoader)


def load_original_model(opts_dict, checkpoint_path, device):
    model = MFVQE(opts_dict=opts_dict['network'])
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
    if list(state_dict.keys())[0].startswith('module.'):
        new_state_dict = OrderedDict({k.replace('module.', ''): v for k, v in state_dict.items()})
        model.load_state_dict(new_state_dict)
    else:
        model.load_state_dict(state_dict)
    return model.to(device).eval()


def load_pruned_model(model_path, device):
    try:
        model = torch.load(model_path, map_location=device, weights_only=False)
    except TypeError:
        model = torch.load(model_path, map_location=device)
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        model = model.module
    return model.to(device).eval()


def prepare_video():
    lq_y = utils.import_yuv(
        seq_path=lq_yuv_path,
        h=h,
        w=w,
        tot_frm=nfs,
        start_frm=0,
        only_y=True
    )
    lq_y = lq_y.astype(np.float32) / 255.
    return lq_y


def benchmark_model(model, lq_y):
    frame_times = []

    # Warm-up
    print("Warm-up...")
    dummy = torch.randn(1, 7, h, w).cuda()
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy)
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()

    # Benchmark
    print("Benchmarking...")
    with torch.no_grad():
        for idx in range(nfs):
            idx_list = list(range(idx - 3, idx + 4))
            idx_list = np.clip(idx_list, 0, nfs - 1)

            input_data = torch.from_numpy(
                np.array([lq_y[i] for i in idx_list])
            ).unsqueeze(0).cuda()

            torch.cuda.synchronize()
            start = time.time()

            _ = model(input_data)

            torch.cuda.synchronize()
            end = time.time()

            frame_times.append(end - start)

    # Metrics
    total_time = np.sum(frame_times)
    avg_latency = np.mean(frame_times)
    std_latency = np.std(frame_times)
    fps = 1.0 / avg_latency
    gpu_mem = torch.cuda.max_memory_allocated() / 1024 ** 2

    print("\n===== RESULTS =====")
    print(f"Total time: {total_time:.4f} s")
    print(f"Average latency: {avg_latency * 1000:.3f} ms/frame")
    print(f"Latency std: {std_latency * 1000:.3f} ms")
    print(f"FPS: {fps:.2f}")
    print(f"Peak GPU memory: {gpu_mem:.2f} MB\n")

    return fps


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    opts_dict = load_config()

    lq_y = prepare_video()

    model_orig = load_original_model(opts_dict, ORIGINAL_MODEL_PATH, device)
    fps_orig = benchmark_model(model_orig, lq_y)

    del model_orig
    torch.cuda.empty_cache()

    model_pruned = load_pruned_model(PRUNED_MODEL_PATH, device)
    fps_pruned = benchmark_model(model_pruned, lq_y)

    print("===== SPEEDUP SUMMARY (TE-STDF) =====")
    print(f"Original FPS: {fps_orig:.2f}")
    print(f"Pruned FPS:   {fps_pruned:.2f}")
    print(f"Speedup:      {((fps_pruned / fps_orig) - 1) * 100:.2f}%\n")


if __name__ == '__main__':
    main()
