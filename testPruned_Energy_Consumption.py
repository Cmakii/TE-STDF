import os
import os.path as op
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
import yaml
from tqdm import tqdm

import dataset
import utils
from net_stdf import MFVQE
from ops.dcn.deform_conv import ModulatedDeformConv

try:
    import pynvml
    HAS_NVML = True
except ImportError:
    HAS_NVML = False

OPT_PATH = 'option_R3_mfqev2_1G.yml'
ORIGINAL_MODEL_PATH = 'exp/STDF_Original/ckp_290000.pt'
PRUNED_MODEL_PATH = 'exp/Taylor_Ratio_0.5_finetuned/ckp_405000_full.pth'


def benchmark_efficiency(model, resolutions_to_test, num_input_channels, device, desc="Model"):
    """Benchmark GPU inference FPS, per-frame energy (J), SM clock, and power via NVML."""
    if HAS_NVML:
        pynvml.nvmlInit()
        gpu_id = torch.cuda.current_device() if device.type == 'cuda' else 0
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)

    results = {}
    model = model.to(device)
    model.eval()

    print(f"\n[Hardware Benchmark] Evaluating {desc}...")

    for (w, h) in tqdm(resolutions_to_test, ncols=100, desc="Resolutions"):
        input_tensor = torch.randn(1, num_input_channels, h, w).to(device)

        # Warm-up
        with torch.no_grad():
            for _ in range(350):
                _ = model(input_tensor)
        torch.cuda.synchronize()

        num_iterations = 100
        clock_mhz = 0
        power_w = 0.0
        start_energy = None

        if HAS_NVML:
            try:
                start_energy = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
            except pynvml.NVMLError:
                pass

        torch.cuda.synchronize()
        start_time = time.time()

        with torch.no_grad():
            for i in range(num_iterations):
                _ = model(input_tensor)

                # Sample GPU telemetry at the midpoint of steady-state execution
                if i == (num_iterations // 2) and HAS_NVML:
                    try:
                        clock_mhz = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)
                        power_w = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
                    except pynvml.NVMLError:
                        pass

        torch.cuda.synchronize()
        end_time = time.time()

        energy_per_frame_joules = 0.0
        if start_energy is not None:
            end_energy = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
            total_energy_joules = (end_energy - start_energy) / 1000.0
            energy_per_frame_joules = total_energy_joules / num_iterations

        total_time = end_time - start_time
        fps = num_iterations / total_time

        results[f"{w}x{h}"] = {
            'fps': fps,
            'energy_j': energy_per_frame_joules,
            'clock_mhz': clock_mhz,
            'power_w': power_w
        }

    if HAS_NVML:
        pynvml.nvmlShutdown()

    return results


def count_model_flops(model, input_shape, device):
    """Compute GFLOPs using forward hooks."""
    multiply_adds = True
    list_conv2d = []
    list_deformconv = []
    list_linear = []

    def conv2d_hook(self, input, output):
        batch_size, out_channels, out_h, out_w = output.size()
        kernel_ops = self.kernel_size[0] * self.kernel_size[1] * (self.in_channels / self.groups)
        flops = batch_size * out_channels * out_h * out_w * kernel_ops * (2 if multiply_adds else 1)
        if self.bias is not None:
            flops += batch_size * out_channels * out_h * out_w
        list_conv2d.append(flops)

    def deformconv_hook(self, input, output):
        batch_size, out_channels, out_h, out_w = output.size()
        kernel_ops = self.kernel_size[0] * self.kernel_size[1] * (self.in_channels / self.deformable_groups)
        flops = batch_size * out_channels * out_h * out_w * kernel_ops * (2 if multiply_adds else 1)
        if self.bias is not None:
            flops += batch_size * out_channels * out_h * out_w
        list_deformconv.append(flops)

    def linear_hook(self, input, output):
        batch_size = input[0].size(0) if input[0].dim() == 2 else 1
        weight_ops = self.weight.nelement() * (2 if multiply_adds else 1)
        flops = batch_size * weight_ops
        list_linear.append(flops)

    def register_hooks(net):
        children = list(net.children())
        if not children:
            if isinstance(net, nn.Conv2d) or isinstance(net, nn.ConvTranspose2d):
                net.register_forward_hook(conv2d_hook)
            elif isinstance(net, ModulatedDeformConv):
                net.register_forward_hook(deformconv_hook)
            elif isinstance(net, nn.Linear):
                net.register_forward_hook(linear_hook)
            return
        for c in children:
            register_hooks(c)

    register_hooks(model)

    C, H, W = input_shape
    input_tensor = torch.rand(1, C, H, W).to(device)
    model = model.to(device)
    _ = model(input_tensor)

    total_flops = sum(list_conv2d) + sum(list_deformconv) + sum(list_linear)
    return total_flops / 1e9


def load_config():
    if not os.path.exists(OPT_PATH):
        raise FileNotFoundError(f"Config file not found: {OPT_PATH}")
    with open(OPT_PATH, 'r') as fp:
        return yaml.load(fp, Loader=yaml.FullLoader)


def load_original_model(opts_dict, checkpoint_path, device):
    print(f"\n[1/2] Loading Original STDF: {checkpoint_path}")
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
    print(f"\n[2/2] Loading Pruned Model: {model_path}")
    try:
        model = torch.load(model_path, map_location=device, weights_only=False)
    except TypeError:
        model = torch.load(model_path, map_location=device)
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        model = model.module
    return model.to(device).eval()


def evaluate_dataset(model, loader, device, criterion, unit, desc, radius):
    per_aver_dict = {}
    input_aver_dict = {}
    name_vid_dict = {}
    pbar = tqdm(total=len(loader), ncols=100, desc=desc)

    with torch.no_grad():
        for val_data in loader:
            gt_data = val_data['gt'].to(device)
            lq_data = val_data['lq'].to(device)

            if 'index_vid' in val_data:
                idx = val_data['index_vid']
                index_vid = idx.item() if idx.numel() == 1 else idx[0].item()
                names = val_data['name_vid']
                name_vid = names[0] if isinstance(names, list) else names
            else:
                index_vid = 0
                name_vid = "Unknown"

            if index_vid not in per_aver_dict:
                per_aver_dict[index_vid] = utils.Counter()
                input_aver_dict[index_vid] = utils.Counter()
                name_vid_dict[index_vid] = str(name_vid)

            b, _, c, _, _ = lq_data.shape
            input_data = torch.cat([lq_data[:, :, i, ...] for i in range(c)], dim=1)
            enhanced_data = model(input_data)

            batch_perf = np.mean([criterion(enhanced_data[i], gt_data[i]) for i in range(b)])
            batch_input = np.mean([criterion(lq_data[i, radius, ...], gt_data[i]) for i in range(b)])

            per_aver_dict[index_vid].accum(volume=batch_perf)
            input_aver_dict[index_vid].accum(volume=batch_input)
            pbar.update()

    pbar.close()

    results = {}
    for idx in per_aver_dict.keys():
        results[idx] = {
            'name': name_vid_dict[idx],
            'psnr_out': per_aver_dict[idx].get_ave(),
            'psnr_in': input_aver_dict[idx].get_ave()
        }
    return results


def main():
    opts_dict = load_config()
    model_dir = os.path.dirname(PRUNED_MODEL_PATH)
    log_path = op.join(model_dir, "telemetry_benchmark_report.txt")
    log_fp = open(log_path, 'w')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    radius = opts_dict['network']['radius']
    unit = opts_dict['test']['criterion']['unit']
    criterion = utils.PSNR()

    test_ds_type = opts_dict['dataset']['test']['type']
    test_ds_cls = getattr(dataset, test_ds_type)
    test_ds = test_ds_cls(opts_dict=opts_dict['dataset']['test'], radius=radius)
    test_loader = utils.create_dataloader(dataset=test_ds, opts_dict=opts_dict, sampler=None, phase='val')

    print(f"\n{'=' * 40}\nSTARTING FULL BENCHMARK & TELEMETRY\n{'=' * 40}")

    model_orig = load_original_model(opts_dict, ORIGINAL_MODEL_PATH, device)
    model_pruned = load_pruned_model(PRUNED_MODEL_PATH, device)

    # 1. Hardware telemetry (FPS, energy, clock, power)
    in_nc = opts_dict['network']['stdf']['in_nc']
    num_input_channels = in_nc * (2 * radius + 1)

    resolutions_to_test = [
        (416, 240),
        (832, 480),
        (1280, 720),
        (1920, 1080),
        (2560, 1600)
    ]

    bench_orig = benchmark_efficiency(model_orig, resolutions_to_test, num_input_channels, device, "Original")
    bench_prun = benchmark_efficiency(model_pruned, resolutions_to_test, num_input_channels, device, "Pruned")

    perf_report = f"\n{'=' * 20} HARDWARE PERFORMANCE (NVML Telemetry) {'=' * 20}\n"
    perf_report += f"{'Resolution':<12} | {'FPS Orig':<9} | {'FPS Prun':<9} | {'Gain':<8} | {'En. Orig':<9} | {'En. Prun':<9} | {'Save':<8} | {'Clk O/P (MHz)':<15} | {'Pwr O/P (W)'}\n"
    perf_report += f"{'-' * 115}\n"

    for res in bench_orig.keys():
        fps_o = bench_orig[res]['fps']
        fps_p = bench_prun[res]['fps']
        gain_fps = ((fps_p / fps_o) - 1) * 100

        en_o = bench_orig[res]['energy_j']
        en_p = bench_prun[res]['energy_j']

        if en_o > 0:
            save_en = ((en_o - en_p) / en_o) * 100
            en_o_str = f"{en_o:.4f}"
            en_p_str = f"{en_p:.4f}"
            save_str = f"{save_en:+.1f}%"
        else:
            en_o_str = "N/A"
            en_p_str = "N/A"
            save_str = "N/A"

        clk_o = bench_orig[res]['clock_mhz']
        clk_p = bench_prun[res]['clock_mhz']
        clk_str = f"{clk_o} / {clk_p}"

        pwr_o = bench_orig[res]['power_w']
        pwr_p = bench_prun[res]['power_w']
        pwr_str = f"{pwr_o:.0f} / {pwr_p:.0f}"

        perf_report += f"{res:<12} | {fps_o:<9.2f} | {fps_p:<9.2f} | {gain_fps:>+7.2f}% | {en_o_str:<9} | {en_p_str:<9} | {save_str:<8} | {clk_str:<15} | {pwr_str}\n"

    print(perf_report)
    log_fp.write(perf_report)

    # 2. Computational cost (GFLOPs & parameters)
    flops_report = f"\n{'=' * 20} COMPUTATIONAL COST ANALYSIS (GFLOPs) {'=' * 20}\n"
    flops_report += f"{'Resolution':<15} | {'Original':<12} | {'Pruned':<12} | {'Reduction':<12}\n"
    flops_report += f"{'-' * 60}\n"

    for (w, h) in resolutions_to_test:
        flops_o = count_model_flops(model_orig, (num_input_channels, h, w), device)
        flops_p = count_model_flops(model_pruned, (num_input_channels, h, w), device)
        reduction = (1 - flops_p / flops_o) * 100

        res_str = f"{w}x{h}"
        flops_report += f"{res_str:<15} | {flops_o:<12.2f} | {flops_p:<12.2f} | {reduction:<11.2f}%\n"

    params_o = sum(p.numel() for p in model_orig.parameters()) / 1e6
    params_p = sum(p.numel() for p in model_pruned.parameters()) / 1e6
    param_red = (1 - params_p / params_o) * 100

    flops_report += f"{'-' * 60}\n"
    flops_report += f"{'Params (M)':<15} | {params_o:<12.4f} | {params_p:<12.4f} | {param_red:<11.2f}%\n"

    print(flops_report)
    log_fp.write(flops_report)

    # 3. Video quality evaluation (PSNR)
    res_orig = evaluate_dataset(model_orig, test_loader, device, criterion, unit, "Eval Original", radius)
    del model_orig
    torch.cuda.empty_cache()

    res_pruned = evaluate_dataset(model_pruned, test_loader, device, criterion, unit, "Eval Pruned", radius)

    vid_msg = f"\n\n{'=' * 20} QUALITY ANALYSIS (PSNR) {'=' * 20}\n"
    vid_msg += f"{'Video Name':<25} | {'Input':<8} | {'Orig Gain':<10} | {'Pruned Gain':<11} | {'Diff':<10}\n"
    vid_msg += f"{'-' * 85}\n"

    total_gain_orig = 0
    total_gain_prun = 0
    total_input = 0

    for idx in res_orig.keys():
        name = res_orig[idx]['name']
        p_in = res_orig[idx]['psnr_in']
        p_out_orig = res_orig[idx]['psnr_out']
        p_out_prun = res_pruned[idx]['psnr_out']

        gain_orig = p_out_orig - p_in
        gain_prun = p_out_prun - p_in
        diff = gain_prun - gain_orig

        total_input += p_in
        total_gain_orig += gain_orig
        total_gain_prun += gain_prun

        vid_msg += f"{name:<25} | {p_in:<8.3f} | +{gain_orig:<9.3f} | +{gain_prun:<10.3f} | {diff:<10.3f}\n"

    num_videos = len(res_orig)
    avg_input = total_input / num_videos
    avg_gain_orig = total_gain_orig / num_videos
    avg_gain_prun = total_gain_prun / num_videos
    avg_diff = avg_gain_prun - avg_gain_orig

    vid_msg += f"{'-' * 85}\n"
    vid_msg += f"{'GLOBAL AVERAGE':<25} | {avg_input:<8.3f} | +{avg_gain_orig:<9.3f} | +{avg_gain_prun:<10.3f} | {avg_diff:<10.3f}\n"

    print(vid_msg)
    log_fp.write(vid_msg)
    log_fp.close()

    print(f"\nFull report saved to: {log_path}")


if __name__ == '__main__':
    main()
