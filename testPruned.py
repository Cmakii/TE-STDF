import os
import os.path as op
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

OPT_PATH = 'option_R3_mfqev2_1G.yml'
PRUNED_MODEL_PATH = 'exp/Taylor_Ratio_0.5_finetuned/ckp_405000_full.pth'


def print_layer_channels(model, model_name):
    """Print input and output channel counts for convolutional layers in the STDF module."""
    print(f"\n{'=' * 15} STDF MODULE CHANNELS - {model_name} {'=' * 15}")
    print(f"{'Layer Name':<25} | {'In Channels':<12} | {'Out Channels':<12}")
    print("-" * 55)

    if hasattr(model, 'ffnet'):
        for name, module in model.ffnet.named_modules():
            if isinstance(module, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
                print(f"{name:<25} | {module.in_channels:<12} | {module.out_channels:<12}")
    else:
        print("Module 'ffnet' not found.")
    print("-" * 55 + "\n")


def count_model_flops(model, input_shape, device):
    """Compute detailed GFLOPs via forward hooks (Conv2d, ConvTranspose2d, DeformConv, Linear, activations)."""
    multiply_adds = True
    list_flops = []

    def conv2d_hook(self, input, output):
        batch_size = input[0].size(0)
        in_h, in_w = input[0].size(2), input[0].size(3)
        out_h, out_w = output.size(2), output.size(3)

        if isinstance(self, nn.ConvTranspose2d):
            kernel_ops = self.kernel_size[0] * self.kernel_size[1] * (self.out_channels / self.groups)
            flops = batch_size * self.in_channels * in_h * in_w * kernel_ops * (2 if multiply_adds else 1)
        else:
            kernel_ops = self.kernel_size[0] * self.kernel_size[1] * (self.in_channels / self.groups)
            flops = batch_size * self.out_channels * out_h * out_w * kernel_ops * (2 if multiply_adds else 1)

        if self.bias is not None:
            flops += batch_size * self.out_channels * out_h * out_w

        list_flops.append(flops)

    def deformconv_hook(self, input, output):
        batch_size, out_channels, out_h, out_w = output.size()
        in_channels = self.in_channels
        k_h, k_w = self.kernel_size

        kernel_ops = k_h * k_w * (in_channels / self.groups)
        conv_flops = batch_size * out_channels * out_h * out_w * kernel_ops * (2 if multiply_adds else 1)
        interpolation_flops = batch_size * in_channels * out_h * out_w * (k_h * k_w) * 7
        mask_flops = batch_size * in_channels * out_h * out_w * (k_h * k_w)

        flops = conv_flops + interpolation_flops + mask_flops

        if self.bias is not None:
            flops += batch_size * out_channels * out_h * out_w

        list_flops.append(flops)

    def linear_hook(self, input, output):
        batch_size = input[0].size(0) if input[0].dim() == 2 else 1
        weight_ops = self.weight.nelement() * (2 if multiply_adds else 1)
        flops = batch_size * weight_ops

        if self.bias is not None:
            flops += self.bias.nelement() * batch_size

        list_flops.append(flops)

    def relu_hook(self, input, output):
        list_flops.append(output.numel())

    def sigmoid_hook(self, input, output):
        list_flops.append(output.numel() * 4)

    handles = []

    def register_hooks(net):
        children = list(net.children())
        if not children:
            if isinstance(net, (nn.Conv2d, nn.ConvTranspose2d)):
                handles.append(net.register_forward_hook(conv2d_hook))
            elif isinstance(net, ModulatedDeformConv):
                handles.append(net.register_forward_hook(deformconv_hook))
            elif isinstance(net, nn.Linear):
                handles.append(net.register_forward_hook(linear_hook))
            elif isinstance(net, nn.ReLU):
                handles.append(net.register_forward_hook(relu_hook))
            elif isinstance(net, nn.Sigmoid):
                handles.append(net.register_forward_hook(sigmoid_hook))
            return
        for c in children:
            register_hooks(c)

    register_hooks(model)

    C, H, W = input_shape
    input_tensor = torch.rand(1, C, H, W).to(device)
    model = model.to(device)
    _ = model(input_tensor)

    for handle in handles:
        handle.remove()

    total_flops = sum(list_flops)
    return total_flops / 1e9


def load_config():
    if not os.path.exists(OPT_PATH):
        raise FileNotFoundError(f"Config file not found: {OPT_PATH}")
    with open(OPT_PATH, 'r') as fp:
        return yaml.load(fp, Loader=yaml.FullLoader)


def load_pruned_model(model_path, device):
    print(f"\nLoading Pruned Model: {model_path}")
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
    log_path = op.join(model_dir, "pruned_evaluation_report.txt")
    log_fp = open(log_path, 'w')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    radius = opts_dict['network']['radius']
    unit = opts_dict['test']['criterion']['unit']
    criterion = utils.PSNR()

    test_ds_type = opts_dict['dataset']['test']['type']
    test_ds_cls = getattr(dataset, test_ds_type)
    test_ds = test_ds_cls(opts_dict=opts_dict['dataset']['test'], radius=radius)
    test_loader = utils.create_dataloader(dataset=test_ds, opts_dict=opts_dict, sampler=None, phase='val')

    print(f"\n{'=' * 40}\nSTARTING PRUNED MODEL EVALUATION\n{'=' * 40}")

    model_pruned = load_pruned_model(PRUNED_MODEL_PATH, device)

    print_layer_channels(model_pruned, "PRUNED MODEL (TE-STDF)")

    print("=" * 10 + " PRUNED MODEL " + "=" * 10)
    print(model_pruned, "\n")

    # Compute detailed GFLOPs across target resolutions (width, height)
    in_nc = opts_dict['network']['stdf']['in_nc']
    num_input_channels = in_nc * (2 * radius + 1)

    resolutions_to_test = [
        (416, 240),
        (832, 480),
        (1280, 720),
        (1920, 1080),
        (2560, 1600)
    ]

    flops_report = f"\n{'=' * 20} COMPUTATIONAL COST ANALYSIS (GFLOPs) {'=' * 20}\n"
    flops_report += f"{'Resolution':<15} | {'Pruned GFLOPs':<15}\n"
    flops_report += f"{'-' * 35}\n"

    for (w, h) in resolutions_to_test:
        flops_p = count_model_flops(model_pruned, (num_input_channels, h, w), device)
        res_str = f"{w}x{h}"
        flops_report += f"{res_str:<15} | {flops_p:<15.2f}\n"

    params_p = sum(p.numel() for p in model_pruned.parameters()) / 1e6

    flops_report += f"{'-' * 35}\n"
    flops_report += f"{'Params (M)':<15} | {params_p:<15.4f}\n"

    print(flops_report)
    log_fp.write(flops_report)

    # Evaluate PSNR quality on test dataset
    res_pruned = evaluate_dataset(model_pruned, test_loader, device, criterion, unit, "Eval Pruned", radius)

    vid_msg = f"\n\n{'=' * 20} QUALITY ANALYSIS (PSNR) {'=' * 20}\n"
    vid_msg += f"{'Video Name':<25} | {'Input':<8} | {'Pruned Out':<10} | {'Pruned Gain':<11}\n"
    vid_msg += f"{'-' * 60}\n"

    total_gain_prun = 0
    total_input = 0
    total_out_prun = 0

    for idx in res_pruned.keys():
        name = res_pruned[idx]['name']
        p_in = res_pruned[idx]['psnr_in']
        p_out_prun = res_pruned[idx]['psnr_out']

        gain_prun = p_out_prun - p_in

        total_input += p_in
        total_out_prun += p_out_prun
        total_gain_prun += gain_prun

        vid_msg += f"{name:<25} | {p_in:<8.3f} | {p_out_prun:<10.3f} | +{gain_prun:<11.3f}\n"

    num_videos = len(res_pruned)
    avg_input = total_input / num_videos
    avg_out_prun = total_out_prun / num_videos
    avg_gain_prun = total_gain_prun / num_videos

    vid_msg += f"{'-' * 60}\n"
    vid_msg += f"{'GLOBAL AVERAGE':<25} | {avg_input:<8.3f} | {avg_out_prun:<10.3f} | +{avg_gain_prun:<11.3f}\n"

    print(vid_msg)
    log_fp.write(vid_msg)
    log_fp.close()

    print(f"\nFull report saved to: {log_path}")


if __name__ == '__main__':
    main()
