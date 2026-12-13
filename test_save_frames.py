import os
import os.path as op
from collections import OrderedDict

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms.functional as F
import yaml
from tqdm import tqdm

import dataset
import utils
from net_stdf import MFVQE
from ops.dcn.deform_conv import ModulatedDeformConv

OPT_PATH = 'option_R3_mfqev2_1G.yml'
ORIGINAL_MODEL_PATH = 'exp/STDF_Original/ckp_290000.pt'
PRUNED_MODEL_PATH = 'exp/Taylor_Ratio_0.5_finetuned/ckp_405000_full.pth'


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


def evaluate_dataset(model, loader, device, criterion, unit, desc, radius, save_dir=None):
    """Evaluate PSNR across the test set and optionally export RAW/HEVC/enhanced frames."""
    per_aver_dict = {}
    input_aver_dict = {}
    name_vid_dict = {}
    pbar = tqdm(total=len(loader), ncols=100, desc=desc)

    video_name_tracker = ""
    frame_idx = 0

    with torch.no_grad():
        for val_data in loader:
            has_color = isinstance(val_data['gt'], (list, tuple))

            if has_color:
                gt_data = val_data['gt'][0].to(device)
                gt_U = val_data['gt'][1].to(device)
                gt_V = val_data['gt'][2].to(device)

                lq_data = val_data['lq'][0].to(device)
                lq_U = val_data['lq'][1].to(device)
                lq_V = val_data['lq'][2].to(device)
            else:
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

            video_name = name_vid.split(".")[0]
            if video_name != video_name_tracker:
                video_name_tracker = video_name
                frame_idx = 0

            if index_vid not in per_aver_dict:
                per_aver_dict[index_vid] = utils.Counter()
                input_aver_dict[index_vid] = utils.Counter()
                name_vid_dict[index_vid] = str(name_vid)

            b, _, c, h, w = lq_data.shape
            input_data = torch.cat([lq_data[:, :, i, ...] for i in range(c)], dim=1)

            # Split frames wider than 1080p horizontally to avoid GPU OOM
            if w <= 1920:
                enhanced_data = model(input_data)
            else:
                enhanced_data1 = model(input_data[:, :, :, :w // 2].contiguous())
                enhanced_data1 = enhanced_data1.to('cpu')

                enhanced_data2 = model(input_data[:, :, :, w // 2:].contiguous())

                enhanced_data1 = enhanced_data1.to('cuda')
                enhanced_data = torch.cat([enhanced_data1, enhanced_data2], -1)

            batch_perf = np.mean([criterion(enhanced_data[i], gt_data[i]) for i in range(b)])
            batch_input = np.mean([criterion(lq_data[i, radius, ...], gt_data[i]) for i in range(b)])

            per_aver_dict[index_vid].accum(volume=batch_perf)
            input_aver_dict[index_vid].accum(volume=batch_input)

            # Export visual comparison frames (RAW, HEVC, Original/Pruned)
            if save_dir is not None:
                gt_dir = op.join(save_dir, "RAW", video_name)
                lq_dir = op.join(save_dir, "HEVC", video_name)
                enh_dir = op.join(save_dir, desc.replace(" ", "_"), video_name)

                os.makedirs(gt_dir, exist_ok=True)
                os.makedirs(lq_dir, exist_ok=True)
                os.makedirs(enh_dir, exist_ok=True)

                for j in range(b):
                    frame_name = f"{video_name}_{frame_idx:04d}.png"

                    if has_color:
                        # 1. Ground truth (RGB)
                        gtY_np = (gt_data[j].squeeze().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                        gtY_np = np.expand_dims(gtY_np, 2)

                        gtU_pil = F.to_pil_image(gt_U[j].squeeze().cpu().numpy().astype(np.uint8))
                        gtU_np = np.expand_dims(np.array(torchvision.transforms.Resize((h, w))(gtU_pil)), 2)

                        gtV_pil = F.to_pil_image(gt_V[j].squeeze().cpu().numpy().astype(np.uint8))
                        gtV_np = np.expand_dims(np.array(torchvision.transforms.Resize((h, w))(gtV_pil)), 2)

                        gt_image = np.concatenate((gtY_np, gtU_np, gtV_np), 2)
                        gt_rgb = cv2.cvtColor(gt_image, cv2.COLOR_YCrCb2RGB)

                        # 2. Compressed HEVC input (RGB)
                        lqY_np = (lq_data[j, radius].squeeze().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                        lqY_np = np.expand_dims(lqY_np, 2)

                        lqU_pil = F.to_pil_image(lq_U[j, radius].squeeze().cpu().numpy().astype(np.uint8))
                        lqU_np = np.expand_dims(np.array(torchvision.transforms.Resize((h, w))(lqU_pil)), 2)

                        lqV_pil = F.to_pil_image(lq_V[j, radius].squeeze().cpu().numpy().astype(np.uint8))
                        lqV_np = np.expand_dims(np.array(torchvision.transforms.Resize((h, w))(lqV_pil)), 2)

                        lq_image = np.concatenate((lqY_np, lqU_np, lqV_np), 2)
                        lq_rgb = cv2.cvtColor(lq_image, cv2.COLOR_YCrCb2RGB)

                        # 3. Enhanced output (enhanced Y combined with HEVC U/V chroma channels)
                        enhY_np = (enhanced_data[j].squeeze().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                        enhY_np = np.expand_dims(enhY_np, 2)

                        enh_image = np.concatenate((enhY_np, lqU_np, lqV_np), 2)
                        enh_rgb = cv2.cvtColor(enh_image, cv2.COLOR_YCrCb2RGB)

                        if not op.exists(op.join(gt_dir, frame_name)):
                            cv2.imwrite(op.join(gt_dir, frame_name), gt_rgb)
                        if not op.exists(op.join(lq_dir, frame_name)):
                            cv2.imwrite(op.join(lq_dir, frame_name), lq_rgb)
                        cv2.imwrite(op.join(enh_dir, frame_name), enh_rgb)
                    else:
                        # Grayscale Y-channel fallback when U/V channels are not provided
                        gtY_np = (gt_data[j].squeeze().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                        lqY_np = (lq_data[j, radius].squeeze().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                        enhY_np = (enhanced_data[j].squeeze().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)

                        if not op.exists(op.join(gt_dir, frame_name)):
                            cv2.imwrite(op.join(gt_dir, frame_name), gtY_np)
                        if not op.exists(op.join(lq_dir, frame_name)):
                            cv2.imwrite(op.join(lq_dir, frame_name), lqY_np)
                        cv2.imwrite(op.join(enh_dir, frame_name), enhY_np)

                    frame_idx += 1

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
    log_path = op.join(model_dir, "comparison_frames_report.txt")
    log_fp = open(log_path, 'w')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    radius = opts_dict['network']['radius']
    unit = opts_dict['test']['criterion']['unit']
    criterion = utils.PSNR()

    test_ds_type = opts_dict['dataset']['test']['type']
    test_ds_cls = getattr(dataset, test_ds_type)
    test_ds = test_ds_cls(opts_dict=opts_dict['dataset']['test'], radius=radius)
    test_loader = utils.create_dataloader(dataset=test_ds, opts_dict=opts_dict, sampler=None, phase='val')

    print(f"\n{'=' * 40}\nSTARTING EVALUATION & VISUAL FRAME EXPORT\n{'=' * 40}")

    model_orig = load_original_model(opts_dict, ORIGINAL_MODEL_PATH, device)
    model_pruned = load_pruned_model(PRUNED_MODEL_PATH, device)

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

    images_dir = op.join(model_dir, "Comparison_Frames")

    res_orig = evaluate_dataset(model_orig, test_loader, device, criterion, unit, "Original", radius, save_dir=images_dir)
    del model_orig
    torch.cuda.empty_cache()

    res_pruned = evaluate_dataset(model_pruned, test_loader, device, criterion, unit, "Pruned", radius, save_dir=images_dir)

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
    print(f"Comparison frames saved to: {images_dir}")


if __name__ == '__main__':
    main()
