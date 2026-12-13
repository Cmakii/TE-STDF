import argparse
import os
from collections import OrderedDict

import torch
import torch.nn as nn
import torch_pruning as tp
import yaml
from tqdm import tqdm

import dataset
import utils
from net_stdf import MFVQE

OPT_PATH = 'option_R3_mfqev2_1G.yml'
ORIGINAL_MODEL_PATH = 'exp/STDF_Original/ckp_290000.pt'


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


def load_config(opt_path=OPT_PATH):
    if not os.path.exists(opt_path):
        raise FileNotFoundError(f"Config file not found: {opt_path}")
    with open(opt_path, 'r') as fp:
        return yaml.load(fp, Loader=yaml.FullLoader)


def load_original_model(opts_dict, checkpoint_path, device):
    """Instantiate MFVQE and load pre-trained STDF baseline weights."""
    print(f"\nLoading Original STDF: {checkpoint_path}")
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

    return model.to(device)


def prune_model_with_taylor(model, dataloader, device, pruning_ratio=0.5, num_batches=None):
    """Apply first-order Taylor-expansion gradient-guided structural pruning to MFVQE."""
    print(f"\n{'=' * 40}\nSTARTING TAYLOR-EXPANSION PRUNING (Ratio: {pruning_ratio})\n{'=' * 40}")

    # Enable training mode so gradients can be accumulated via backpropagation
    model.train()

    # First-order Taylor importance: |weight * grad|
    imp = tp.importance.TaylorImportance()

    # Protect output layers and deformable offset/mask regression head
    ignored_layers = []
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d) and m.out_channels in [1, 3]:
            ignored_layers.append(m)

    if hasattr(model, 'ffnet') and hasattr(model.ffnet, 'offset_mask'):
        ignored_layers.append(model.ffnet.offset_mask)

    # Extract a real input batch from the training loader to trace the U-Net dependency graph
    example_data = next(iter(dataloader))
    lq_example = example_data['lq'].to(device)
    b, _, c, _, _ = lq_example.shape
    example_inputs = torch.cat([lq_example[:, :, i, ...] for i in range(c)], dim=1)

    pruner = tp.pruner.MagnitudePruner(
        model,
        example_inputs,
        importance=imp,
        iterative_steps=1,
        ch_sparsity=pruning_ratio,
        ignored_layers=ignored_layers,
    )

    base_macs, base_nparams = tp.utils.count_ops_and_params(model, example_inputs)
    print("\n--- BEFORE PRUNING ---")
    print(f"Params: {base_nparams / 1e6:.4f} M")
    print(f"MACs:   {base_macs / 1e9:.4f} G")

    total_batches = len(dataloader) if num_batches is None else min(num_batches, len(dataloader))
    print(f"\nAccumulating gradients over {total_batches} training batches...")

    criterion = torch.nn.L1Loss()  # MAE reconstruction loss
    model.zero_grad()

    # Forward + backward pass without optimizer.step() to accumulate filter sensitivity
    for i, batch in enumerate(tqdm(dataloader, total=total_batches, desc="Accumulating Gradients")):
        if num_batches is not None and i >= num_batches:
            break

        gt = batch['gt'].to(device)
        lq = batch['lq'].to(device)
        b_batch, _, c_batch, _, _ = lq.shape
        inputs = torch.cat([lq[:, :, j, ...] for j in range(c_batch)], dim=1)

        outputs = model(inputs)

        if gt.shape != outputs.shape:
            loss = criterion(outputs, gt[:, 0, ...]) if gt.dim() == 5 else criterion(outputs, gt)
        else:
            loss = criterion(outputs, gt)

        loss.backward()

    print("\nComputing Taylor importance scores and pruning lowest-ranked channels...")
    pruner.step()

    model.zero_grad()
    model.eval()

    new_macs, new_nparams = tp.utils.count_ops_and_params(model, example_inputs)
    print(f"\n--- AFTER PRUNING (Ratio: {pruning_ratio}) ---")
    print(f"Params: {new_nparams / 1e6:.4f} M")
    print(f"MACs:   {new_macs / 1e9:.4f} G")
    print(f"Parameter reduction: {100 * (1 - new_nparams / base_nparams):.2f}%")
    print(f"MACs reduction:      {100 * (1 - new_macs / base_macs):.2f}%")

    return model


def main():
    parser = argparse.ArgumentParser(description='Taylor-Expansion Gradient-Guided Structural Pruning for STDF (TE-STDF)')
    parser.add_argument(
        '--opt_path', type=str, default=OPT_PATH,
        help='Path to option YAML file.'
    )
    parser.add_argument(
        '--checkpoint', type=str, default=ORIGINAL_MODEL_PATH,
        help='Path to the pre-trained STDF baseline checkpoint.'
    )
    parser.add_argument(
        '--ratio', type=float, default=0.5,
        help='Target channel pruning ratio (default: 0.5).'
    )
    parser.add_argument(
        '--num_batches', type=int, default=None,
        help='Optional cap on the number of training batches for gradient accumulation (default: full dataset).'
    )
    parser.add_argument(
        '--output', type=str, default=None,
        help='Output path for the pruned .pth model (default: model_taylor_pruned_<ratio>.pth).'
    )
    args = parser.parse_args()

    opts_dict = load_config(args.opt_path)
    if 'rank' not in opts_dict['train']:
        opts_dict['train']['rank'] = 0
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    radius = opts_dict['network']['radius']

    # Use training split exclusively for gradient estimation to prevent test-set data leakage
    train_ds_type = opts_dict['dataset']['train']['type']
    train_ds_cls = getattr(dataset, train_ds_type)
    train_ds = train_ds_cls(opts_dict=opts_dict['dataset']['train'], radius=radius)

    train_loader = utils.create_dataloader(
        dataset=train_ds,
        opts_dict=opts_dict,
        sampler=None,
        phase='train',
        seed=opts_dict['train']['random_seed']
    )

    print(f"\n{'=' * 40}\nPREPARING MODEL FOR PRUNING\n{'=' * 40}")
    model_orig = load_original_model(opts_dict, args.checkpoint, device)
    print_layer_channels(model_orig, "ORIGINAL MODEL (BEFORE PRUNING)")

    pruning_ratio = args.ratio
    model_pruned = prune_model_with_taylor(
        model_orig,
        train_loader,
        device,
        pruning_ratio=pruning_ratio,
        num_batches=args.num_batches
    )

    print_layer_channels(model_pruned, "PRUNED MODEL (TE-STDF)")

    save_path = args.output if args.output else f'model_taylor_pruned_{pruning_ratio}.pth'
    torch.save(model_pruned, save_path)

    print(f"\n{'=' * 40}")
    print(f"Pruned model saved to: {save_path}")
    print(f"{'=' * 40}\n")


if __name__ == '__main__':
    main()
