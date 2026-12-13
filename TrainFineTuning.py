import os
import math
import time
import yaml
import argparse
import torch
import torch.optim as optim
import os.path as op
import numpy as np
from tqdm import tqdm
from torch.nn.parallel import DistributedDataParallel as DDP
from collections import OrderedDict
import utils  # my tool box
import dataset
from net_stdf import MFVQE

# Default path to the serialized pruned model (architecture + weights)
PRUNED_MODEL_PATH = 'model_taylor_pruned_0.5.pth' 

def receive_arg():
    """Process all hyper-parameters and experiment settings."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--opt_path', type=str, default='option_R3_mfqev2_1G.yml', 
        help='Path to option YAML file.'
        )
    parser.add_argument(
        '--pruned_model', type=str, default=PRUNED_MODEL_PATH,
        help='Path to the pruned .pth model to fine-tune.'
        )
    parser.add_argument(
        '--local_rank', type=int, default=0, 
        help='Distributed launcher requires.'
        )
    args = parser.parse_args()
    
    with open(args.opt_path, 'r') as fp:
        opts_dict = yaml.load(fp, Loader=yaml.FullLoader)

    opts_dict['opt_path'] = args.opt_path
    opts_dict['pruned_model_path'] = args.pruned_model
    opts_dict['train']['rank'] = args.local_rank

    if opts_dict['train']['exp_name'] == None:
        opts_dict['train']['exp_name'] = utils.get_timestr()

    # _finetune
    opts_dict['train']['exp_name'] += "_finetune"

    opts_dict['train']['log_path'] = op.join(
        "exp", opts_dict['train']['exp_name'], "log.log"
        )
    opts_dict['train']['checkpoint_save_path_pre'] = op.join(
        "exp", opts_dict['train']['exp_name'], "ckp_"
        )
    
    opts_dict['train']['num_gpu'] = torch.cuda.device_count()
    if opts_dict['train']['num_gpu'] > 1:
        opts_dict['train']['is_dist'] = True
    else:
        opts_dict['train']['is_dist'] = False
    
    opts_dict['test']['restore_iter'] = int(
        opts_dict['test']['restore_iter']
        )

    return opts_dict


def main():
    # ==========
    # parameters
    # ==========

    opts_dict = receive_arg()
    rank = opts_dict['train']['rank']
    unit = opts_dict['train']['criterion']['unit']
    num_iter = int(opts_dict['train']['num_iter'])
    interval_print = int(opts_dict['train']['interval_print'])
    interval_val = int(opts_dict['train']['interval_val'])
    
    # ==========
    # init distributed training
    # ==========

    if opts_dict['train']['is_dist']:
        utils.init_dist(
            local_rank=rank, 
            backend='nccl'
            )

    # ==========
    # create logger
    # ==========

    if rank == 0:
        log_dir = op.join("exp", opts_dict['train']['exp_name'])
        utils.mkdir(log_dir)
        log_fp = open(opts_dict['train']['log_path'], 'w')

        # log all parameters
        msg = (
            f"{'<' * 10} Hello {'>' * 10}\n"
            f"Timestamp: [{utils.get_timestr()}]\n"
            f"\n{'<' * 10} Options {'>' * 10}\n"
            f"{utils.dict2str(opts_dict)}"
            )
        print(msg)
        log_fp.write(msg + '\n')
        log_fp.flush()

    # ========== 
    # fix random seed
    # ==========

    seed = opts_dict['train']['random_seed']
    utils.set_random_seed(seed + rank)

    # ========== 
    # Ensure reproducibility or Speed up
    # ==========
    torch.backends.cudnn.benchmark = True  # speed up

    # ==========
    # create train and val data prefetchers
    # ==========
    
    # create datasets
    train_ds_type = opts_dict['dataset']['train']['type']
    val_ds_type = opts_dict['dataset']['val']['type']
    radius = opts_dict['network']['radius']
    
    train_ds_cls = getattr(dataset, train_ds_type)
    val_ds_cls = getattr(dataset, val_ds_type)
    
    train_ds = train_ds_cls(
        opts_dict=opts_dict['dataset']['train'], 
        radius=radius
        )
    val_ds = val_ds_cls(
        opts_dict=opts_dict['dataset']['val'], 
        radius=radius
        )

    # create datasamplers
    train_sampler = utils.DistSampler(
        dataset=train_ds, 
        num_replicas=opts_dict['train']['num_gpu'], 
        rank=rank, 
        ratio=opts_dict['dataset']['train']['enlarge_ratio']
        )
    val_sampler = None 

    # create dataloaders
    train_loader = utils.create_dataloader(
        dataset=train_ds, 
        opts_dict=opts_dict, 
        sampler=train_sampler, 
        phase='train',
        seed=opts_dict['train']['random_seed']
        )
    val_loader = utils.create_dataloader(
        dataset=val_ds, 
        opts_dict=opts_dict, 
        sampler=val_sampler, 
        phase='val'
        )
    assert train_loader is not None

    batch_size = opts_dict['dataset']['train']['batch_size_per_gpu'] * \
        opts_dict['train']['num_gpu'] 
    num_iter_per_epoch = math.ceil(len(train_ds) * \
        opts_dict['dataset']['train']['enlarge_ratio'] / batch_size)
    num_epoch = math.ceil(num_iter / num_iter_per_epoch)
    val_num = len(val_ds)
    vid_num = val_ds.get_vid_num()
    
    # Use CPU prefetcher for training loader
    tra_prefetcher = utils.CPUPrefetcher(train_loader)
    
    # ==========
    # create model (FINE-TUNING)
    # ==========

    pruned_model_path = opts_dict.get('pruned_model_path', PRUNED_MODEL_PATH)
    if os.path.exists(pruned_model_path):
        if rank == 0:
            print(f"\n{'='*20}")
            print(f"LOADING PRUNED MODEL FROM: {pruned_model_path}")
            print(f"{'='*20}\n")
        
        # Load serialized pruned module (architecture + weights)
        model = torch.load(pruned_model_path, map_location=f'cuda:{rank}')
    else:
        raise FileNotFoundError(f"Error: Pruned model file not found: {pruned_model_path}")

    model = model.to(rank)
    if opts_dict['train']['is_dist']:
        model = DDP(model, device_ids=[rank])

    # ==========
    # define loss func & optimizer & scheduler
    # ==========

    if 'type' in opts_dict['train']['loss']:
        opts_dict['train']['loss'].pop('type')
    loss_func = utils.CharbonnierLoss(**opts_dict['train']['loss'])

    initial_lr = opts_dict['train']['optim']['lr']
    finetune_lr = initial_lr
    opts_dict['train']['optim']['lr'] = finetune_lr
    
    if rank == 0:
        print(f"Fine-tuning learning rate: {finetune_lr}")

    if 'type' in opts_dict['train']['optim']:
        opts_dict['train']['optim'].pop('type')

    optimizer = optim.Adam(
        model.parameters(), 
        **opts_dict['train']['optim']
        )

    if opts_dict['train']['scheduler']['is_on']:
        if 'type' in opts_dict['train']['scheduler']:
            opts_dict['train']['scheduler'].pop('type')
        if 'is_on' in opts_dict['train']['scheduler']:
            del opts_dict['train']['scheduler']['is_on']
            
        scheduler = utils.CosineAnnealingRestartLR(
            optimizer, 
            **opts_dict['train']['scheduler']
            )
        opts_dict['train']['scheduler']['is_on'] = True

    criterion = utils.PSNR()

    start_iter = 0 
    start_epoch = start_iter // num_iter_per_epoch

    # display and log
    if rank == 0:
        msg = (
            f"\n{'<' * 10} Dataloader {'>' * 10}\n"
            f"total iters: [{num_iter}]\n"
            f"total epochs: [{num_epoch}]\n"
            f"iter per epoch: [{num_iter_per_epoch}]\n"
            f"val sequence: [{val_num}]\n"
            f"start from iter: [{start_iter}]\n"
            f"start from epoch: [{start_epoch}]"
            )
        print(msg)
        log_fp.write(msg + '\n')
        log_fp.flush()

    # ==========
    # Training Loop
    # ==========

    if rank == 0:
        msg = f"\n{'<' * 10} Training Fine-Tuning {'>' * 10}"
        print(msg)
        log_fp.write(msg + '\n')

    total_timer = utils.Timer() 

    model.train()
    num_iter_accum = start_iter
    
    for current_epoch in range(start_epoch, num_epoch + 1):
        if opts_dict['train']['is_dist']:
            train_sampler.set_epoch(current_epoch)

        tra_prefetcher.reset()
        train_data = tra_prefetcher.next()

        while train_data is not None:
            num_iter_accum += 1
            if num_iter_accum > num_iter:
                break

            gt_data = train_data['gt'].to(rank) 
            lq_data = train_data['lq'].to(rank) 
            b, _, c, _, _  = lq_data.shape
            
            input_data = torch.cat(
                [lq_data[:,:,i,...] for i in range(c)], 
                dim=1
                ) 
            
            enhanced_data = model(input_data)

            optimizer.zero_grad() 
            loss = torch.mean(torch.stack(
                [loss_func(enhanced_data[i], gt_data[i]) for i in range(b)]
                )) 
            loss.backward() 
            optimizer.step() 

            if opts_dict['train']['scheduler']['is_on']:
                scheduler.step() 

            if (num_iter_accum % interval_print == 0) and (rank == 0):
                lr = optimizer.param_groups[0]['lr']
                loss_item = loss.item()
                msg = (
                    f"iter: [{num_iter_accum}]/{num_iter}, "
                    f"epoch: [{current_epoch}]/{num_epoch - 1}, "
                    "lr: [{:.3f}]x1e-4, loss: [{:.4f}]".format(
                        lr*1e4, loss_item
                        )
                    )
                print(msg)
                log_fp.write(msg + '\n')

            if ((num_iter_accum % interval_val == 0) or \
                (num_iter_accum == num_iter)) and (rank == 0):
                
                # SAVE MODEL .pt
                checkpoint_save_path = (
                    f"{opts_dict['train']['checkpoint_save_path_pre']}"
                    f"{num_iter_accum}"
                    ".pt"
                    )
                state = {
                    'num_iter_accum': num_iter_accum, 
                    'state_dict': model.state_dict(),
                    'optimizer': optimizer.state_dict(), 
                    }
                if opts_dict['train']['scheduler']['is_on']:
                    state['scheduler'] = scheduler.state_dict()
                torch.save(state, checkpoint_save_path)
                
                # SAVE FULL MODEL .pth
                full_model_save_path = (
                    f"{opts_dict['train']['checkpoint_save_path_pre']}"
                    f"{num_iter_accum}_full.pth"
                    )
                model_to_save = model.module if opts_dict['train']['is_dist'] else model
                torch.save(model_to_save, full_model_save_path)

                with torch.no_grad():
                    per_aver_dict = {}
                    for index_vid in range(vid_num):
                        per_aver_dict[index_vid] = utils.Counter()
                    
                    pbar = tqdm(
                            total=len(val_loader), 
                            ncols=opts_dict['train']['pbar_len']
                            )
                
                    model.eval()
                    
                    for val_data in val_loader:
                        gt_data = val_data['gt'].to(rank) 
                        lq_data = val_data['lq'].to(rank) 
                        
                        if 'index_vid' in val_data:
                            idx = val_data['index_vid']
                            index_vid = idx.item() if idx.numel() == 1 else idx[0].item()
                            names = val_data['name_vid']
                            name_vid = names[0] if isinstance(names, list) else names
                        else:
                            index_vid = 0
                            name_vid = "Video"

                        b, _, c, _, _  = lq_data.shape
                        
                        input_data = torch.cat(
                            [lq_data[:,:,i,...] for i in range(c)], 
                            dim=1
                            ) 
                        enhanced_data = model(input_data) 

                        batch_perf = np.mean(
                            [criterion(enhanced_data[i], gt_data[i]) for i in range(b)]
                            )

                        pbar.set_description(
                            "{:s}: [{:.3f}] {:s}"
                            .format(str(name_vid), batch_perf, unit)
                            )
                        pbar.update()
                        
                        if index_vid in per_aver_dict:
                            per_aver_dict[index_vid].accum(volume=batch_perf)
                    
                    pbar.close()
                    model.train()

                ave_per = np.mean([
                    per_aver_dict[index_vid].get_ave() for index_vid in range(vid_num)
                    ])
                msg = (
                    "> model saved at {:s}\n"
                    "> ave val per: [{:.3f}] {:s}"
                    ).format(
                        checkpoint_save_path, ave_per, unit
                        )
                print(msg)
                log_fp.write(msg + '\n')
                log_fp.flush()

            if opts_dict['train']['is_dist']:
                torch.distributed.barrier() 

            train_data = tra_prefetcher.next()

    if rank == 0:
        total_time = total_timer.get_interval() / 3600
        msg = "TOTAL TIME: [{:.1f}] h".format(total_time)
        print(msg)
        log_fp.write(msg + '\n')
        
        msg = (
            f"\n{'<' * 10} Goodbye {'>' * 10}\n"
            f"Timestamp: [{utils.get_timestr()}]"
            )
        print(msg)
        log_fp.write(msg + '\n')
        log_fp.close()


if __name__ == '__main__':
    main()