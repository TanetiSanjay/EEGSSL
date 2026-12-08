"""
Run from the project root:

    torchrun --standalone --nproc_per_node=4 TrainScripts/LUNA_Whisper/luna_whisper_run.py
"""

import gc
import os
import pickle
import random
import sys
from datetime import timedelta
from pathlib import Path

# repo root = first parent of this file that contains Util/  (works from any launch dir)
REPO_ROOT = next((p for p in Path(__file__).resolve().parents if (p / "Util").is_dir()), None)
if REPO_ROOT is None:
    raise RuntimeError("Could not find repo root (no 'Util/' in any parent of this file).")
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.distributed as dist
from dataclasses import replace

from Util.DataLoader.CTC_Loader.loader import create_dataloaders
from Util.Models.LUNA_WHISPER.luna_whisper_config  import LUNA_Whisper_TrainConfig
from Util.Models.LUNA_WHISPER.luna_whisper_model   import LUNA_NeuralAdapter_Whisper
from Util.Trainer.LUNA_WHISPER.luna_whiper_trainer import DistributedTrainer

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
 
 
def setup_distributed(config: LUNA_Whisper_TrainConfig) -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
 
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
 
    if config.is_distributed and world_size > 1 and not dist.is_initialized():
        dist.init_process_group(
            backend   = "nccl",
            device_id = torch.device(f"cuda:{local_rank}"),  # LOCAL_RANK, not RANK
            timeout   = timedelta(hours=1),
        )
 
 
def build_model(config: LUNA_Whisper_TrainConfig) -> LUNA_NeuralAdapter_Whisper:
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device     = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
 
    return LUNA_NeuralAdapter_Whisper(
        base_weights_path = config.base_weights_path,
        ckpt_path         = config.luna_ckpt_path,
        adapter_module    = None,
        whisper_size      = config.whisper_size,
        whisper_path      = config.whisper_path,
        vocab_size        = config.vocab_size,
        blank_idx         = config.blank_idx,
        n_chans           = config.num_channels,
        n_times           = config.n_times,
        patch_size        = config.patch_size,
        lora_r            = config.lora_r,
        lora_alpha        = config.lora_alpha,
        lora_dropout      = config.lora_dropout,
        train_cross_attn  = config.train_cross_attn,
        freeze_whisper    = config.freeze_whisper,
        n_frames          = config.n_frames,
        device            = device,
        upsample_factor       = config.upsample_factor,
        whisper_lora_r        = config.w_lora_r,
        whisper_lora_alpha    = config.w_lora_alpha,
        whisper_lora_dropout  = config.w_lora_dropout,
        whisper_lora_targets  = config.w_lora_targets,
        train_ctc_head        = config.train_ctc_head,
    )
 
 
def run(config: LUNA_Whisper_TrainConfig, sen_d: dict, token_to_ids: dict) -> None:
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank       = int(os.environ.get("RANK", 0))
 
    seed_everything(config.seed)
 
    train_loader, valid_loader = create_dataloaders(
        data_dir          = config.root_dir,
        sen_d             = sen_d,
        token_to_ids      = token_to_ids,
        blank_idx         = config.blank_idx,
        split_mode        = config.split_mode,
        val_ratio         = config.val_ratio,
        mask_ratio        = config.mask_ratio,
        patch_size        = config.patch_size,
        norm_mode         = config.norm_mode,
        minmax_range      = config.minmax_range,
        batch_size        = config.batch_size,
        num_workers       = config.num_workers,
        seed              = config.seed,
        is_dist           = config.is_distributed and world_size > 1,
    )
 
    if rank == 0:
        print(
            f"\nvocab_size={config.vocab_size} | blank_idx={config.blank_idx} | "
            f"train batches={len(train_loader)} | valid batches={len(valid_loader)} | "
            f"bs/GPU={config.batch_size} x accum={config.grad_accum_steps} x GPUs={world_size}"
        )
 
    model   = build_model(config)
    trainer = DistributedTrainer(
        config       = config,
        model        = model,
        train_loader = train_loader,
        valid_loader = valid_loader,
    )
 
    try:
        trainer.fit()
    finally:
        del trainer, model, train_loader, valid_loader
        gc.collect()
        torch.cuda.empty_cache()
 
 
def main():
    # config.py is the single source of truth; only the pickled vocab is injected here
    base      = LUNA_Whisper_TrainConfig()
    cache_dir = Path(base.cache_dir)
 
    with open(cache_dir / "sen_d.pkl", "rb") as f:
        sen_d = pickle.load(f)
    with open(cache_dir / "token_to_ids.pkl", "rb") as f:
        token_to_ids = pickle.load(f)
    with open(cache_dir / "ids_to_token.pkl", "rb") as f:
        ids_to_token = pickle.load(f)
 
    config = replace(base, ids_to_token=ids_to_token)   # re-runs __post_init__ -> vocab_size from the pickle
 
    # the pickled vocab must agree with the ids the dataloader will emit
    assert max(token_to_ids.values()) < config.vocab_size, "token_to_ids has ids outside ids_to_token"
    assert config.blank_idx not in token_to_ids.values() or token_to_ids.get("<blank>") == config.blank_idx, \
        "a real token is mapped to blank_idx"
 
    setup_distributed(config)
 
    try:
        run(config, sen_d, token_to_ids)
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
 
 
if __name__ == "__main__":
    main()
