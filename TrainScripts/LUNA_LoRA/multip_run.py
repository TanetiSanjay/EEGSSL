"""
Run from the project root:

    torchrun --standalone --nproc_per_node=7 multip_run.py
"""

import gc
import os
import random
from dataclasses import replace
from datetime import timedelta
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from braindecode.models.luna import LUNA
from safetensors.torch import load_file

from Util.DataLoader.luna_loader import create_dataloaders
from Util.Models.LUNA_PEFT.luna_config import LUNA_TrainConfig
from Util.Models.LUNA_PEFT.luna_peft import LUNALoRAWrapper
from Util.Trainer.LUNA_trainer import DistributedLUNATrainer


WEIGHTS_DIR = ".weights/LUNA_WEIGHTS"

# Architecture from the LUNA paper / braindecode docs (Base / Large / Huge).
# batch_size is PER GPU -> effective batch = batch_size x num_gpus x grad_accum_steps.
LUNA_PRESETS = {
    "base": dict(
        embed_dim=64,  num_queries=4, depth=8,
        weights_path=f"{WEIGHTS_DIR}/LUNA_base.safetensors",
        batch_size=640, grad_accum_steps=1,
    ),
    "large": dict(
        embed_dim=96,  num_queries=6, depth=10,
        weights_path=f"{WEIGHTS_DIR}/LUNA_large.safetensors",
        batch_size=128, grad_accum_steps=1,
    ),
    "huge": dict(
        embed_dim=128, num_queries=8, depth=24,
        weights_path=f"{WEIGHTS_DIR}/LUNA_huge.safetensors",
        batch_size=256, grad_accum_steps=1,
    ),
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_distributed(config: LUNA_TrainConfig) -> None:
    """Initialise the process group ONCE for the whole torchrun session (not once per experiment)."""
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


def any_rank_failed(failed: bool) -> bool:
    """True on EVERY rank if at least one rank failed (so all ranks skip the experiment together)."""
    if not (dist.is_available() and dist.is_initialized()):
        return failed

    flag = torch.tensor([int(failed)], device=torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}"))
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


def build_model(config: LUNA_TrainConfig) -> LUNALoRAWrapper:
    base_model = LUNA(
        n_chans     = config.num_channels,
        n_times     = config.n_times,
        patch_size  = config.patch_size,
        n_outputs   = 0,
        embed_dim   = config.embed_dim,
        num_queries = config.num_queries,
        depth       = config.depth,
    )

    state_dict          = load_file(config.weights_path)
    missing, unexpected = base_model.load_state_dict(state_dict, strict=False)

    if int(os.environ.get("RANK", 0)) == 0:
        print(f"[{config.model_size}] weights      : {config.weights_path}")
        print("Missing keys    :", missing)
        print("Unexpected keys :", unexpected)

    return LUNALoRAWrapper(
        base_model       = base_model,
        num_channels     = config.num_channels,
        lora_r           = config.lora_r,
        lora_alpha       = config.lora_alpha,
        lora_dropout     = config.lora_dropout,
        target_modules   = "all-linear",
        patch_recon      = True,
        train_cross_attn = config.train_cross_attn,
    )


def run_single(config: LUNA_TrainConfig) -> None:
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank       = int(os.environ.get("RANK", 0))
    done_flag  = Path(config.output_dir) / "DONE"

    # Crash-safe serial runs: finished experiments are skipped when you relaunch.
    # Delete the DONE file (or the run dir) to force a re-run.
    if done_flag.exists():
        if rank == 0:
            print(f"SKIPPING {config.output_dir} (DONE marker found)")
        return

    seed_everything(config.seed)

    train_loader, valid_loader = create_dataloaders(
        train_dir         = config.train_dir,
        valid_dir         = config.valid_dir,
        mask_ratio        = config.mask_ratio,
        valid_mask_ratio  = config.valid_mask_ratio,
        patch_size        = config.patch_size,
        channel_mask_prob = config.channel_mask_prob,
        coord_noise_std   = config.coord_noise_std,
        norm_mode         = config.norm_mode,
        minmax_range      = config.minmax_range,
        batch_size        = config.batch_size,
        num_workers       = config.num_workers,
        seed              = config.seed,
        is_dist           = config.is_distributed and world_size > 1,
    )

    model   = build_model(config)
    trainer = DistributedLUNATrainer(
        config       = config,
        model        = model,
        train_loader = train_loader,
        valid_loader = valid_loader,
    )

    try:
        trainer.fit()

        if rank == 0:
            done_flag.parent.mkdir(parents=True, exist_ok=True)
            done_flag.touch()

    finally:
        # free GPU memory + dataloader workers before the next experiment in the serial loop
        del trainer, model, train_loader, valid_loader
        gc.collect()
        torch.cuda.empty_cache()


def make_config(base: LUNA_TrainConfig, name: str, size: str = "base", **overrides) -> LUNA_TrainConfig:
    """
    Copy `base`, apply the model-size preset (base/large/huge), point all output paths at
    runs/<name>/..., then apply per-experiment overrides (overrides win over the preset).
    """
    root = f"runs/{name}"
    return replace(
        base,
        output_dir     = f"{root}/outputs",
        checkpoint_dir = f"{root}/checkpoints",
        log_dir        = f"{root}/logs",
        tb_dir         = None,
        model_size     = size,
        **{**LUNA_PRESETS[size], **overrides},
    )


def lora(r: int) -> dict:
    """LoRA rank with the usual alpha = 2 * r."""
    return dict(lora_r=r, lora_alpha=2 * r)


# Normalization presets (per-sample, per-channel over time). Spread into make_config with **.
NORM_MINMAX01   = dict(norm_mode="minmax", minmax_range=(0.0, 1.0))
NORM_MINMAX_PM1 = dict(norm_mode="minmax", minmax_range=(-1.0, 1.0))
NORM_ZSCORE     = dict(norm_mode="zscore")


# IMPORTANT: Change only this function to run multiple experiments in serial.
def main():
    base = LUNA_TrainConfig(
        train_dir  = "Data/NP_DATA",
        valid_dir  = "Data/NP_DATA_VALID",
        num_epochs = 60,
    )

    configs = [
        # ---------------- LUNA-Base (20) ----------------
        make_config(base, "base_r16_mask50_zscore_lr5e-5_v1",    "base", **lora(16), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=5e-5),
        make_config(base, "base_r16_mask50_zscore_lr1e-4_v1",    "base", **lora(16), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=1e-4),
        make_config(base, "base_r16_mask50_zscore_lr2e-4_v1",    "base", **lora(16), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=2e-4),
        make_config(base, "base_r16_mask50_zscore_lr3e-4_v1",    "base", **lora(16), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=3e-4),
        make_config(base, "base_r16_mask50_zscore_lr5e-4_v1",    "base", **lora(16), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=5e-4),
        make_config(base, "base_r16_mask50_zscore_lr7e-4_v1",    "base", **lora(16), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=7e-4),
        make_config(base, "base_r16_mask50_zscore_lr1e-3_v1",    "base", **lora(16), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=1e-3),
        make_config(base, "base_r16_mask50_zscore_lr2e-3_v1",    "base", **lora(16), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=2e-3),
        make_config(base, "base_r16_mask50_zscore_lr3e-3_v1",    "base", **lora(16), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=3e-3),
        make_config(base, "base_r16_mask50_zscore_lr4e-3_v1",    "base", **lora(16), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=4e-3),
        make_config(base, "base_r8_mask50_zscore_lr3e-4_v1",     "base", **lora(8), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=3e-4),
        make_config(base, "base_r32_mask50_zscore_lr3e-4_v1",    "base", **lora(32), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=3e-4),
        make_config(base, "base_r64_mask50_zscore_lr3e-4_v1",    "base", **lora(64), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=3e-4),
        make_config(base, "base_r16_mask15_zscore_lr3e-4_v1",    "base", **lora(16), **NORM_ZSCORE, mask_ratio=0.15, learning_rate=3e-4),
        make_config(base, "base_r16_mask30_zscore_lr3e-4_v1",    "base", **lora(16), **NORM_ZSCORE, mask_ratio=0.30, learning_rate=3e-4),
        make_config(base, "base_r16_mask65_zscore_lr3e-4_v1",    "base", **lora(16), **NORM_ZSCORE, mask_ratio=0.65, learning_rate=3e-4),
        make_config(base, "base_r16_mask75_zscore_lr3e-4_v1",    "base", **lora(16), **NORM_ZSCORE, mask_ratio=0.75, learning_rate=3e-4),
        make_config(base, "base_r16_mask90_zscore_lr3e-4_v1",    "base", **lora(16), **NORM_ZSCORE, mask_ratio=0.90, learning_rate=3e-4),
        make_config(base, "base_r8_mask50_zscore_lr1e-3_v1",     "base", **lora(8), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=1e-3),
        make_config(base, "base_r32_mask50_zscore_lr1e-3_v1",    "base", **lora(32), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=1e-3),

        # ---------------- LUNA-Large (18) ----------------
        make_config(base, "large_r16_mask50_zscore_lr2e-5_v1",   "large", **lora(16), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=2e-5),
        make_config(base, "large_r16_mask50_zscore_lr5e-5_v1",   "large", **lora(16), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=5e-5),
        make_config(base, "large_r16_mask50_zscore_lr1e-4_v1",   "large", **lora(16), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=1e-4),
        make_config(base, "large_r16_mask50_zscore_lr2e-4_v1",   "large", **lora(16), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=2e-4),
        make_config(base, "large_r16_mask50_zscore_lr3e-4_v1",   "large", **lora(16), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=3e-4),
        make_config(base, "large_r16_mask50_zscore_lr5e-4_v1",   "large", **lora(16), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=5e-4),
        make_config(base, "large_r16_mask50_zscore_lr1e-3_v1",   "large", **lora(16), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=1e-3),
        make_config(base, "large_r8_mask50_zscore_lr1e-4_v1",    "large", **lora(8), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=1e-4),
        make_config(base, "large_r32_mask50_zscore_lr1e-4_v1",   "large", **lora(32), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=1e-4),
        make_config(base, "large_r64_mask50_zscore_lr1e-4_v1",   "large", **lora(64), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=1e-4),
        make_config(base, "large_r16_mask15_zscore_lr1e-4_v1",   "large", **lora(16), **NORM_ZSCORE, mask_ratio=0.15, learning_rate=1e-4),
        make_config(base, "large_r16_mask30_zscore_lr1e-4_v1",   "large", **lora(16), **NORM_ZSCORE, mask_ratio=0.30, learning_rate=1e-4),
        make_config(base, "large_r16_mask65_zscore_lr1e-4_v1",   "large", **lora(16), **NORM_ZSCORE, mask_ratio=0.65, learning_rate=1e-4),
        make_config(base, "large_r16_mask75_zscore_lr1e-4_v1",   "large", **lora(16), **NORM_ZSCORE, mask_ratio=0.75, learning_rate=1e-4),
        make_config(base, "large_r16_mask90_zscore_lr1e-4_v1",   "large", **lora(16), **NORM_ZSCORE, mask_ratio=0.90, learning_rate=1e-4),
        make_config(base, "large_r8_mask50_zscore_lr3e-4_v1",    "large", **lora(8), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=3e-4),
        make_config(base, "large_r32_mask50_zscore_lr3e-4_v1",   "large", **lora(32), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=3e-4),
        make_config(base, "large_r64_mask50_zscore_lr3e-4_v1",   "large", **lora(64), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=3e-4),

        # ---------------- LUNA-Huge (12) ----------------
        make_config(base, "huge_r16_mask50_zscore_lr2e-5_v1",    "huge", **lora(16), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=2e-5),
        make_config(base, "huge_r16_mask50_zscore_lr5e-5_v1",    "huge", **lora(16), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=5e-5),
        make_config(base, "huge_r16_mask50_zscore_lr1e-4_v1",    "huge", **lora(16), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=1e-4),
        make_config(base, "huge_r16_mask50_zscore_lr2e-4_v1",    "huge", **lora(16), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=2e-4),
        make_config(base, "huge_r16_mask50_zscore_lr3e-4_v1",    "huge", **lora(16), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=3e-4),
        make_config(base, "huge_r8_mask50_zscore_lr1e-4_v1",     "huge", **lora(8), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=1e-4),
        make_config(base, "huge_r32_mask50_zscore_lr1e-4_v1",    "huge", **lora(32), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=1e-4),
        make_config(base, "huge_r16_mask30_zscore_lr1e-4_v1",    "huge", **lora(16), **NORM_ZSCORE, mask_ratio=0.30, learning_rate=1e-4),
        make_config(base, "huge_r16_mask65_zscore_lr1e-4_v1",    "huge", **lora(16), **NORM_ZSCORE, mask_ratio=0.65, learning_rate=1e-4),
        make_config(base, "huge_r16_mask75_zscore_lr1e-4_v1",    "huge", **lora(16), **NORM_ZSCORE, mask_ratio=0.75, learning_rate=1e-4),
        make_config(base, "huge_r16_mask90_zscore_lr1e-4_v1",    "huge", **lora(16), **NORM_ZSCORE, mask_ratio=0.90, learning_rate=1e-4),
        make_config(base, "huge_r32_mask50_zscore_lr3e-4_v1",    "huge", **lora(32), **NORM_ZSCORE, mask_ratio=0.50, learning_rate=3e-4),
    ]

    setup_distributed(configs[0])

    rank = int(os.environ.get("RANK", 0))
    failed_runs: list[str] = []

    try:
        for i, c in enumerate(configs, 1):
            if int(os.environ.get("RANK", 0)) == 0:
                print(
                    f"\n[{i}/{len(configs)}] RUNNING {c.output_dir} | size={c.model_size} "
                    f"lora_r={c.lora_r} mask={c.mask_ratio} lr={c.learning_rate} "
                    f"norm={c.norm_mode}{c.minmax_range if c.norm_mode == 'minmax' else ''} "
                    f"bs={c.batch_size}x{c.grad_accum_steps}"
                )

            failed, tb = False, ""
            try:
                run_single(c)
            except Exception:  # OOM, bad weights path, NaN-guard, ... -> skip to the next config
                failed, tb = True, traceback.format_exc()
                print(f"[rank {rank}] FAILED {c.output_dir}\n{tb}", flush=True)

            # (outside the except block so the traceback no longer pins GPU tensors)
            if failed:
                gc.collect()
                torch.cuda.empty_cache()

            if any_rank_failed(failed):
                failed_runs.append(c.output_dir)
                if rank == 0:
                    Path(c.output_dir).mkdir(parents=True, exist_ok=True)
                    (Path(c.output_dir) / "FAILED.txt").write_text(tb or "failed on another rank\n")
                    print(f"SKIPPING to next config ({len(failed_runs)} failed so far)", flush=True)

            if dist.is_available() and dist.is_initialized():
                dist.barrier()

        if rank == 0:
            print(f"\nFINISHED {len(configs)} configs | failed: {len(failed_runs)}")
            for name in failed_runs:
                print(f"  - {name}  (see {name}/FAILED.txt)")

    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()