from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class LUNA_TrainConfig:
    # ---- data ----
    train_dir         : str   = "Data/NP_DATA"
    valid_dir         : str   = "Data/NP_DATA_VALID"
    batch_size        : int   = 32
    num_workers       : int   = 4
    seed              : int   = 42
    mask_ratio        : float = 0.50
    valid_mask_ratio  : float = 0.50   # fixed eval masking so val loss is comparable across mask_ratio runs
    patch_size        : int   = 40
    channel_mask_prob : float = 0.0
    coord_noise_std   : float = 0.01
    norm_mode         : str   = "zscore"      # "minmax" | "zscore" | "none"
    minmax_range      : tuple = (0.0, 1.0)    # target range for minmax

    # ---- model / LoRA ----
    num_channels      : int   = 128
    n_times           : int   = 120
    model_size        : str   = "base"   # "base" | "large" | "huge" (label only; set via preset)
    embed_dim         : int   = 64       # base 64 | large 96 | huge 128
    num_queries       : int   = 4        # base 4  | large 6  | huge 8
    depth             : int   = 8        # base 8  | large 10 | huge 24
    weights_path      : str   = ".weights/LUNA_WEIGHTS/LUNA_base.safetensors"
    lora_r            : int   = 16
    lora_alpha        : int   = 32
    lora_dropout      : float = 0.05
    train_cross_attn  : bool  = True

    # ---- optimization ----
    num_epochs        : int   = 100
    learning_rate     : float = 1e-4
    weight_decay      : float = 0.01
    min_lr            : float = 1e-6
    warmup_epochs     : int   = 5
    grad_clip_norm    : float = 1.0
    grad_accum_steps  : int   = 1
    amp               : bool  = True
    amp_dtype         : str   = "bf16"  # "bf16" (stable) or "fp16" (uses GradScaler)
    is_distributed    : bool  = True   # only takes effect when WORLD_SIZE > 1

    # ---- validation / logging / viz ----
    valid_interval    : int   = 1
    log_interval      : int   = 10
    viz_interval      : int   = 1
    viz_num_samples   : int   = 4
    viz_num_channels  : int   = 3

    # ---- paths ----
    output_dir        : str   = "runs/luna_lora"
    checkpoint_dir    : str   = "runs/luna_lora/checkpoints"
    log_dir           : str   = "runs/luna_lora/logs"
    tb_dir            : Optional[str] = None   # defaults to <log_dir>/tensorboard
    resume_from       : Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)