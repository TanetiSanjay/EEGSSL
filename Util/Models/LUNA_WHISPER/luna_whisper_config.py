from dataclasses import dataclass, asdict, field
from typing import Optional


# index 0 MUST be the CTC blank; only used when no ids_to_token is passed (char-level fallback)
DEFAULT_CHARS = ["<blank>", " ", "'"] + list("abcdefghijklmnopqrstuvwxyz")


@dataclass
class LUNA_Whisper_TrainConfig:
    # ---- data ----
    root_dir          : str   = "Data/52SyllData/CacheData"   # single root, split by split_mode
    cache_dir         : str   = "Data/52SyllData/SenCache"    # sen_d.pkl / token_to_ids.pkl / ids_to_token.pkl
    split_mode        : int   = 0         # 0 random | 1 subject | 2 audio | 3 subject+audio
    val_ratio         : float = 0.25
    batch_size        : int   = 16        # PER GPU
    num_workers       : int   = 4
    seed              : int   = 42
    mask_ratio        : float = 0.0       # trainer's _make_mask; 0.0 = no masking for CTC
    patch_size        : int   = 40
    norm_mode         : str   = "zscore"  # "minmax" | "zscore" | "none"
    minmax_range      : tuple = (0.0, 1.0)

    # ---- vocab / CTC ----
    ids_to_token      : Optional[dict] = None   # from ids_to_token.pkl; None -> char-level from `chars`
    chars             : list  = field(default_factory=lambda: list(DEFAULT_CHARS))
    blank_idx         : int   = 0
    token_sep         : str   = " "       # " " for word/syllable tokens, "" for char-level
    vocab_size        : int   = field(init=False)

    # ---- LUNA ----
    use_luna          : bool  = False     # False -> raw EEG straight into the adapter (LUNA never loaded); True -> LUNA features
    num_channels      : int   = 128
    n_times           : int   = 1600       # <- set to your trial length (multiple of patch_size)
    model_size        : str   = "large"   # label only
    base_weights_path : Optional[str] = None
    luna_ckpt_path    : str   = "runs/large_r16_mask50_zscore_lr5e-5_v1/checkpoints/best_test.pt"
    lora_r            : int   = 16
    lora_alpha        : int   = 32
    lora_dropout      : float = 0.05
    train_cross_attn  : bool  = True
    upsample_factor   : int   = 10           # EEG time-axis stretch before LUNA (1 = off). Costly: LUNA sees T*k samples

    # ---- whisper / adapter ----
    whisper_size      : str   = "small"
    whisper_path      : Optional[str] = None   # local .pt, or None to use whisper_size
    freeze_whisper    : bool  = True
    w_lora_r          : int   = 16             # whisper-encoder LoRA (trained in stage 2 only)
    w_lora_alpha      : int   = 32
    w_lora_dropout    : float = 0.05
    w_lora_targets    : tuple = ("mlp",)       # any of "query","key","value","out","mlp"
    train_ctc_head    : bool  = True           # new randomly-initialised head: trained in both stages
    n_frames          : int   = 3000           # 3000 -> 1500 encoder steps

    # ---- optimization ----
    num_s1_epochs     : int   = 5              # stage 1: adapter + CTC head (no validation)
    num_s2_epochs     : int   = 100             # stage 2: adapter + whisper LoRA (validation on)
    learning_rate     : float = 1e-3
    learning_rate_s2  : float = 1e-4
    weight_decay      : float = 0.01
    min_lr            : float = 1e-6
    warmup_epochs     : int   = 2
    grad_clip_norm    : float = 1.0
    grad_accum_steps  : int   = 1
    amp               : bool  = True
    amp_dtype         : str   = "bf16"         # "bf16" (stable) or "fp16" (uses GradScaler)
    is_distributed    : bool  = False          # only takes effect when WORLD_SIZE > 1

    # ---- validation / logging / viz ----
    valid_interval    : int   = 1              # stage 2 only
    log_interval      : int   = 1
    viz_interval      : int   = 1
    viz_num_samples   : int   = 4

    # ---- paths ----
    output_dir        : str   = "runs/luna_whisper/runs2/outputs"
    checkpoint_dir    : str   = "runs/luna_whisper/runs2/checkpoints"
    log_dir           : str   = "runs/luna_whisper/runs2/logs"
    tb_dir            : Optional[str] = None   # defaults to <log_dir>/tensorboard
    resume_from       : Optional[str] = None

    def __post_init__(self):
        if self.ids_to_token is None:
            self.ids_to_token = {i: c for i, c in enumerate(self.chars)}
        assert self.blank_idx in self.ids_to_token, "blank_idx must be a valid id in ids_to_token"
        self.vocab_size = max(self.ids_to_token) + 1

    @property
    def token_to_id(self) -> dict:
        return {c: i for i, c in self.ids_to_token.items()}

    def encode(self, text: str) -> list[int]:
        """Char-level helper (only meaningful for the char fallback vocab)."""
        t2i = self.token_to_id
        return [t2i[c] for c in text.lower() if c in t2i and t2i[c] != self.blank_idx]

    def to_dict(self) -> dict:
        return asdict(self)