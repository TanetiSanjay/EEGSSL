import logging
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
class TqdmLoggingHandler(logging.Handler):
    def emit(self, record):
        try:
            tqdm.write(self.format(record))
        except Exception:
            self.handleError(record)


def build_logger(name: str, log_dir: Optional[str], rank: int, is_main_process: bool) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Serial experiments reuse this process: drop old handlers so each run
    # writes train.log into ITS OWN log_dir instead of the first run's.
    for h in list(logger.handlers):
        h.close()
        logger.removeHandler(h)

    fmt = logging.Formatter(
        fmt=f"%(asctime)s | rank{rank} | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = TqdmLoggingHandler()
    console_handler.setFormatter(fmt)
    console_handler.setLevel(logging.INFO if is_main_process else logging.WARNING)
    logger.addHandler(console_handler)

    if log_dir is not None and is_main_process:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(Path(log_dir) / "train.log")
        file_handler.setFormatter(fmt)
        file_handler.setLevel(logging.INFO)
        logger.addHandler(file_handler)

    return logger


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _levenshtein_isd(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    """Returns (substitutions, deletions, insertions) aligning `ref` -> `hyp`."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return 0, 0, m
    if m == 0:
        return 0, n, 0

    # dp[i][j] = (cost, subs, dels, ins)
    dp = [[(0, 0, 0, 0) for _ in range(m + 1)] for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                sub_c, sub_s, sub_d, sub_i = dp[i - 1][j - 1]
                del_c, del_s, del_d, del_i = dp[i - 1][j]
                ins_c, ins_s, ins_d, ins_i = dp[i][j - 1]

                dp[i][j] = min(
                    (sub_c + 1, sub_s + 1, sub_d, sub_i),
                    (del_c + 1, del_s, del_d + 1, del_i),
                    (ins_c + 1, ins_s, ins_d, ins_i + 1),
                    key=lambda x: x[0],
                )

    _, s, d, ins = dp[n][m]
    return s, d, ins


def compute_wer_and_isd_acc(refs: list[str], hyps: list[str]) -> dict[str, float]:
    """Corpus-level WER + ISD accuracy. Also returns raw counts (incl. N) so they can be all-reduced."""
    tot_s = tot_d = tot_i = tot_n = 0
    for ref_str, hyp_str in zip(refs, hyps):
        ref_toks = ref_str.strip().split()
        hyp_toks = hyp_str.strip().split()
        s, d, ins = _levenshtein_isd(ref_toks, hyp_toks)
        tot_s += s
        tot_d += d
        tot_i += ins
        tot_n += len(ref_toks)

    wer = (tot_s + tot_d + tot_i) / max(tot_n, 1)
    return {
        "wer": wer,
        "isd_acc": max(0.0, 1.0 - wer),
        "subs": float(tot_s),
        "dels": float(tot_d),
        "ins": float(tot_i),
        "n": float(tot_n),
    }


def _ctc_greedy_texts(
    log_probs: torch.Tensor,
    input_lengths: torch.Tensor,
    ids_to_token: dict[int, str],
    blank_idx: int = 0,
    sep: str = "",
) -> list[str]:
    # log_probs: (T_enc, B, V)
    # sep="" for char-level vocabs (space is its own token), sep=" " for word-level vocabs.
    pred_ids = log_probs.argmax(dim=-1).transpose(0, 1).cpu()  # (B, T_enc)
    texts: list[str] = []
    for seq, length in zip(pred_ids.tolist(), input_lengths.tolist()):
        toks: list[str] = []
        prev = None
        for idx in seq[:length]:
            if idx != prev and idx != blank_idx:
                toks.append(ids_to_token.get(idx, str(idx)))
            prev = idx
        texts.append(sep.join(toks))
    return texts


# --------------------------------------------------------------------------- #
# Trainer
# --------------------------------------------------------------------------- #
class DistributedTrainer:
    """
    Stage 1: train adapter + CTC head (model.set_step1()), NO validation.
    Stage 2: unfreeze more (model.set_step2()), with validation / best checkpoint.
    Optimizer, scheduler, scaler and the DDP wrapper are rebuilt per stage so newly
    unfrozen parameters are actually optimized and gradient-synced.
    """

    def __init__(
        self,
        config,
        model: nn.Module,
        train_loader: DataLoader,
        valid_loader: DataLoader,
    ):
        self.config = config
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.setup_distributed()

        self.logger = build_logger(
            "ddp_ctc_trainer", config.log_dir, self.rank, self.is_main_process
        )

        self.model = model.to(self.device)
        self.criterion = nn.CTCLoss(
            blank=getattr(self.config, "blank_idx", 0),
            zero_infinity=True,
        ).to(self.device)

        self.grad_accum_steps = max(1, getattr(self.config, "grad_accum_steps", 1))
        # ceil so the trailing partial accumulation window also counts as a step
        self.steps_per_epoch = max(math.ceil(len(self.train_loader) / self.grad_accum_steps), 1)

        # bf16 has fp32's range (no GradScaler needed); fp16 needs the scaler
        self.amp_dtype = torch.float16 if getattr(self.config, "amp_dtype", "bf16") == "fp16" else torch.bfloat16
        self.optimizer = None
        self.scheduler = None
        self.scaler = GradScaler(self.device.type, enabled=False)
        self._trainable: list[nn.Parameter] = []
        self._warned_nonfinite = False

        self.stage = 1
        self.epoch_offset = 0          # shifts TensorBoard x-axis so stage 2 continues after stage 1
        self.global_step = 0
        self.best_valid_loss = float("inf")
        self.resume_stage = 1
        self.resume_epoch = 0
        self._resume_state = None

        os.makedirs(self.config.output_dir, exist_ok=True)
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        if self.config.log_dir is not None:
            os.makedirs(self.config.log_dir, exist_ok=True)

        # ---- visualization / tensorboard ----
        self.log_interval = getattr(self.config, "log_interval", 10)
        self.viz_interval = getattr(self.config, "viz_interval", 1)
        self.viz_num_samples = getattr(self.config, "viz_num_samples", 4)
        self.token_sep = getattr(self.config, "token_sep", "")
        self.viz_dir = Path(self.config.output_dir) / "viz"
        self._viz_batch = None  # cached fixed validation samples (CPU)

        self.writer: Optional[SummaryWriter] = None
        if self.is_main_process:
            tb_dir = getattr(self.config, "tb_dir", None) or (
                os.path.join(self.config.log_dir, "tensorboard")
                if self.config.log_dir is not None
                else os.path.join(self.config.output_dir, "tensorboard")
            )
            self.writer = SummaryWriter(log_dir=tb_dir)
            self.viz_dir.mkdir(parents=True, exist_ok=True)
            self._log_config_to_tb()

        # ---- resume (model weights now; optimizer state is restored when its stage starts) ----
        if getattr(self.config, "resume_from", None) is not None:
            self.load_checkpoint(self.config.resume_from)
            self.logger.info(
                f"Loaded checkpoint from {self.config.resume_from}; "
                f"resuming at stage {self.resume_stage}, epoch {self.resume_epoch}."
            )

    # ------------------------------------------------------------------ #
    # Setup helpers
    # ------------------------------------------------------------------ #
    def setup_distributed(self):
        self.rank = int(os.environ.get("RANK", 0))
        self.world_size = int(os.environ.get("WORLD_SIZE", 1))
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.is_distributed = self.world_size > 1 and getattr(self.config, "is_distributed", True)

        if self.is_distributed:
            torch.cuda.set_device(self.local_rank)
            self.device = torch.device(f"cuda:{self.local_rank}")
            if not dist.is_initialized():
                dist.init_process_group(backend="nccl")
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def build_param_groups(self):
        decay, no_decay = [], []
        for name, param in self.raw_model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim <= 1 or "norm" in name.lower() or "bias" in name.lower():
                no_decay.append(param)
            else:
                decay.append(param)
        groups = []
        if decay:
            groups.append({"params": decay, "weight_decay": self.config.weight_decay})
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0})
        return groups

    def _log_config_to_tb(self):
        try:
            cfg = vars(self.config) if hasattr(self.config, "__dict__") else dict(self.config)
            text = "\n".join(f"- **{k}**: `{v}`" for k, v in sorted(cfg.items()))
            self.writer.add_text("config", text, 0)
            n_params = sum(p.numel() for p in self.model.parameters())
            self.writer.add_text("model/params", f"total: {n_params:,}", 0)
        except Exception as e:  # never let logging kill training
            self.logger.warning(f"Could not log config to TensorBoard: {e}")

    def _prepare_stage(self, stage: int, num_epochs: int):
        """Set trainable params for the stage, then rebuild optimizer / scheduler / scaler / DDP."""
        cfg = self.config
        self.stage = stage
        self.epoch_offset = 0 if stage == 1 else cfg.num_s1_epochs

        # unwrap DDP first: requires_grad must change BEFORE (re)wrapping, otherwise
        # newly unfrozen params are never gradient-synced across ranks.
        if isinstance(self.model, DDP):
            self.model = self.model.module
        raw = self.model

        step_fn = getattr(raw, f"set_step{stage}", None)
        if callable(step_fn):
            step_fn()
        else:
            self.logger.warning(f"Model has no set_step{stage}(); trainable parameters left unchanged.")

        self._trainable = [p for p in raw.parameters() if p.requires_grad]
        if not self._trainable:
            raise RuntimeError(f"No trainable parameters at stage {stage}.")
        n_train = sum(p.numel() for p in self._trainable)
        n_total = sum(p.numel() for p in raw.parameters())
        self.logger.info(f"Stage {stage}: trainable {n_train:,} / {n_total:,} params")
        if self.writer is not None:
            self.writer.add_text(f"model/trainable_s{stage}", f"{n_train:,} / {n_total:,}", 0)

        lr = cfg.learning_rate if stage == 1 else getattr(cfg, "learning_rate_s2", cfg.learning_rate)
        self.optimizer = AdamW(self.build_param_groups(), lr=lr, weight_decay=cfg.weight_decay)

        total_steps = max(num_epochs * self.steps_per_epoch, 2)
        warmup_steps = getattr(cfg, "warmup_epochs", 10) * self.steps_per_epoch
        warmup_steps = max(1, min(warmup_steps, total_steps - 1))

        warmup = LinearLR(self.optimizer, start_factor=1e-3, end_factor=1.0, total_iters=warmup_steps)
        cosine = CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, total_steps - warmup_steps),
            eta_min=getattr(cfg, "min_lr", 1e-6),
        )
        self.scheduler = SequentialLR(self.optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])
        self.scaler = GradScaler(
            self.device.type, enabled=cfg.amp and self.amp_dtype == torch.float16
        )

        if self._resume_state is not None and stage == self.resume_stage:
            s = self._resume_state
            self.optimizer.load_state_dict(s["optimizer"])
            if "scheduler" in s:
                self.scheduler.load_state_dict(s["scheduler"])
            if "scaler" in s:
                self.scaler.load_state_dict(s["scaler"])
            self._resume_state = None

        if self.is_distributed:
            self.model = DDP(
                raw,
                device_ids=[self.local_rank] if self.device.type == "cuda" else None,
                output_device=self.local_rank if self.device.type == "cuda" else None,
                find_unused_parameters=True,
            )

    # ------------------------------------------------------------------ #
    # Checkpointing
    # ------------------------------------------------------------------ #
    @property
    def is_main_process(self):
        return self.rank == 0

    @property
    def raw_model(self):
        return self.model.module if isinstance(self.model, DDP) else self.model

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)

        self.raw_model.load_state_dict(ckpt["model"])
        self._resume_state = {k: ckpt[k] for k in ("optimizer", "scheduler", "scaler") if k in ckpt}

        self.resume_stage = ckpt.get("stage", 1)
        self.resume_epoch = ckpt["epoch"] + 1
        self.global_step = ckpt.get("global_step", self.resume_epoch * self.steps_per_epoch)
        self.best_valid_loss = ckpt.get("best_valid_loss", float("inf"))

    def save_checkpoint(self, filename: str, epoch: int) -> None:
        if not self.is_main_process:
            return

        checkpoint = {
            "model": self.raw_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "stage": self.stage,
            "epoch": epoch,
            "global_step": self.global_step,
            "best_valid_loss": self.best_valid_loss,
        }

        path = Path(self.config.checkpoint_dir) / filename
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(checkpoint, tmp)
        os.replace(tmp, path)  # atomic: no half-written checkpoints
        self.logger.info(f"Saved checkpoint: {path}")

    # ------------------------------------------------------------------ #
    # Distributed utils
    # ------------------------------------------------------------------ #
    def reduce_mean(self, value: float) -> float:
        if not self.is_distributed:
            return value
        tensor = torch.tensor(value, device=self.device)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        return (tensor / self.world_size).item()

    def _reduce_metrics(self, refs: list[str], hyps: list[str]) -> dict[str, float]:
        """Corpus WER over ALL ranks (sum S/D/I/N, then divide) instead of averaging per-rank WERs."""
        m = compute_wer_and_isd_acc(refs, hyps)
        if self.is_distributed:
            t = torch.tensor([m["subs"], m["dels"], m["ins"], m["n"]], device=self.device)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            m["subs"], m["dels"], m["ins"], m["n"] = t.tolist()
        wer = (m["subs"] + m["dels"] + m["ins"]) / max(m["n"], 1.0)
        m["wer"] = wer
        m["isd_acc"] = max(0.0, 1.0 - wer)
        return m

    # ------------------------------------------------------------------ #
    # Core compute
    # ------------------------------------------------------------------ #
    def _unpack(self, batch):
        dev = self.device

        x = batch["x"].to(dev, non_blocking=True)
        locs = batch["channel_locations"].to(dev, non_blocking=True)
        ch_names = batch["channel_names"].to(dev, non_blocking=True)
        input_lengths = batch["input_lengths"].to(dev, non_blocking=True)
        targets = batch["targets"].to(dev, non_blocking=True)
        target_lengths = batch["target_lengths"].to(dev, non_blocking=True)

        return x, locs, ch_names, input_lengths, targets, target_lengths

    def _make_mask(self, x: torch.Tensor) -> torch.Tensor:
        mask_ratio = getattr(self.config, "mask_ratio", 0.0)
        patch_size = getattr(self.config, "patch_size", 40)
        mask = torch.zeros_like(x, dtype=torch.bool)
        if mask_ratio <= 0.0:
            return mask

        _, _, time_len = x.shape
        num_patches = time_len // patch_size
        if num_patches > 0:
            patch_mask = torch.rand(x.shape[0], x.shape[1], num_patches, device=x.device) < mask_ratio
            expanded = patch_mask.repeat_interleave(patch_size, dim=-1)
            mask[..., : expanded.shape[-1]] = expanded
        return mask

    def _autocast(self):
        return autocast(self.device.type, dtype=self.amp_dtype, enabled=self.config.amp)

    def _log_text_samples(self, tag: str, refs: list[str], hyps: list[str], step: int):
        n = min(self.viz_num_samples, len(refs))
        if n == 0:
            return
        lines = [f"**REF:** {r}  \n**HYP:** {h}" for r, h in zip(refs[:n], hyps[:n])]
        if self.writer is not None:
            self.writer.add_text(tag, "\n\n---\n\n".join(lines), step)
        for r, h in zip(refs[:n], hyps[:n]):
            self.logger.info(f"[{tag}] REF: {r!r} | HYP: {h!r}")

    def train_epoch(self, epoch: int, num_epochs: int) -> float:
        self.model.train()

        # DistributedSampler only reshuffles if told the epoch
        sampler = getattr(self.train_loader, "sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch + self.epoch_offset)

        n_batches = len(self.train_loader)
        accum = self.grad_accum_steps
        total_loss = torch.zeros((), device=self.device)
        seen = 0
        running = []
        epoch_refs: list[str] = []
        epoch_hyps: list[str] = []

        ids_to_token = getattr(self.config, "ids_to_token", None)
        blank_idx = getattr(self.config, "blank_idx", 0)
        grad_clip_norm = getattr(self.config, "grad_clip_norm", 5.0)

        pbar = tqdm(
            enumerate(self.train_loader),
            total=n_batches,
            desc=f"Training S{self.stage} [{epoch + 1} / {num_epochs}]",
            disable=not self.is_main_process,
        )

        self.optimizer.zero_grad(set_to_none=True)

        for i, batch in pbar:
            x, locs, ch_names, _, targets, target_lengths = self._unpack(batch)
            is_update = ((i + 1) % accum == 0) or (i + 1 == n_batches)
            window = min(accum, n_batches - (i // accum) * accum)  # size of THIS accumulation window
            bsz = x.shape[0]
            mask = self._make_mask(x)
            input_lengths = self.raw_model.ctc_input_lengths(bsz, device=self.device)

            use_no_sync = isinstance(self.model, DDP) and not is_update
            sync_ctx = self.model.no_sync() if use_no_sync else nullcontext()

            with sync_ctx:
                with self._autocast():
                    log_probs = self.model(
                        x,
                        mask=mask,
                        channel_locations=locs,
                        channel_names=ch_names,
                    )
                    loss = self.criterion(
                        log_probs.float(),
                        targets,
                        input_lengths,
                        target_lengths,
                    )

                self.scaler.scale(loss / window).backward()

            if ids_to_token is not None and "texts" in batch:
                hyps = _ctc_greedy_texts(
                    log_probs.detach().float(),
                    input_lengths,
                    ids_to_token=ids_to_token,
                    blank_idx=blank_idx,
                    sep=self.token_sep,
                )
                epoch_refs.extend(batch["texts"])
                epoch_hyps.extend(hyps)

            if not self._warned_nonfinite and i % 50 == 0 and not torch.isfinite(loss):
                self._warned_nonfinite = True
                self.logger.warning(
                    f"NON-FINITE LOSS at epoch {epoch} batch {i} | "
                    f"x finite={bool(torch.isfinite(x).all())} max|x|={x.abs().max().item():.3g} "
                    f"std={x.std().item():.3g} | locs finite={bool(torch.isfinite(locs).all())}"
                )

            total_loss += loss.detach()
            seen += 1
            running.append(loss.detach())

            if not is_update:
                continue

            self.scaler.unscale_(self.optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(self._trainable, grad_clip_norm)

            # without a GradScaler (bf16) nothing skips a bad step for us
            if not self.scaler.is_enabled() and not torch.isfinite(grad_norm):
                self.logger.warning(f"Non-finite grad norm at epoch {epoch} batch {i}; skipping update.")
                self.optimizer.zero_grad(set_to_none=True)
                continue

            scale_before = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            scale_after = self.scaler.get_scale()
            self.optimizer.zero_grad(set_to_none=True)

            if scale_before <= scale_after:  # fp16 skipped step => scale shrank => don't advance LR
                self.scheduler.step()

            self.global_step += 1

            if self.global_step % self.log_interval == 0:
                step_loss = torch.stack(running).mean().item()
                running.clear()
                pbar.set_postfix(loss=f"{step_loss:.4f}", lr=f"{self.scheduler.get_last_lr()[0]:.2e}")

                if self.writer is not None:
                    self.writer.add_scalar("train/loss_step", step_loss, self.global_step)
                    self.writer.add_scalar("train/grad_norm", float(grad_norm), self.global_step)
                    self.writer.add_scalar("train/lr", self.scheduler.get_last_lr()[0], self.global_step)
                    self.writer.add_scalar("train/amp_scale", self.scaler.get_scale(), self.global_step)

        avg_loss = self.reduce_mean(total_loss.item() / max(seen, 1))
        ep = epoch + self.epoch_offset + 1

        if ids_to_token is not None and epoch_refs:
            m = self._reduce_metrics(epoch_refs, epoch_hyps)
            if self.writer is not None:
                self.writer.add_scalar("train/wer", m["wer"], ep)
                self.writer.add_scalar("train/isd_acc", m["isd_acc"], ep)
            self.logger.info(
                f"Epoch {ep} | loss={avg_loss:.4f} | WER={m['wer']:.4f} | ISD_Acc={m['isd_acc']:.4f} "
                f"(S={m['subs']:.0f}, D={m['dels']:.0f}, I={m['ins']:.0f})"
            )

        return avg_loss

    @torch.no_grad()
    def valid_epoch(self, epoch: int, num_epochs: int) -> tuple[float, dict[str, float]]:
        self.model.eval()

        n_batches = len(self.valid_loader)
        total_loss = torch.zeros((), device=self.device)
        seen = 0
        val_refs: list[str] = []
        val_hyps: list[str] = []

        ids_to_token = getattr(self.config, "ids_to_token", None)
        blank_idx = getattr(self.config, "blank_idx", 0)

        pbar = tqdm(
            enumerate(self.valid_loader),
            total=n_batches,
            desc=f"Validation S{self.stage} [{epoch + 1} / {num_epochs}]",
            disable=not self.is_main_process,
        )

        for _, batch in pbar:
            x, locs, ch_names, _, targets, target_lengths = self._unpack(batch)
            bsz = x.shape[0]
            mask = torch.zeros_like(x, dtype=torch.bool)
            input_lengths = self.raw_model.ctc_input_lengths(bsz, device=self.device)

            with self._autocast():
                log_probs = self.model(
                    x,
                    mask=mask,
                    channel_locations=locs,
                    channel_names=ch_names,
                )
                loss = self.criterion(
                    log_probs.float(),
                    targets,
                    input_lengths,
                    target_lengths,
                )

            total_loss += loss.detach()
            seen += 1

            if ids_to_token is not None and "texts" in batch:
                hyps = _ctc_greedy_texts(
                    log_probs.detach().float(),
                    input_lengths,
                    ids_to_token=ids_to_token,
                    blank_idx=blank_idx,
                    sep=self.token_sep,
                )
                val_refs.extend(batch["texts"])
                val_hyps.extend(hyps)

        avg_loss = self.reduce_mean(total_loss.item() / max(seen, 1))
        ep = epoch + self.epoch_offset + 1

        metrics = {"wer": 1.0, "isd_acc": 0.0, "subs": 0.0, "dels": 0.0, "ins": 0.0}
        if self.writer is not None:
            self.writer.add_scalar("valid/loss", avg_loss, ep)

        if ids_to_token is not None and val_refs:
            metrics = self._reduce_metrics(val_refs, val_hyps)
            if self.writer is not None:
                self.writer.add_scalar("valid/wer", metrics["wer"], ep)
                self.writer.add_scalar("valid/isd_acc", metrics["isd_acc"], ep)

            self.logger.info(
                f"Valid Epoch {ep} | loss={avg_loss:.4f} | WER={metrics['wer']:.4f} "
                f"| ISD_Acc={metrics['isd_acc']:.4f} "
                f"(S={metrics['subs']:.0f}, D={metrics['dels']:.0f}, I={metrics['ins']:.0f})"
            )
            pbar.set_postfix(loss=f"{avg_loss:.4f}", wer=f"{metrics['wer']:.4f}", acc=f"{metrics['isd_acc']:.4f}")
        else:
            self.logger.info(f"Valid Epoch {ep} | loss={avg_loss:.4f}")
            pbar.set_postfix(loss=f"{avg_loss:.4f}")

        return avg_loss, metrics

    @torch.no_grad()
    def visualize(self, epoch: int) -> None:
        ids_to_token = getattr(self.config, "ids_to_token", None)
        if ids_to_token is None or self.writer is None:
            return

        if self._viz_batch is None:
            batch = next(iter(self.valid_loader))
            if "texts" not in batch:
                return
            n = self.viz_num_samples
            ch = batch["channel_names"]
            self._viz_batch = {
                "x": batch["x"][:n],
                "locs": batch["channel_locations"][:n],
                "ch": ch[:n] if ch.dim() > 1 else ch,  # (128,) index vector is shared, don't slice it
                "texts": list(batch["texts"][:n]),
            }

        b = self._viz_batch
        x = b["x"].to(self.device)
        mask = torch.zeros_like(x, dtype=torch.bool)
        raw = self.raw_model
        raw.eval()
        with self._autocast():
            log_probs = raw(
                x,
                mask=mask,
                channel_locations=b["locs"].to(self.device),
                channel_names=b["ch"].to(self.device),
            )
        hyps = _ctc_greedy_texts(
            log_probs.float(),
            raw.ctc_input_lengths(x.shape[0], device=self.device),
            ids_to_token=ids_to_token,
            blank_idx=getattr(self.config, "blank_idx", 0),
            sep=self.token_sep,
        )
        self._log_text_samples("valid/samples", b["texts"], hyps, epoch + self.epoch_offset + 1)

    # ------------------------------------------------------------------ #
    # Training loop
    # ------------------------------------------------------------------ #
    def _run_stage(self, stage: int) -> None:
        num_epochs = self.config.num_s1_epochs if stage == 1 else self.config.num_s2_epochs
        if num_epochs <= 0:
            return

        start_epoch = self.resume_epoch if stage == self.resume_stage else 0
        self._prepare_stage(stage, num_epochs)

        self.logger.info(f"Started training Stage {stage} | epochs = {start_epoch}->{num_epochs}")
        if self.is_distributed:
            dist.barrier()

        for epoch in range(start_epoch, num_epochs):
            t0 = time.time()
            train_loss = self.train_epoch(epoch, num_epochs)
            is_last = epoch == num_epochs - 1
            ep = epoch + self.epoch_offset + 1

            # Stage 1: no validation. Stage 2: validate every `valid_interval` epochs + last.
            # (decided identically on every rank, otherwise ranks deadlock in all_reduce)
            val_loss = None
            if stage == 2 and ((epoch % self.config.valid_interval == 0) or is_last):
                val_loss, _ = self.valid_epoch(epoch, num_epochs)

            if self.is_main_process:
                epoch_time = time.time() - t0
                self.logger.info(f"S{stage} EPOCH {ep} | train_loss = {train_loss:.4f} | time = {epoch_time:.1f}s")
                self.writer.add_scalar("train/loss_epoch", train_loss, ep)
                self.writer.add_scalar("time/epoch_seconds", epoch_time, ep)
                if torch.cuda.is_available():
                    self.writer.add_scalar(
                        "time/gpu_mem_gb", torch.cuda.max_memory_allocated(self.device) / 1024 ** 3, ep
                    )

            if val_loss is not None:
                improved = val_loss < self.best_valid_loss
                if improved:
                    self.best_valid_loss = val_loss  # identical on all ranks (reduced)

                if self.is_main_process:
                    self.writer.add_scalar("valid/best_loss", self.best_valid_loss, ep)
                    self.writer.add_scalars("loss/train_vs_valid", {"train": train_loss, "valid": val_loss}, ep)
                    if improved:
                        self.save_checkpoint("best_test.pt", epoch)
                        self.logger.info(f"New best val_loss = {val_loss:.4f}")

            if stage == 2 and self.is_main_process and (epoch % self.viz_interval == 0 or is_last):
                try:
                    self.visualize(epoch)
                except Exception as e:  # visualization must never crash training
                    self.logger.warning(f"Visualization failed at epoch {epoch}: {e}")

            self.save_checkpoint("latest.pt", epoch)

            if self.writer is not None:
                self.writer.flush()
            if self.is_distributed:
                dist.barrier()

        if stage == 1:
            self.save_checkpoint("stage1_last.pt", num_epochs - 1)
        if self.is_distributed:
            dist.barrier()
        self.logger.info(f"Training completed for stage {stage}.")

    def fit(self) -> None:
        try:
            for stage in (1, 2):
                if stage < self.resume_stage:
                    continue  # finished before the checkpoint was written
                self._run_stage(stage)
        finally:
            if self.writer is not None:
                self.writer.close()

        self.logger.info("Training complete!")