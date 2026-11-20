import logging
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")  # headless backend, safe on clusters
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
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
# Trainer
# --------------------------------------------------------------------------- #
class DistributedLUNATrainer:
    """
    Optional config attributes (all have defaults):
        grad_accum_steps  : int   = 1
        warmup_epochs     : int   = 10
        min_lr            : float = 1e-6
        tb_dir            : str   = <log_dir>/tensorboard
        log_interval      : int   = 10     (optimizer steps between TB scalar logs)
        viz_interval      : int   = 1      (epochs between visualizations)
        viz_num_samples   : int   = 4
        viz_num_channels  : int   = 3      (channels plotted per sample)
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
            "ddp_vq_trainer", config.log_dir, self.rank, self.is_main_process
        )

        self.model = model.to(self.device)

        self.optimizer = AdamW(
            params=self.build_param_groups(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        # ---- schedule (counted in *optimizer* steps) ----
        self.grad_accum_steps = max(1, getattr(self.config, "grad_accum_steps", 1))
        # ceil so the trailing partial accumulation window also counts as a step
        self.steps_per_epoch = max(math.ceil(len(self.train_loader) / self.grad_accum_steps), 1)

        total_steps = self.config.num_epochs * self.steps_per_epoch
        warmup_epochs = getattr(self.config, "warmup_epochs", 10)
        warmup_steps = warmup_epochs * self.steps_per_epoch

        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=1e-3,
            end_factor=1.0,
            total_iters=max(1, warmup_steps),
        )
        cosine_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, total_steps - warmup_steps),
            eta_min=getattr(self.config, "min_lr", 1e-6),
        )
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_steps],
        )

        # bf16 has fp32's range (no overflow -> no GradScaler needed); fp16 needs the scaler
        self.amp_dtype = torch.float16 if getattr(self.config, "amp_dtype", "bf16") == "fp16" else torch.bfloat16
        self.scaler = GradScaler(
            self.device.type, enabled=self.config.amp and self.amp_dtype == torch.float16
        )
        self._warned_nonfinite = False

        self.start_epoch = 0
        self.global_step = 0
        self.best_valid_loss = float("inf")

        os.makedirs(self.config.output_dir, exist_ok=True)
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        if self.config.log_dir is not None:
            os.makedirs(self.config.log_dir, exist_ok=True)

        # ---- visualization / tensorboard ----
        self.log_interval = getattr(self.config, "log_interval", 10)
        self.viz_interval = getattr(self.config, "viz_interval", 1)
        self.viz_num_samples = getattr(self.config, "viz_num_samples", 4)
        self.viz_num_channels = getattr(self.config, "viz_num_channels", 3)
        self.viz_dir = Path(self.config.output_dir) / "viz"
        self._viz_batch = None  # cached fixed samples (CPU)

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

        # ---- resume (before DDP wrap so keys match the raw model) ----
        if self.config.resume_from is not None:
            self.load_checkpoint(self.config.resume_from)
            self.logger.info(f"Loaded checkpoint from {self.config.resume_from}; resuming at epoch {self.start_epoch}.")

        if self.is_distributed:
            self.model = DDP(
                self.model,
                device_ids=[self.local_rank] if self.device.type == "cuda" else None,
                output_device=self.local_rank if self.device.type == "cuda" else None,
                find_unused_parameters=True,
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
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim <= 1 or "norm" in name.lower() or "bias" in name.lower():
                no_decay.append(param)
            else:
                decay.append(param)
        return [
            {"params": decay, "weight_decay": self.config.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    def _log_config_to_tb(self):
        try:
            cfg = vars(self.config) if hasattr(self.config, "__dict__") else dict(self.config)
            text = "\n".join(f"- **{k}**: `{v}`" for k, v in sorted(cfg.items()))
            self.writer.add_text("config", text, 0)
            n_params = sum(p.numel() for p in self.model.parameters())
            n_train = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            self.writer.add_text("model/params", f"total: {n_params:,} | trainable: {n_train:,}", 0)
        except Exception as e:  # never let logging kill training
            self.logger.warning(f"Could not log config to TensorBoard: {e}")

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
        checkpoint = torch.load(path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.scaler.load_state_dict(checkpoint["scaler"])
        if "scheduler" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler"])

        self.start_epoch = checkpoint["epoch"] + 1
        self.global_step = checkpoint.get("global_step", self.start_epoch * self.steps_per_epoch)
        self.best_valid_loss = checkpoint["best_valid_loss"]

    def save_checkpoint(self, filename: str, epoch: int) -> None:
        if not self.is_main_process:
            return

        checkpoint = {
            "model": self.raw_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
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

    # ------------------------------------------------------------------ #
    # Core compute
    # ------------------------------------------------------------------ #
    def _unpack(self, batch):
        x = batch["x"].to(self.device, non_blocking=True)
        mask = batch["mask"].to(self.device, non_blocking=True).bool()
        chn_loc = batch["channel_locations"].to(self.device, non_blocking=True)
        chn_nam = batch["channel_names"][0].to(self.device, non_blocking=True)
        return x, mask, chn_loc, chn_nam

    def _autocast(self):
        return autocast(self.device.type, dtype=self.amp_dtype, enabled=self.config.amp)

    def _forward_loss(self, model, x, mask, chn_loc, chn_nam):
        recon = model(x, mask=mask, channel_locations=chn_loc, channel_names=chn_nam)
        recon = recon[..., : x.shape[-1]].float()  # compute the loss in fp32

        if mask.any():
            loss = F.smooth_l1_loss(recon[mask], x[mask], beta=1.0)
        else:
            loss = F.smooth_l1_loss(recon, x, beta=1.0)
        return loss, recon

    # ------------------------------------------------------------------ #
    # Train / valid
    # ------------------------------------------------------------------ #
    def train_epoch(self, epoch: int) -> float:
        self.model.train()

        if hasattr(self.train_loader, "sampler") and hasattr(self.train_loader.sampler, "set_epoch"):
            self.train_loader.sampler.set_epoch(epoch)

        n_batches = len(self.train_loader)
        accum = self.grad_accum_steps
        total_loss = torch.zeros((), device=self.device)
        seen = 0
        running = []  # losses since last TB log

        pbar = tqdm(
            enumerate(self.train_loader),
            total=n_batches,
            desc=f"Training [{epoch + 1} / {self.config.num_epochs}]",
            disable=not self.is_main_process,
        )

        self.optimizer.zero_grad(set_to_none=True)

        for i, batch in pbar:
            x, mask, chn_loc, chn_nam = self._unpack(batch)
            is_update = ((i + 1) % accum == 0) or (i + 1 == n_batches)

            # skip DDP gradient all-reduce on non-update micro-batches
            sync_ctx = self.model.no_sync() if (self.is_distributed and not is_update) else nullcontext()

            with sync_ctx:
                with self._autocast():
                    loss, _ = self._forward_loss(self.model, x, mask, chn_loc, chn_nam)
                self.scaler.scale(loss / accum).backward()

            # cheap periodic NaN check (every 50 micro-batches) -> one-time diagnostic
            if not self._warned_nonfinite and i % 50 == 0 and not torch.isfinite(loss):
                self._warned_nonfinite = True
                self.logger.warning(
                    f"NON-FINITE LOSS at epoch {epoch} batch {i} | "
                    f"x finite={bool(torch.isfinite(x).all())} max|x|={x.abs().max().item():.3g} "
                    f"std={x.std().item():.3g} | locs finite={bool(torch.isfinite(chn_loc).all())}"
                )

            total_loss += loss.detach()
            seen += 1
            running.append(loss.detach())

            if not is_update:
                continue

            self.scaler.unscale_(self.optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)

            scale_before = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            scale_after = self.scaler.get_scale()
            self.optimizer.zero_grad(set_to_none=True)

            # only advance the LR schedule if the optimizer step was not skipped (AMP overflow)
            if scale_before <= scale_after:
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

        return self.reduce_mean(total_loss.item() / max(seen, 1))

    @torch.no_grad()
    def valid_epoch(self, epoch: int) -> float:
        self.model.eval()

        if hasattr(self.valid_loader, "sampler") and hasattr(self.valid_loader.sampler, "set_epoch"):
            self.valid_loader.sampler.set_epoch(epoch)

        total_loss = torch.zeros((), device=self.device)
        seen = 0

        pbar = tqdm(
            enumerate(self.valid_loader),
            total=len(self.valid_loader),
            desc=f"Validation [{epoch + 1} / {self.config.num_epochs}]",
            disable=not self.is_main_process,
        )

        for _, batch in pbar:
            x, mask, chn_loc, chn_nam = self._unpack(batch)
            with self._autocast():
                loss, _ = self._forward_loss(self.model, x, mask, chn_loc, chn_nam)

            total_loss += loss.detach()
            seen += 1

        return self.reduce_mean(total_loss.item() / max(seen, 1))

    # ------------------------------------------------------------------ #
    # Visualization
    # ------------------------------------------------------------------ #
    def _get_viz_batch(self):
        """Grab `viz_num_samples` fixed samples once, so the SAME samples are
        tracked every epoch (makes progress directly comparable)."""
        if self._viz_batch is not None:
            return self._viz_batch

        n = self.viz_num_samples
        xs, masks, locs = [], [], []
        chn_nam = None

        for batch in self.valid_loader:
            xs.append(batch["x"])
            masks.append(batch["mask"])
            locs.append(batch["channel_locations"])
            if chn_nam is None:
                chn_nam = batch["channel_names"][0]
            if sum(t.shape[0] for t in xs) >= n:
                break

        if not xs:
            return None

        self._viz_batch = {
            "x": torch.cat(xs)[:n],
            "mask": torch.cat(masks)[:n],
            "channel_locations": torch.cat(locs)[:n],
            "channel_names": chn_nam,
        }
        return self._viz_batch

    @staticmethod
    def _to_2d(t: torch.Tensor) -> np.ndarray:
        """(C, ...) -> (C, L). Assumes dim 0 (after batch) is channels."""
        return t.reshape(t.shape[0], -1).float().cpu().numpy()

    @torch.no_grad()
    def visualize(self, epoch: int) -> None:
        """Main process only. Uses the *raw* model so no DDP collectives are triggered."""
        if not self.is_main_process or self.writer is None:
            return

        batch = self._get_viz_batch()
        if batch is None:
            return

        model = self.raw_model
        was_training = model.training
        model.eval()

        x = batch["x"].to(self.device)
        mask = batch["mask"].to(self.device).bool()
        chn_loc = batch["channel_locations"].to(self.device)
        chn_nam = batch["channel_names"].to(self.device)

        with self._autocast():
            recon = model(x, mask=mask, channel_locations=chn_loc, channel_names=chn_nam)
        recon = recon[..., : x.shape[-1]].float()

        model.train(was_training)

        n = x.shape[0]
        n_chan_total = x.shape[1]
        n_chan = min(self.viz_num_channels, n_chan_total)
        chan_idx = np.linspace(0, n_chan_total - 1, n_chan).round().astype(int)

        # ---------- Figure 1: original vs. reconstruction traces ----------
        fig, axes = plt.subplots(n, n_chan, figsize=(5 * n_chan, 2.4 * n), squeeze=False)
        for s in range(n):
            xo = self._to_2d(x[s])
            xr = self._to_2d(recon[s])
            mk = self._to_2d(mask[s]).astype(bool)

            if mk.any():
                s_mse = float(((xo[mk] - xr[mk]) ** 2).mean())
            else:
                s_mse = float(((xo - xr) ** 2).mean())

            for j, c in enumerate(chan_idx):
                ax = axes[s, j]
                t = np.arange(xo.shape[1])
                ax.plot(t, xo[c], color="black", lw=0.8, label="original")
                ax.plot(t, xr[c], color="crimson", lw=0.8, alpha=0.85, label="recon")
                ax.fill_between(
                    t, 0, 1, where=mk[c], transform=ax.get_xaxis_transform(),
                    color="orange", alpha=0.2, step="mid", label="masked",
                )
                ax.set_title(f"sample {s} | ch {c}" + (f" | masked MSE {s_mse:.3f}" if j == 0 else ""), fontsize=9)
                ax.tick_params(labelsize=7)
                if s == 0 and j == 0:
                    ax.legend(fontsize=7, loc="upper right")

        fig.suptitle(f"Validation reconstructions - epoch {epoch}", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        self.writer.add_figure("valid/reconstruction_traces", fig, global_step=epoch)
        fig.savefig(self.viz_dir / f"traces_epoch_{epoch:04d}.png", dpi=120)
        plt.close(fig)

        # ---------- Figure 2: heatmaps (original / recon / |error|) ----------
        fig, axes = plt.subplots(n, 3, figsize=(15, 2.6 * n), squeeze=False)
        for s in range(n):
            xo = self._to_2d(x[s])
            xr = self._to_2d(recon[s])
            err = np.abs(xo - xr)
            vmin, vmax = np.percentile(xo, [1, 99])

            for j, (data, title, cmap, kw) in enumerate([
                (xo, "original", "RdBu_r", dict(vmin=vmin, vmax=vmax)),
                (xr, "reconstruction", "RdBu_r", dict(vmin=vmin, vmax=vmax)),
                (err, "|error|", "magma", dict(vmin=0, vmax=max(float(np.percentile(err, 99)), 1e-8))),
            ]):
                ax = axes[s, j]
                im = ax.imshow(data, aspect="auto", cmap=cmap, interpolation="nearest", **kw)
                ax.set_title(f"sample {s} - {title}", fontsize=9)
                ax.set_ylabel("channel", fontsize=8)
                ax.tick_params(labelsize=7)
                fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)

        fig.suptitle(f"Validation heatmaps - epoch {epoch}", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        self.writer.add_figure("valid/reconstruction_heatmaps", fig, global_step=epoch)
        fig.savefig(self.viz_dir / f"heatmaps_epoch_{epoch:04d}.png", dpi=120)
        plt.close(fig)

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #
    def fit(self) -> None:
        if self.is_main_process:
            self.logger.info(f"Started training | epochs = {self.start_epoch}->{self.config.num_epochs}")

        if self.is_distributed:
            dist.barrier()

        try:
            for epoch in range(self.start_epoch, self.config.num_epochs):
                t0 = time.time()
                train_loss = self.train_epoch(epoch)

                is_last = epoch == self.config.num_epochs - 1
                do_valid = (epoch % self.config.valid_interval == 0) or is_last

                # NOTE: decided identically on every rank, otherwise ranks deadlock in all_reduce
                val_loss = self.valid_epoch(epoch) if do_valid else None

                if self.is_main_process:
                    epoch_time = time.time() - t0
                    self.logger.info(f"EPOCH {epoch} | train_loss = {train_loss:.4f} | time = {epoch_time:.1f}s")

                    self.writer.add_scalar("train/loss_epoch", train_loss, epoch)
                    self.writer.add_scalar("time/epoch_seconds", epoch_time, epoch)
                    if torch.cuda.is_available():
                        self.writer.add_scalar(
                            "time/gpu_mem_gb", torch.cuda.max_memory_allocated(self.device) / 1024 ** 3, epoch
                        )

                if val_loss is not None:
                    improved = val_loss < self.best_valid_loss
                    if improved:
                        self.best_valid_loss = val_loss  # identical on all ranks

                    if self.is_main_process:
                        self.logger.info(f"EPOCH {epoch} | val_rec_loss = {val_loss:.4f}")
                        self.writer.add_scalar("valid/loss", val_loss, epoch)
                        self.writer.add_scalar("valid/best_loss", self.best_valid_loss, epoch)
                        self.writer.add_scalars("loss/train_vs_valid", {"train": train_loss, "valid": val_loss}, epoch)
                        if improved:
                            self.save_checkpoint("best_test.pt", epoch)
                            self.logger.info(f"New best val_rec_loss = {val_loss:.4f}")

                # 4 fixed validation samples, plotted after every epoch
                if self.is_main_process and (epoch % self.viz_interval == 0 or is_last):
                    try:
                        self.visualize(epoch)
                    except Exception as e:  # visualization must never crash training
                        self.logger.warning(f"Visualization failed at epoch {epoch}: {e}")

                self.save_checkpoint("latest.pt", epoch)

                if self.writer is not None:
                    self.writer.flush()
                if self.is_distributed:
                    dist.barrier()

        finally:
            if self.writer is not None:
                self.writer.close()

        if self.is_distributed:
            dist.barrier()
        self.logger.info("Training complete!")