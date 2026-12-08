from __future__ import annotations

import pickle
import random
from pathlib import Path
from typing import Callable

import mne
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


def get_egi_128_locations(montage_name: str = "GSN-HydroCel-128") -> torch.Tensor:
    """Extracts (128, 3) sensor positions for E1..E128 from MNE's standard montage."""
    montage = mne.channels.make_standard_montage(montage_name)
    pos_map = montage.get_positions()["ch_pos"]

    ch_names = [f"E{i}" for i in range(1, 129)]
    missing = [ch for ch in ch_names if ch not in pos_map]
    if missing:
        raise KeyError(f"Channels missing from {montage_name}: {missing[:5]}")

    coords = np.stack([pos_map[ch] for ch in ch_names], axis=0).astype(np.float32)
    return torch.from_numpy(coords)


def normalize_signal(
    x: torch.Tensor,
    mode: str = "minmax",
    minmax_range: tuple[float, float] = (0.0, 1.0),
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Per-sample, per-channel normalization over time. x: (C, T).
    - "minmax": rescale each channel to `minmax_range` (default [0, 1])
    - "zscore": zero mean / unit std per channel
    - "none"  : only NaN/Inf cleanup
    """
    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    if mode == "none":
        return x

    if mode == "minmax":
        lo, hi = minmax_range
        x_min = x.min(dim=-1, keepdim=True).values
        x_max = x.max(dim=-1, keepdim=True).values
        scale = (x_max - x_min).clamp_min(eps)
        return lo + (x - x_min) / scale * (hi - lo)

    if mode == "zscore":
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True).clamp_min(eps)
        return (x - mean) / std

    raise ValueError(f"Unknown mode '{mode}' (use 'minmax', 'zscore', or 'none').")


def parse_item_ids(item_path: Path) -> tuple[str, str]:
    """
    Extracts (subject_id, lookup_key) from a filename stem.
    Supports stems like '<subj>_<sess>_<sent>' or '<audio_id>'.
    """
    stem = item_path.stem
    parts = stem.split("_")
    subj_id = parts[0] if len(parts) >= 2 else stem
    return subj_id, stem


class CTCLoader(Dataset):
    def __init__(
        self,
        items: list[Path] | None = None,
        data_dir: Path | str | None = None,
        sen_d: dict[str, str] | None = None,
        token_to_ids: dict[str, int] | None = None,
        blank_idx: int = 0,
        channel_locations: torch.Tensor | None = None,
        channel_names: torch.Tensor | None = None,
        mask_ratio: float = 0.50,
        patch_size: int = 40,
        channel_mask_prob: float = 0.0,
        coord_noise_std: float = 0.01,
        norm_mode: str = "minmax",
        minmax_range: tuple[float, float] = (0.0, 1.0),
    ):
        super().__init__()

        if items is not None:
            self.items = [Path(p) for p in items]
        elif data_dir is not None:
            root = Path(data_dir)
            if not root.exists():
                raise FileNotFoundError(f"Directory {root} does not exist.")
            self.items = sorted(root.rglob("*.txt"))
        else:
            raise ValueError("Provide either `items` or `data_dir`.")

        self.sen_d = sen_d or {}
        self.token_to_ids = token_to_ids or {}
        self.blank_idx = blank_idx
        self.mask_ratio = mask_ratio
        self.patch_size = patch_size
        self.channel_mask_prob = channel_mask_prob
        self.coord_noise_std = coord_noise_std
        self.norm_mode = norm_mode
        self.minmax_range = minmax_range

        base_locs = (
            get_egi_128_locations()
            if channel_locations is None
            else channel_locations.float()
        )
        self.channel_locations = base_locs  # (128, 3)
        self.channel_names = (
            torch.arange(self.channel_locations.shape[0], dtype=torch.long)
            if channel_names is None
            else channel_names.long()
        )

    def __len__(self) -> int:
        return len(self.items)

    def _get_transcript_and_tokens(self, item_path: Path) -> tuple[str, torch.Tensor]:
        _, stem = parse_item_ids(item_path)

        transcript = self.sen_d.get(stem)
        if transcript is None and "_" in stem:
            transcript = self.sen_d.get(stem.split("_")[-1])
        if transcript is None:
            raise KeyError(f"No transcript found in `sen_d` for '{stem}'.")

        tokens = [tok for tok in transcript.strip().split() if tok]
        token_ids: list[int] = []
        for tok in tokens:
            if tok not in self.token_to_ids:
                raise KeyError(f"Token '{tok}' not found in `token_to_ids`.")
            idx = self.token_to_ids[tok]
            if idx == self.blank_idx:
                raise ValueError(f"Non-blank token '{tok}' mapped to blank_idx={self.blank_idx}.")
            token_ids.append(idx)

        return transcript, torch.tensor(token_ids, dtype=torch.long)

    def _get_noisy_locations(self) -> torch.Tensor:
        locs = self.channel_locations.clone()
        if self.coord_noise_std > 0.0:
            locs = locs + torch.randn_like(locs) * self.coord_noise_std
        return locs

    def __getitem__(self, idx: int) -> dict:
        item_path = self.items[idx]
        data = np.loadtxt(item_path, dtype=np.float32)  # (C, T) or (T, C)

        tensor_data = torch.from_numpy(np.asarray(data, dtype=np.float32))
        if tensor_data.ndim == 2 and tensor_data.shape[0] != 128 and tensor_data.shape[1] == 128:
            tensor_data = tensor_data.T
        tensor_data = tensor_data.contiguous()
        tensor_data = normalize_signal(tensor_data, self.norm_mode, self.minmax_range)
        locs = self._get_noisy_locations()

        transcript, target_ids = self._get_transcript_and_tokens(item_path)

        return {
            "x": tensor_data,
            "channel_locations": locs,
            "channel_names": self.channel_names,
            "target_ids": target_ids,
            "target_length": torch.tensor(target_ids.numel(), dtype=torch.long),
            "text": transcript,
            "item_id": item_path.stem,
        }


def ctc_collate_fn(batch: list[dict]) -> dict:
    """
    Collates variable-length EEG trials and variable-length CTC targets:
    - x: padded tensor of shape (B, C, T_max)
    - input_lengths: 1D tensor of shape (B,) with unpadded time lengths
    - targets: 1D concatenated tensor of shape (sum(target_lengths),) for nn.CTCLoss
    - target_lengths: 1D tensor of shape (B,)
    """
    raw_xs = [b["x"] for b in batch]
    input_lengths = torch.tensor([x.shape[-1] for x in raw_xs], dtype=torch.long)
    max_t = int(input_lengths.max().item()) if raw_xs else 0

    padded_xs = [
        torch.nn.functional.pad(x, (0, max_t - x.shape[-1]), mode="constant", value=0.0)
        for x in raw_xs
    ]
    xs = torch.stack(padded_xs, dim=0)

    locs = torch.stack([b["channel_locations"] for b in batch], dim=0)
    ch_names = torch.stack([b["channel_names"] for b in batch], dim=0)
    target_lengths = torch.stack([b["target_length"] for b in batch], dim=0)

    non_empty = [b["target_ids"] for b in batch if b["target_ids"].numel() > 0]
    targets = (
        torch.cat(non_empty, dim=0)
        if non_empty
        else torch.empty(0, dtype=torch.long)
    )

    return {
        "x": xs,
        "input_lengths": input_lengths,
        "channel_locations": locs,
        "channel_names": ch_names,
        "targets": targets,
        "target_lengths": target_lengths,
        "texts": [b["text"] for b in batch],
        "item_ids": [b["item_id"] for b in batch],
    }


def _get_audio_group(path: Path, sen_d: dict[str, str] | None) -> str:
    """Groups items by sentence text if available, otherwise by stem."""
    _, stem = parse_item_ids(path)
    if sen_d:
        if stem in sen_d:
            return sen_d[stem]
        tail = stem.split("_")[-1]
        if tail in sen_d:
            return sen_d[tail]
    return stem


def _split_items_by_mode(
    all_items: list[Path],
    split_mode: int,
    val_ratio: float = 0.25,
    seed: int = 42,
    sen_d: dict[str, str] | None = None,
    train_subjects: list[str] | set[str] | None = None,
    valid_subjects: list[str] | set[str] | None = None,
) -> tuple[list[Path], list[Path]]:
    """
    split_mode:
      0 -> random split of items
      1 -> independent subject split, random audio split
      2 -> independent audio split, random subject split
      3 -> independent audio split AND independent subject split
    """
    rng = random.Random(seed)
    items = list(all_items)
    rng.shuffle(items)

    if split_mode == 0:
        n_val = max(1, int(round(len(items) * val_ratio))) if len(items) > 1 else 0
        n_val = min(n_val, max(0, len(items) - 1))
        return items[n_val:], items[:n_val]

    if split_mode == 1:
        subjects = sorted({parse_item_ids(p)[0] for p in items})
        rng.shuffle(subjects)
        if len(subjects) <= 1:
            val_subjs = set()
        else:
            n_val_subj = max(1, int(round(len(subjects) * val_ratio)))
            n_val_subj = min(n_val_subj, len(subjects) - 1)
            val_subjs = set(subjects[:n_val_subj])

        train_items = [p for p in items if parse_item_ids(p)[0] not in val_subjs]
        valid_items = [p for p in items if parse_item_ids(p)[0] in val_subjs]
        return train_items, valid_items

    if split_mode == 2:
        audio_groups = sorted({_get_audio_group(p, sen_d) for p in items})
        rng.shuffle(audio_groups)
        if len(audio_groups) <= 1:
            val_auds = set()
        else:
            n_val_aud = max(1, int(round(len(audio_groups) * val_ratio)))
            n_val_aud = min(n_val_aud, len(audio_groups) - 1)
            val_auds = set(audio_groups[:n_val_aud])

        train_items = [p for p in items if _get_audio_group(p, sen_d) not in val_auds]
        valid_items = [p for p in items if _get_audio_group(p, sen_d) in val_auds]
        return train_items, valid_items

    if split_mode == 3:
        if train_subjects is not None and valid_subjects is not None:
            tr_subjs = set(train_subjects)
            va_subjs = set(valid_subjects)
            if tr_subjs & va_subjs:
                raise ValueError("`train_subjects` and `valid_subjects` must be disjoint in split_mode=3.")
        else:
            subjects = sorted({parse_item_ids(p)[0] for p in items})
            rng.shuffle(subjects)
            if len(subjects) <= 1:
                va_subjs = set()
                tr_subjs = set(subjects)
            else:
                n_val_subj = max(1, int(round(len(subjects) * val_ratio)))
                n_val_subj = min(n_val_subj, len(subjects) - 1)
                va_subjs = set(subjects[:n_val_subj])
                tr_subjs = set(subjects) - va_subjs

        audio_groups = sorted({_get_audio_group(p, sen_d) for p in items})
        rng.shuffle(audio_groups)
        if len(audio_groups) <= 1:
            va_auds = set()
            tr_auds = set(audio_groups)
        else:
            n_val_aud = max(1, int(round(len(audio_groups) * val_ratio)))
            n_val_aud = min(n_val_aud, len(audio_groups) - 1)
            va_auds = set(audio_groups[:n_val_aud])
            tr_auds = set(audio_groups) - va_auds

        train_items = [
            p
            for p in items
            if parse_item_ids(p)[0] in tr_subjs and _get_audio_group(p, sen_d) in tr_auds
        ]
        valid_items = [
            p
            for p in items
            if parse_item_ids(p)[0] in va_subjs and _get_audio_group(p, sen_d) in va_auds
        ]

        if not train_items:
            raise ValueError(
                f"split_mode=3 produced 0 train items (total={len(items)}, "
                f"tr_subjs={tr_subjs}, va_subjs={va_subjs}, "
                f"n_tr_auds={len(tr_auds)}, n_va_auds={len(va_auds)}). "
                "Try split_mode=0, 1, or 2, or pass explicit train_subjects/valid_subjects."
            )
        return train_items, valid_items

    raise ValueError(f"Unsupported split_mode={split_mode}. Expected 0, 1, 2, or 3.")


def create_dataloaders(
    data_dir: str | Path,
    sen_d: dict[str, str] | None = None,
    token_to_ids: dict[str, int] | None = None,
    blank_idx: int = 0,
    split_mode: int = 0,
    val_ratio: float = 0.25,
    train_subjects: list[str] | set[str] | None = None,
    valid_subjects: list[str] | set[str] | None = None,
    channel_locations: torch.Tensor | None = None,
    channel_names: torch.Tensor | None = None,
    mask_ratio: float = 0.5,
    patch_size: int = 40,
    channel_mask_prob: float = 0.0,
    coord_noise_std: float = 0.01,
    batch_size: int = 32,
    num_workers: int = 4,
    seed: int = 42,
    pin_memory: bool = True,
    is_dist: bool = False,
    norm_mode: str = "minmax",
    minmax_range: tuple[float, float] = (0.0, 1.0),
    valid_mask_ratio: float | None = None,
    collate_fn: Callable = ctc_collate_fn,
) -> tuple[DataLoader, DataLoader]:
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Directory {root} does not exist.")

    all_items = sorted(root.rglob("*.txt"))
    print(f"Total .txt files found: {len(all_items)}")
    if all_items:
        print("Sample stems:", [p.stem for p in all_items[:5]])
        print("Subjects found:", sorted({parse_item_ids(p)[0] for p in all_items}))
        print("Audio groups found:", len({_get_audio_group(p, sen_d) for p in all_items}))

    train_items, valid_items = _split_items_by_mode(
        all_items=all_items,
        split_mode=split_mode,
        val_ratio=val_ratio,
        seed=seed,
        sen_d=sen_d,
        train_subjects=train_subjects,
        valid_subjects=valid_subjects,
    )

    shared_locs = (
        get_egi_128_locations()
        if channel_locations is None
        else channel_locations.float()
    )
    shared_names = (
        torch.arange(shared_locs.shape[0], dtype=torch.long)
        if channel_names is None
        else channel_names.long()
    )

    train_dataset = CTCLoader(
        items=train_items,
        sen_d=sen_d,
        token_to_ids=token_to_ids,
        blank_idx=blank_idx,
        channel_locations=shared_locs,
        channel_names=shared_names,
        mask_ratio=mask_ratio,
        patch_size=patch_size,
        channel_mask_prob=channel_mask_prob,
        coord_noise_std=coord_noise_std,
        norm_mode=norm_mode,
        minmax_range=minmax_range,
    )

    valid_dataset = CTCLoader(
        items=valid_items,
        sen_d=sen_d,
        token_to_ids=token_to_ids,
        blank_idx=blank_idx,
        channel_locations=shared_locs,
        channel_names=shared_names,
        mask_ratio=mask_ratio if valid_mask_ratio is None else valid_mask_ratio,
        patch_size=patch_size,
        channel_mask_prob=0.0,
        coord_noise_std=0.0,
        norm_mode=norm_mode,
        minmax_range=minmax_range,
    )

    train_sampler = (
        DistributedSampler(train_dataset, shuffle=True, seed=seed)
        if (is_dist and len(train_dataset) > 0)
        else None
    )
    valid_sampler = (
        DistributedSampler(valid_dataset, shuffle=False, seed=seed)
        if (is_dist and len(valid_dataset) > 0)
        else None
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(train_sampler is None and len(train_dataset) > 0),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=valid_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )

    return train_loader, valid_loader


if __name__ == "__main__":
    cache_dir = Path("Data/52SyllData/SenCache")
    data_dir = Path("Data/52SyllData/CacheData")

    with open(cache_dir / "sen_d.pkl", "rb") as f:
        sen_d = pickle.load(f)
    with open(cache_dir / "token_to_ids.pkl", "rb") as f:
        token_to_ids = pickle.load(f)
    with open(cache_dir / "ids_to_token.pkl", "rb") as f:
        ids_to_token = pickle.load(f)

    train_loader, valid_loader = create_dataloaders(
        data_dir=data_dir,
        sen_d=sen_d,
        token_to_ids=token_to_ids,
        blank_idx=0,
        split_mode=0,
        val_ratio=0.25,
        train_subjects=None,
        valid_subjects=None,
        batch_size=4,
        num_workers=0,
        seed=42,
    )

    print("Train batches:", len(train_loader), "| Valid batches:", len(valid_loader))
    if len(train_loader) > 0:
        batch = next(iter(train_loader))
        print("x shape:", batch["x"].shape)
        print("targets shape:", batch["targets"].shape)
        print("target_lengths:", batch["target_lengths"])
        print("texts:", batch["texts"])
        print("decoded tokens:", [ids_to_token[int(i)] for i in batch["targets"]])