from pathlib import Path
import mne
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler


def get_egi_128_locations(montage_name: str = "GSN-HydroCel-128") -> torch.Tensor:
    """Extracts (128, 3) sensor positions for E1..E128 from MNE's standard montage."""
    montage = mne.channels.make_standard_montage(montage_name)
    pos_map = montage.get_positions()["ch_pos"]

    ch_names = [f"E{i}" for i in range(1, 129)]
    missing  = [ch for ch in ch_names if ch not in pos_map]
    if missing:
        raise KeyError(f"Channels missing from {montage_name}: {missing[:5]}")

    coords = np.stack([pos_map[ch] for ch in ch_names], axis=0).astype(np.float32)  # (128, 3)
    return torch.from_numpy(coords)


def normalize_signal(
    x            : torch.Tensor,
    mode         : str                 = "minmax",
    minmax_range : tuple[float, float] = (0.0, 1.0),
    eps          : float               = 1e-8,
) -> torch.Tensor:
    """
    Per-sample, per-channel normalization over time. x: (C, T).

    - "minmax": rescale each channel to `minmax_range` (default [0, 1])
    - "zscore": zero mean / unit std per channel
    - "none"  : only NaN/Inf cleanup
    Flat channels (max == min) map to the low end of the range instead of producing NaN.
    """
    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    if mode == "none":
        return x

    if mode == "minmax":
        lo, hi = minmax_range
        x_min  = x.min(dim=-1, keepdim=True).values
        x_max  = x.max(dim=-1, keepdim=True).values
        scale  = (x_max - x_min).clamp_min(eps)
        return lo + (x - x_min) / scale * (hi - lo)

    if mode == "zscore":
        mean = x.mean(dim=-1, keepdim=True)
        std  = x.std(dim=-1, keepdim=True).clamp_min(eps)
        return (x - mean) / std

    raise ValueError(f"Unknown norm_mode '{mode}' (use 'minmax', 'zscore' or 'none').")


class LUNALoader(Dataset):
    def __init__(
        self,
        root_dir          : Path | str,
        channel_locations : torch.Tensor | None = None,
        channel_names     : torch.Tensor | None = None,
        mask_ratio        : float               = 0.50,
        patch_size        : int                 = 40,
        channel_mask_prob : float               = 0.0,
        coord_noise_std   : float               = 0.01,
        norm_mode         : str                 = "minmax",
        minmax_range      : tuple[float, float] = (0.0, 1.0),
    ):
        super().__init__()

        root = Path(root_dir) if isinstance(root_dir, str) else root_dir

        if not root.exists():
            raise FileNotFoundError(f"Directory {root} does not exist.")

        self.items             = sorted(root.rglob("*.npy"))
        self.mask_ratio        = mask_ratio
        self.patch_size        = patch_size
        self.channel_mask_prob = channel_mask_prob
        self.coord_noise_std   = coord_noise_std
        self.norm_mode         = norm_mode
        self.minmax_range      = minmax_range

        base_locs = (
            get_egi_128_locations()
            if channel_locations is None
            else channel_locations.float()
        )
        self.channel_locations = base_locs  # (128, 3)
        self.channel_names     = (
            torch.arange(self.channel_locations.shape[0], dtype=torch.long)
            if channel_names is None
            else channel_names.long()
        )

    def __len__(self): return len(self.items)

    def _make_mask(self, num_channels: int, time_len: int) -> torch.Tensor:
        if self.mask_ratio <= 0.0:
            return torch.zeros((num_channels, time_len), dtype=torch.bool)

        num_patches = time_len // self.patch_size
        patch_mask  = torch.rand(num_channels, num_patches) < self.mask_ratio

        if num_patches > 1:
            for c in range(num_channels):
                if patch_mask[c].all():
                    patch_mask[c, torch.randint(0, num_patches, (1,))] = False
                elif not patch_mask[c].any():
                    patch_mask[c, torch.randint(0, num_patches, (1,))] = True

        # Expand (C, num_patches) -> (C, T)
        mask = patch_mask.repeat_interleave(self.patch_size, dim=1)

        if self.channel_mask_prob > 0.0:
            drop_ch = torch.rand(num_channels) < self.channel_mask_prob
            mask[drop_ch] = True

        return mask

    def _get_noisy_locations(self) -> torch.Tensor:
        locs = self.channel_locations.clone()
        if self.coord_noise_std > 0.0:
            locs = locs + torch.randn_like(locs) * self.coord_noise_std
        return locs

    def __getitem__(self, idx):
        data = np.load(self.items[idx])  # (T, C) = (120, 128)

        tensor_data = torch.from_numpy(np.asarray(data, dtype=np.float32)).T.contiguous()  # (128, 120)
        tensor_data = normalize_signal(tensor_data, self.norm_mode, self.minmax_range)     # per-channel, over time
        num_channels, time_len = tensor_data.shape
        mask        = self._make_mask(num_channels=num_channels, time_len=time_len)
        locs        = self._get_noisy_locations()

        return {
            "x"                 : tensor_data,         # (128, 120)
            "mask"              : mask,                # (128, 120)
            "channel_locations" : locs,                # (128, 3)
            "channel_names"     : self.channel_names,  # (128,)
        }


def create_dataloaders(
    train_dir         : str | Path,
    valid_dir         : str | Path,
    channel_locations : torch.Tensor | None = None,
    channel_names     : torch.Tensor | None = None,
    mask_ratio        : float               = 0.5,
    patch_size        : int                 = 40,
    channel_mask_prob : float               = 0.0,
    coord_noise_std   : float               = 0.01,
    batch_size        : int                 = 32,
    num_workers       : int                 = 4,
    seed              : int                 = 42,
    pin_memory        : bool                = True,
    is_dist           : bool                = False,
    norm_mode         : str                 = "minmax",
    minmax_range      : tuple[float, float] = (0.0, 1.0),
    valid_mask_ratio  : float | None        = None,   # None -> same as mask_ratio
) -> tuple[DataLoader, DataLoader]:
    """
    Creates train and valid DataLoaders with (B, C, T) tensors, MNE coordinates, and channel indices.
    """

    shared_locs  = get_egi_128_locations() if channel_locations is None else channel_locations.float()
    shared_names = (
        torch.arange(shared_locs.shape[0], dtype=torch.long)
        if channel_names is None
        else channel_names.long()
    )

    train_dataset = LUNALoader(
        train_dir,
        channel_locations = shared_locs,
        channel_names     = shared_names,
        mask_ratio        = mask_ratio,
        patch_size        = patch_size,
        channel_mask_prob = channel_mask_prob,
        coord_noise_std   = coord_noise_std,
        norm_mode         = norm_mode,
        minmax_range      = minmax_range,
    )
    valid_dataset = LUNALoader(
        valid_dir,
        channel_locations = shared_locs,
        channel_names     = shared_names,
        mask_ratio        = mask_ratio if valid_mask_ratio is None else valid_mask_ratio,
        patch_size        = patch_size,
        channel_mask_prob = 0.0,
        coord_noise_std   = 0.0,
        norm_mode         = norm_mode,
        minmax_range      = minmax_range,
    )

    train_sampler = (
        DistributedSampler(train_dataset, shuffle=True, seed=seed, drop_last=True)
        if is_dist
        else None
    )
    valid_sampler = (
        DistributedSampler(valid_dataset, shuffle=False, seed=seed, drop_last=False)
        if is_dist
        else None
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size       = batch_size,
        shuffle          = (train_sampler is None),
        sampler          = train_sampler,
        num_workers      = num_workers,
        pin_memory       = pin_memory,
        persistent_workers = num_workers > 0,
        drop_last        = True,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size       = batch_size,
        shuffle          = False,
        sampler          = valid_sampler,
        num_workers      = num_workers,
        pin_memory       = pin_memory,
        persistent_workers = num_workers > 0,
    )

    return train_loader, valid_loader


if __name__ == '__main__':
    train_loader, valid_loader = create_dataloaders(
        train_dir       = "Data/NP_DATA",
        valid_dir       = "Data/NP_DATA_VALID",
        coord_noise_std = 0.01,
        is_dist         = False,
        batch_size      = 256
    )

    item = next(iter(train_loader))

    print("x shape      :", item["x"].shape)                  # (B, 128, 120)
    print("mask shape   :", item["mask"].shape)               # (B, 128, 120)
    print("locs shape   :", item["channel_locations"].shape)  # (B, 128, 3)
    print("names shape  :", item["channel_names"].shape)      # (B, 128)
    print("x min / max  :", item["x"].min().item(), item["x"].max().item())  # expect 0.0 / 1.0