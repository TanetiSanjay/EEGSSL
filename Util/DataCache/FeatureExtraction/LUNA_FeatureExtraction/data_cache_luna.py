import sys
import mne
from pathlib import Path
sys.path.append(str(Path.cwd()))

import torch
import pickle
import numpy as np

from typing    import List
from tqdm.auto import tqdm
from einops    import rearrange
from collections import defaultdict
from Util.Models.LUNA_PEFT.luna_peft import load_finetuned_luna_for_features


def normalize_window(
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


def get_egi_128_locations(montage_name: str = "GSN-HydroCel-128") -> torch.Tensor:
    montage = mne.channels.make_standard_montage(montage_name)
    pos_map = montage.get_positions()["ch_pos"]

    ch_names = [f"E{i}" for i in range(1, 129)]
    missing  = [ch for ch in ch_names if ch not in pos_map]
    if missing:
        raise KeyError(f"Channels missing from {montage_name}: {missing[:5]}")

    coords = np.stack([pos_map[ch] for ch in ch_names], axis=0).astype(np.float32)  # (128, 3)
    return torch.from_numpy(coords)


def patchify_data(
    data       : np.ndarray,
    patch_size : int,
) -> np.ndarray:
    t_len = data.shape[1]
    if t_len == 0:
        return np.zeros((data.shape[0], patch_size), dtype=data.dtype)

    rem = t_len % patch_size
    if rem == 0:
        return data

    pad_len = patch_size - rem
    out = np.zeros((data.shape[0], t_len + pad_len), dtype=data.dtype)
    out[:, :t_len] = data
    return out


def extract_sentences_signal(
    model           : torch.nn.Module,
    signal          : np.ndarray,
    audio_file      : str | Path,
    sampling_rate   : float = 250.0,
    patch_size      : int   = 40,
    device          : str   = "cpu",
    mode            : str   = "znorm"
):
    
    syll_data_dict   = {}
    sen_data         = []
    
    with open(audio_file, "r") as f:
        for line in f:
            start, end, syllable    = line.split(" ")
            
            start_idx   = int(float(start) * sampling_rate)
            end_idx     = int(float(end)   * sampling_rate)
            
            syll_data   = patchify_data(signal[:, start_idx:end_idx], patch_size)
            syll_data   = torch.from_numpy(syll_data).to(device)

            
            syll_data   = normalize_window(syll_data, mode=mode).unsqueeze(0).float()
            
            num_patches = syll_data.shape[-1] // patch_size
            syll_data   = syll_data.view(num_patches, 128, patch_size)
            pos_embed   = get_egi_128_locations().unsqueeze(0).to(device)
            channel_ind = torch.arange(128, dtype = torch.long, device = device)

            
            features    = model(syll_data, mask = None, channel_locations=pos_embed, channel_names = channel_ind).cpu()
            features    = features.view(1, num_patches, features.shape[-1]).numpy()[0]
            
            syll_data_dict[syllable] = features
            sen_data.append(features)
            
    
    return syll_data_dict, sen_data
    

@torch.no_grad()
def write_features(
    model       : torch.nn.Module,
    parent_dir  : Path | str,
    audio_dir   : Path | str,
    device      : str       = "cuda",
    skip_subjs  : List[str] = None,
    test_subjs  : List[str] = None,
    norm_window : str       = "zscore",
):
    model.eval()
    model = model.to(device)
    
    if isinstance(parent_dir, str): parent_dir = Path(parent_dir)
    if isinstance(audio_dir, str) : audio_dir  = Path(audio_dir)
    
    items = sorted([i.resolve() for i in parent_dir.rglob("*.txt")])
    
    train_sentences = defaultdict(list[np.ndarray])
    valid_sentences = defaultdict(list[np.ndarray])
    
    train_syllables = defaultdict(list[np.ndarray])
    valid_syllables = defaultdict(list[np.ndarray])
    
    pbar    = tqdm(items, desc="Extracting LUNA features: ")

    for i in pbar:
        pbar.set_description_str(f"Processing {i.name} :")
        
        if skip_subjs: 
            if i.name in any(skip_subjs): continue
            
        data        = np.loadtxt(i)[:-1, :]
        audio_id    = i.name.split("_")[-1].lower()
        audio_file  = audio_dir / f"{audio_id.split(".txt")[0]}.lab" 
        sen_key     = i.name.split("_")[-1].split(".")[0].lower()
        
        try: 
            with open(audio_file, "r") as f:
                for line in f: continue 
        
        except Exception as e:
            continue
        
        syll_dict, sentences    = extract_sentences_signal(model, data, audio_file, device=device, mode=norm_window)
        
        
        if test_subjs:
            if i.name in any(test_subjs):
                for key, item in syll_dict.items():
                    valid_syllables[key].append(item)

                valid_sentences[sen_key].append(sentences)

                continue
            
        for key, item in syll_dict.items():
            train_syllables[key].append(item)

        train_sentences[sen_key].append(sentences)
        
        
    return train_sentences, train_syllables, valid_sentences, valid_syllables


if __name__ == '__main__':
    model = load_finetuned_luna_for_features(
        ".weights/LUNA_WEIGHTS/LUNA_large.safetensors",
        "runs/large_r16_mask50_zscore_lr5e-5_v1/checkpoints/best_test.pt",
    )
    
    print("\n\n")
    
    train_sentences, train_syllables, valid_sentences, valid_syllables = write_features(
        model,
        parent_dir  = Path("/home/taneti-sanjay/Projects/Research/EEG_Classification/Data/Raw/ChannelsExtractedSegmentedAllChannels"),
        audio_dir   = Path("/home/taneti-sanjay/Projects/Research/EEG_Classification/Data/Audio/audio_25_syllable"),
    )
    

    out_dir = Path("/home/taneti-sanjay/Projects/Research/EEG_Classification/Data/FeatureExtractedData/LUNA_FEATURES")
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs = {
        "train_sentences.pkl" : dict(train_sentences),
        "train_syllables.pkl" : dict(train_syllables),
        "valid_sentences.pkl" : dict(valid_sentences),
        "valid_syllables.pkl" : dict(valid_syllables),
    }

    for fname, obj in outputs.items():
        with open(out_dir / fname, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)