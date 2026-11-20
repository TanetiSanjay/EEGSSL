import json
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from tqdm import tqdm


def pad_zeroes(item: np.ndarray, sample_len: int) -> np.ndarray:
    """Pad time axis (axis 0) with zeros up to the next multiple of sample_len."""
    rem = item.shape[0] % sample_len
    if rem == 0:
        return item
    pad_len = sample_len - rem
    pad = np.zeros((pad_len, item.shape[1]), dtype=item.dtype)
    return np.vstack([item, pad])


def extract_keys(path: Path) -> np.ndarray:
    data = loadmat(path)
    for _, item in data.items():
        if isinstance(item, np.ndarray) and item.ndim == 2 and item.shape[0] == 129:
            return item[:-1, :]  # drop zero-padded 129th channel -> (128, T)
    raise ValueError(f"No (129, T) EEG array found in {path}")


def patchify_data(
    parent_dir: Path,
    out_dir: Path,
    sample_len: int = 120,
    drop_last: bool = True,
    marker: str = "_band_0_60_notch50_fil.mat",
    manifest_path: Path | None = None,
) -> None:
    out_dir.mkdir(exist_ok=True, parents=True)

    if marker is None:
        items = sorted(parent_dir.rglob("*.mat"))
    else:
        items = sorted(parent_dir.rglob(f"*{marker}"))

    manifest = []

    for file_idx, mat_path in enumerate(tqdm(items)):
        data = extract_keys(mat_path).T  # (T, 128)

        if not drop_last:
            data = pad_zeroes(data, sample_len)

        num_windows = data.shape[0] // sample_len
        if num_windows == 0:
            continue

        windows = data[: num_windows * sample_len, :].reshape(
            num_windows, sample_len, 128
        )

        for j in range(num_windows):
            rel_name = f"{file_idx}_{j}.npy"
            np.save(out_dir / rel_name, windows[j].astype(np.float32))
            manifest.append({
                "file": rel_name,
                "source_file": str(mat_path.relative_to(parent_dir)),
                "file_idx": file_idx,
                "window_idx": j,
                "shape": [sample_len, 128],
            })

    if manifest_path is not None:
        manifest_path.parent.mkdir(exist_ok=True, parents=True)
        manifest_path.write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    patchify_data(
        parent_dir=Path("Data/TIMIT_HEARONLY/Timit_Hear_Only_Sa1-Sa2"),
        out_dir=Path("Data/NP_DATA_VALID"),
        sample_len=120,
        drop_last=True,
        manifest_path=Path("Data/NP_DATA/manifest.json"),
        marker="_band_0_60_notch50_fil (1).mat"
    )