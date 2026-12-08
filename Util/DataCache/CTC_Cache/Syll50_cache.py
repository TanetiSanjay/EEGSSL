from pathlib import Path
import numpy as np
from scipy.io import loadmat
from tqdm.auto import tqdm


# block-level markers, not sentences -> never cached
SKIP_TAGS = ("SBLS", "EBLS", "SBLE", "EBLE")


def _unwrap_scalar(val):
    arr = np.asarray(val)
    return arr.item() if arr.size == 1 else arr


def cache_single_item(
    item_path: Path,
    out_path: Path,
    one_based_indices: bool = False,
):
    subj_id = item_path.name.split("_")[0]
    sess_id = int(item_path.stem.split("_")[-1][-1])
    data = loadmat(item_path)

    npdata = None
    for _, item in data.items():
        if isinstance(item, np.ndarray) and item.ndim >= 2 and item.shape[0] == 129:
            npdata = item[:-1, :]
            break

    if npdata is None:
        raise ValueError(f"No array with shape[0] == 129 found in {item_path}")

    if "evt_ECI_TCPIP_55513" not in data:
        raise KeyError(f"'evt_ECI_TCPIP_55513' missing in {item_path}")

    events = data["evt_ECI_TCPIP_55513"]
    markers = events[0]
    indices = events[1]
    n_samples = npdata.shape[1]

    # drop block markers BEFORE pairing, so a stray SBLS/EBLS/SBLE/EBLE can never
    # shift the start/end pairing of the sentence markers that follow it
    kept = []
    for m, ix in zip(markers, indices):
        s = str(_unwrap_scalar(m)).strip()
        if any(tag in s for tag in SKIP_TAGS):
            continue
        kept.append((s, int(_unwrap_scalar(ix))))

    for k in range(0, len(kept) - 1, 2):
        s, si = kept[k]
        _, ei = kept[k + 1]
        if one_based_indices:
            si -= 1
            ei -= 1

        si = max(0, si)
        ei = min(n_samples, ei)
        if ei <= si:
            continue

        sent_data = npdata[:, si:ei]
        if sent_data.size == 0 or not np.isfinite(sent_data).all():
            continue

        sent_id = s[:-1] if len(s) > 1 else s
        save_name = out_path / f"{subj_id}_{sess_id:02d}_{sent_id}.txt"
        np.savetxt(save_name, sent_data)


def cache_items(
    mat_dir: Path | str,
    out_dir: Path | str,
    one_based_indices: bool = False,
):
    mat_dir = Path(mat_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mats = sorted(mat_dir.rglob("*.mat"))
    for mat in tqdm(mats):
        cache_single_item(mat, out_dir, one_based_indices=one_based_indices)


if __name__ == "__main__":
    cache_items(
        Path("Data/52SyllData/50_syll_data/0.1-60Hz-Filtered-Data"),
        Path("Data/52SyllData/CacheData"),
        one_based_indices=False,
    )