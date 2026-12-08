import pickle
import random
from collections import Counter
from pathlib import Path
from tqdm.auto import tqdm


def get_sen_ids(
    aud_dir: Path | str,
    blank_idx: int = 0,
):
    aud_dir = Path(aud_dir)
    labs = sorted(aud_dir.rglob("*.lab"))

    sen_d: dict[str, str] = {}
    ids: set[str] = set()

    for item in tqdm(labs, desc="Reading .lab files"):
        audio_id = item.stem

        with open(item, "r", encoding="utf-8") as f:
            sentence = []
            for line in f:
                line = line.strip()
                if not line:
                    continue
                _, _, label = line.split("\t")
                clean_label = label.strip()
                ids.add(clean_label)
                sentence.append(clean_label)

        sen_d[audio_id] = " ".join(sentence)

    sorted_tokens = sorted(ids)
    ids_to_token: dict[int, str] = {blank_idx: "<blank>"}
    next_idx = 0
    for tok in sorted_tokens:
        while next_idx == blank_idx:
            next_idx += 1
        ids_to_token[next_idx] = tok
        next_idx += 1

    return sen_d, ids_to_token


def split_sentences_25pct_all_syllables(
    sen_d: dict[str, str],
    test_ratio: float = 0.25,
    require_syllables_in_test: bool = False,
    seed: int = 42,
):
    rng = random.Random(seed)
    items = list(sen_d.items())
    rng.shuffle(items)

    n_total = len(items)
    target_test = max(1, round(n_total * test_ratio)) if n_total > 1 else 0

    all_syllables = {tok for _, sent in items for tok in sent.split()}
    syllable_counts = Counter(tok for _, sent in items for tok in sent.split())
    singleton_syllables = {tok for tok, cnt in syllable_counts.items() if cnt == 1}

    test_keys: set[str] = set()
    train_keys: set[str] = set()

    # Keep sentences containing singleton syllables in train so every syllable is seen during training
    for aid, sent in items:
        if any(tok in singleton_syllables for tok in sent.split()):
            train_keys.add(aid)

    # Optionally cover non-singleton syllables in the test set as well
    if require_syllables_in_test and target_test > 0:
        covered_in_test: set[str] = set()
        candidates = [
            (aid, set(sent.split()))
            for aid, sent in items
            if aid not in train_keys and len(test_keys) < target_test
        ]
        while len(test_keys) < target_test and candidates:
            best_idx = max(
                range(len(candidates)),
                key=lambda i: len((candidates[i][1] - covered_in_test) - singleton_syllables),
            )
            aid, toks = candidates.pop(best_idx)
            gain = len((toks - covered_in_test) - singleton_syllables)
            if gain == 0 and len(test_keys) >= target_test:
                break
            test_keys.add(aid)
            covered_in_test |= toks

    # Fill remaining test slots up to target_test without removing any syllable from train
    remaining_train_pool: list[str] = []
    for aid, _ in items:
        if aid in train_keys or aid in test_keys:
            continue
        if len(test_keys) < target_test:
            other_train_toks = {
                tok
                for k, s in items
                if k not in test_keys and k != aid and k not in train_keys
                for tok in s.split()
            } | {
                tok for k, s in items if k in train_keys for tok in s.split()
            }
            if all_syllables.issubset(other_train_toks):
                test_keys.add(aid)
                continue
        remaining_train_pool.append(aid)

    train_keys.update(remaining_train_pool)

    train_sen_d = {k: sen_d[k] for k, _ in items if k in train_keys}
    test_sen_d = {k: sen_d[k] for k, _ in items if k in test_keys}

    train_syls = {tok for s in train_sen_d.values() for tok in s.split()}
    test_syls = {tok for s in test_sen_d.values() for tok in s.split()}

    print(f"Total sentences: {n_total}")
    print(f"Train sentences: {len(train_sen_d)} ({len(train_sen_d) / n_total:.1%})")
    print(f"Test sentences:  {len(test_sen_d)} ({len(test_sen_d) / n_total:.1%})")
    print(f"Syllables in train: {len(train_syls)}/{len(all_syllables)}")
    print(f"Syllables in test:  {len(test_syls)}/{len(all_syllables)}")

    return train_sen_d, test_sen_d


def save_cache_pkl(
    cache_dir: Path | str,
    sen_d: dict[str, str],
    ids_to_token: dict[int, str],
    train_sen_d: dict[str, str],
    test_sen_d: dict[str, str],
):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    token_to_ids = {tok: idx for idx, tok in ids_to_token.items()}

    artifacts = {
        "sen_d.pkl": sen_d,
        "ids_to_token.pkl": ids_to_token,
        "token_to_ids.pkl": token_to_ids,
        "train_sen_d.pkl": train_sen_d,
        "test_sen_d.pkl": test_sen_d,
    }

    for filename, obj in artifacts.items():
        out_file = cache_dir / filename
        with open(out_file, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Saved {out_file}")


if __name__ == "__main__":
    sen_d, ids_to_token = get_sen_ids("Data/52SyllData/Audio", blank_idx=0)
    train_sen_d, test_sen_d = split_sentences_25pct_all_syllables(
        sen_d,
        test_ratio=0.25,
        require_syllables_in_test=True,
        seed=42,
    )
    save_cache_pkl(
        cache_dir="Data/52SyllData/SenCache",
        sen_d=sen_d,
        ids_to_token=ids_to_token,
        train_sen_d=train_sen_d,
        test_sen_d=test_sen_d,
    )