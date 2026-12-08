import argparse
from pathlib import Path
from tqdm.auto import tqdm


def find_best_model(parent_dir: Path) -> tuple[str | None, float]:
    log_files = sorted(parent_dir.rglob("*.log"))
    best_loss = float("inf")
    best_log: str | None = None

    for log_file in tqdm(log_files, desc="Scanning logs"):
        with log_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if "New best val_rec_loss =" not in line:
                    continue

                try:
                    loss = float(line.split("=", maxsplit=1)[-1].strip())
                except ValueError:
                    continue

                if loss < best_loss:
                    best_loss = loss
                    best_log = str(log_file)

    return best_log, best_loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Finds model with least validation loss.")
    parser.add_argument("dir", type=Path, help="Path to parent directory containing .log files")
    args = parser.parse_args()

    best_log, best_loss = find_best_model(args.dir)
    if best_log is None:
        print("No matching loss entries found.")
    else:
        print(f"Best log: {best_log} | val_rec_loss: {best_loss}")