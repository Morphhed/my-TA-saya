"""Plot kurva fine-tuning TA 1 dari TensorBoard atau log terminal lama."""
import argparse
import csv
import json
import math
import re
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {
    "baseline": "Baseline ImageNet + CBAM",
    "frozen": "Ablasi A - Frozen",
    "layer4": "Ablasi B - Layer4",
    "full": "Ablasi C - Full",
}
TAGS = {
    "train_loss": "Training/Epoch_Loss",
    "train_accuracy": "Training/Epoch_Accuracy",
    "val_loss": "Validation/Loss",
    "val_accuracy": "Validation/Accuracy",
    "val_roc_auc": "Validation/ROC_AUC",
    "selection_score": "Validation/Selection_Score",
}
FIELDS = ["epoch", *TAGS]
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|[-+]?nan"
EPOCH_PATTERN = re.compile(
    r"(?P<warm>Warm-up\s+)?Epoch\s*\[(?P<epoch>\d+)/(?P<total>\d+)\]"
    r"\s*\|\s*Loss:\s*(?P<loss>" + NUMBER + r")"
    r"\s*\|\s*Val Acc:\s*(?P<acc>" + NUMBER + r")"
    r"\s*\|\s*Val AUC:\s*(?P<auc>" + NUMBER + r")", re.IGNORECASE
)
BEST_PATTERN = re.compile(r"\[Checkpoint\]\s*Best validation score:.*?\|\s*Epoch:\s*(\d+)", re.IGNORECASE)
ANSI_PATTERN = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def finite(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (ValueError, TypeError):
        return None


def read_tensorboard(directory):
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError as exc:
        raise RuntimeError("TensorBoard diperlukan. Jalankan: python -m pip install tensorboard") from exc
    if not directory.is_dir():
        raise FileNotFoundError(f"Folder TensorBoard tidak ditemukan: {directory}")
    events = EventAccumulator(str(directory), size_guidance={"scalars": 0})
    events.Reload()
    available = set(events.Tags().get("scalars", []))
    rows = {}
    for field, tag in TAGS.items():
        if tag not in available:
            continue
        for event in events.Scalars(tag):
            rows.setdefault(event.step, {"epoch": event.step})[field] = finite(event.value)
    if not rows or not any("train_loss" in row and "val_accuracy" in row for row in rows.values()):
        raise ValueError(f"Tag fine-tuning tidak ditemukan di {directory}. Tag tersedia: {sorted(available)}")
    return [rows[k] for k in sorted(rows)]


def read_terminal_log(path):
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16")
    elif b"\x00" in raw[:200]:
        text = raw.decode("utf-16-le")
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1252")
    text = ANSI_PATTERN.sub("", text)
    rows = {}
    warmup = None
    for match in EPOCH_PATTERN.finditer(text):
        epoch = int(match["epoch"])
        if epoch in rows:
            raise ValueError(f"Epoch {epoch} muncul lebih dari sekali di {path}. Gunakan log satu run saja.")
        if match["warm"]:
            warmup = int(match["total"])
        rows[epoch] = {
            "epoch": epoch,
            "train_loss": finite(match["loss"]),
            "val_accuracy": finite(match["acc"]),
            "val_roc_auc": finite(match["auc"]),
        }
    if not rows:
        raise ValueError(f"Tidak ditemukan baris epoch fine-tuning pada {path}")
    checkpoints = BEST_PATTERN.findall(text)
    return [rows[k] for k in sorted(rows)], {
        "warmup_epochs": warmup,
        "best_epoch": int(checkpoints[-1]) if checkpoints else None,
        "source": str(path.resolve()),
        "source_type": "terminal",
    }


def parse_assignments(values, argument):
    result = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"{argument} harus berbentuk strategi=nilai")
        key, item = value.split("=", 1)
        if key not in LABELS or not item or key in result:
            raise ValueError(f"{argument} tidak valid atau duplikat: {value}")
        result[key] = item
    return result


def read_run(strategy, config, run_id=None):
    checkpoint = config.FINETUNE_CHECKPOINTS[strategy]
    model_name = checkpoint.name.removesuffix("_finetuned_best.pth")
    root = config.FINETUNE_RUNS_DIR / model_name
    if run_id:
        if not re.fullmatch(r"\d{8}_\d{6}_\d{6}", run_id):
            raise ValueError(f"ID run tidak valid: {run_id}")
        run = root / run_id
    else:
        runs = sorted(p for p in root.iterdir() if p.is_dir() and (p / "training_complete.json").is_file()) if root.is_dir() else []
        if not runs:
            raise FileNotFoundError(f"Belum ada run selesai untuk {strategy} di {root}")
        run = runs[-1]
    marker = run / "training_complete.json"
    if not marker.is_file():
        raise FileNotFoundError(f"Run belum selesai atau metadata hilang: {run}")
    metadata = json.loads(marker.read_text(encoding="utf-8"))
    if metadata.get("strategy") != strategy or metadata.get("model_name") != model_name:
        raise ValueError(f"Metadata strategi tidak cocok: {marker}")
    rows = read_tensorboard(run / "tensorboard")
    expected = metadata.get("epochs")
    if expected and [row["epoch"] for row in rows] != list(range(1, expected + 1)):
        raise ValueError(f"Epoch TensorBoard tidak lengkap untuk run {run}")
    metadata.update(source=str(run.resolve()), source_type="tensorboard")
    return rows, metadata


def series(rows, field):
    return [(row["epoch"], row[field]) for row in rows if row.get(field) is not None]


def draw_line(ax, rows, field, label):
    points = series(rows, field)
    if points:
        x, y = zip(*points)
        ax.plot(x, y, label=label, linewidth=1.8)
    return bool(points)


def decorate(ax, metadata, ylabel):
    warmup = metadata.get("warmup_epochs")
    best = metadata.get("best_epoch")
    if warmup:
        ax.axvline(warmup + 0.5, linestyle="--", color="gray", alpha=0.7, label="Akhir warm-up")
    if best:
        ax.axvline(best, linestyle=":", color="black", alpha=0.7, label=f"Best epoch {best}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(fontsize=8)


def plot_strategy(strategy, rows, metadata, out):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, fields, ylabel in [
        (axes[0], [("train_loss", "Train"), ("val_loss", "Validation")], "Cross-entropy loss"),
        (axes[1], [("train_accuracy", "Train"), ("val_accuracy", "Validation")], "Accuracy"),
        (axes[2], [("val_roc_auc", "Validation")], "ROC-AUC"),
    ]:
        found = False
        for field, label in fields:
            found = draw_line(ax, rows, field, label) or found
        if not found:
            ax.text(0.5, 0.5, "Tidak tersedia", transform=ax.transAxes, ha="center")
        decorate(ax, metadata, ylabel)
        if ylabel in ("Accuracy", "ROC-AUC"):
            ax.set_ylim(0, 1.02)
    fig.suptitle(f"Fine-tuning - {LABELS[strategy]}")
    fig.tight_layout()
    fig.savefig(out / f"4_4_{strategy}_curve.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    with (out / f"4_4_{strategy}_metrics.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def plot_comparison(results, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for strategy, (rows, _) in results.items():
        draw_line(axes[0], rows, "val_accuracy", LABELS[strategy])
        draw_line(axes[1], rows, "val_roc_auc", LABELS[strategy])
    for ax, label in zip(axes, ("Validation accuracy", "Validation ROC-AUC")):
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=8)
    fig.suptitle("Perbandingan fine-tuning TA 1")
    fig.tight_layout()
    fig.savefig(out / "4_4_validation_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=["all", *LABELS], default="all")
    parser.add_argument("--log", action="append", default=[], metavar="STRATEGI=FILE",
                        help="Log terminal lama untuk strategi tertentu; boleh diulang.")
    parser.add_argument("--run", action="append", default=[], metavar="STRATEGI=ID",
                        help="Pilih ID run TensorBoard tertentu; default run selesai terbaru.")
    args = parser.parse_args()
    try:
        import config
        logs = parse_assignments(args.log, "--log")
        runs = parse_assignments(args.run, "--run")
        selected = list(LABELS) if args.strategy == "all" else [args.strategy]
        if (set(logs) | set(runs)) - set(selected):
            raise ValueError("--log/--run harus sesuai strategi yang dipilih.")
        if set(logs) & set(runs):
            raise ValueError("Pilih salah satu dari --log atau --run untuk setiap strategi.")
        results = {}
        for strategy in selected:
            try:
                if strategy in logs:
                    results[strategy] = read_terminal_log(Path(logs[strategy]))
                else:
                    results[strategy] = read_run(strategy, config, runs.get(strategy))
            except (FileNotFoundError, ValueError, RuntimeError) as exc:
                print(f"[Peringatan] {LABELS[strategy]}: {exc}")
        if not results:
            raise RuntimeError("Tidak ada riwayat yang bisa digambar. Gunakan --log atau jalankan finetune_train_curve.py.")
        out = config.OUT_44 / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out.mkdir(parents=True, exist_ok=False)
        summary = {}
        for strategy, (rows, metadata) in results.items():
            plot_strategy(strategy, rows, metadata, out)
            summary[strategy] = metadata
            print(f"[OK] {LABELS[strategy]} | sumber: {metadata['source']}")
            if metadata["source_type"] == "terminal":
                print("[Info] Log lama hanya menyediakan train loss, val accuracy dan val ROC-AUC.")
        plot_comparison(results, out)
        (out / "4_4_sources.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Saved] {out}")
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"[Error] {exc}\n")


if __name__ == "__main__":
    main()
