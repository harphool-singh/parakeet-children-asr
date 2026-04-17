"""
Prepare NeMo manifest files from competition data.
Filters clips > 25 seconds and splits 95/5 train/val.
"""
import json
import sys
from pathlib import Path
from sklearn.model_selection import train_test_split
import pandas as pd
from loguru import logger

# ─────────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────────
BASE_DIR      = Path("C:/Users/AIDSHPCLAB04/Desktop/pasketti-asr")
AUDIO_DIR = BASE_DIR / "data" / "audio" / "audio"
TRANSCRIPT    = BASE_DIR / "data" / "transcripts" / "train_word_transcripts.jsonl"
MANIFEST_DIR  = BASE_DIR / "data" / "processed" / "ortho_dataset"

# ─────────────────────────────────────────────
#  SETTINGS
# ─────────────────────────────────────────────
MAX_DURATION  = 25.0   # filter clips longer than this
MIN_DURATION  = 0.5    # filter clips shorter than this
VAL_SIZE      = 0.05   # 5% validation
RANDOM_STATE  = 42

# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  PREPARING NEMO MANIFESTS")
    print("=" * 60)

    # ── Create output directory ──
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load transcripts ──
    logger.info(f"Loading transcripts from {TRANSCRIPT}")
    records = []
    with open(TRANSCRIPT, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    df = pd.DataFrame(records)
    logger.info(f"Loaded {len(df):,} utterances")

    # ── Convert audio paths to absolute paths ──
    df["audio_filepath"] = df["audio_path"].map(
        lambda p: str(AUDIO_DIR / Path(p).name)
    )

    # ── Rename columns for NeMo format ──
    df = df.rename(columns={
        "audio_duration_sec": "duration",
        "orthographic_text": "text",
    })

    # ── Keep only required NeMo columns ──
    df = df[["audio_filepath", "duration", "text"]]

    # ── Filter short clips ──
    before = len(df)
    df = df[df["duration"] >= MIN_DURATION]
    logger.info(f"Removed {before - len(df):,} clips shorter than {MIN_DURATION}s")

    # ── Filter long clips ──
    before = len(df)
    df = df[df["duration"] <= MAX_DURATION]
    logger.info(f"Removed {before - len(df):,} clips longer than {MAX_DURATION}s")

    logger.info(f"Remaining utterances: {len(df):,}")

    # ── Verify audio files exist ──
    logger.info("Verifying audio files exist...")
    missing = df[~df["audio_filepath"].map(lambda p: Path(p).exists())]
    if len(missing) > 0:
        logger.warning(f"{len(missing):,} audio files not found — removing")
        df = df[df["audio_filepath"].map(lambda p: Path(p).exists())]

    logger.info(f"Valid utterances: {len(df):,}")

    # ── Split 95/5 train/val ──
    train_df, val_df = train_test_split(
        df,
        test_size=VAL_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    logger.info(f"Train: {len(train_df):,} | Val: {len(val_df):,}")

    # ── Save manifests ──
    train_path = MANIFEST_DIR / "train_manifest.jsonl"
    val_path   = MANIFEST_DIR / "val_manifest.jsonl"

    train_df.to_json(train_path, orient="records", lines=True)
    val_df.to_json(val_path, orient="records", lines=True)

    logger.info(f"Train manifest: {train_path}")
    logger.info(f"Val manifest:   {val_path}")

    # ── Summary ──
    total_hours = df["duration"].sum() / 3600
    train_hours = train_df["duration"].sum() / 3600
    val_hours   = val_df["duration"].sum() / 3600

    print(f"\n{'='*60}")
    print(f"  MANIFEST PREPARATION COMPLETE!")
    print(f"{'='*60}")
    print(f"  Total    : {len(df):,} utterances ({total_hours:.1f} hours)")
    print(f"  Train    : {len(train_df):,} utterances ({train_hours:.1f} hours)")
    print(f"  Val      : {len(val_df):,} utterances ({val_hours:.1f} hours)")
    print(f"  Saved to : {MANIFEST_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()