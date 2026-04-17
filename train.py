"""
Parakeet TDT Adapter Training for Children's Speech Recognition
Fine-tunes only adapter weights (~0.26% of parameters)
"""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["NUMBA_CUDA_DRIVER"] = "C:/Windows/System32/nvcuda.dll"
import json
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# ─────────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────────
BASE_DIR     = Path("C:/Users/AIDSHPCLAB04/Desktop/pasketti-asr")
MANIFEST_DIR = BASE_DIR / "data" / "processed" / "ortho_dataset"
MODEL_DIR    = BASE_DIR / "parakeet" / "model"
OUTPUT_DIR   = BASE_DIR / "parakeet" / "experiments"

TRAIN_MANIFEST = MANIFEST_DIR / "train_manifest.jsonl"
VAL_MANIFEST   = MANIFEST_DIR / "val_manifest.jsonl"
PARAKEET_MODEL = MODEL_DIR / "parakeet-tdt-0.6b-v2.nemo"
YAML_PATH      = BASE_DIR / "asr_benchmark" / "assets" / "asr_adaptation.yaml"

# ─────────────────────────────────────────────
#  SETTINGS — Optimized for our hardware
# ─────────────────────────────────────────────
DEVICES         = 1
PRECISION       = "bf16-mixed"
BATCH_SIZE      = 16     # Safe for 24GB VRAM
NUM_WORKERS     = 0      # Windows multiprocessing fix
MAX_STEPS       = 8000   # More than their 5000
VAL_INTERVAL    = 700    # Faster than their 500
LOG_STEPS       = 50
LR              = 0.001
WEIGHT_DECAY    = 0.0
WARMUP_STEPS    = 500

# ─────────────────────────────────────────────
#  IMPORTS
# ─────────────────────────────────────────────
print("Loading libraries...")
import torch
import lightning.pytorch as pl
from omegaconf import OmegaConf, open_dict
from nemo.collections.asr.models import ASRModel
from nemo.utils.exp_manager import exp_manager
from nemo.utils.trainer_utils import resolve_trainer_cfg
from loguru import logger

from asr_benchmark.nemo_adapter import (
    add_global_adapter_cfg,
    patch_transcribe_lhotse,
    update_model_cfg,
    update_model_config_to_support_adapter,
)

# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  PARAKEET ADAPTER TRAINING")
    print("=" * 60)
    print(f"\nGPU  : {torch.cuda.get_device_name(0)}")
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"VRAM : {vram:.1f} GB")
    print(f"Steps: {MAX_STEPS}")
    print(f"Batch: {BATCH_SIZE}")
    print(f"LR   : {LR}")

    torch.set_float32_matmul_precision("high")

    # ── Verify files exist ──
    for path, name in [
        (TRAIN_MANIFEST, "Train manifest"),
        (VAL_MANIFEST,   "Val manifest"),
        (PARAKEET_MODEL, "Parakeet model"),
        (YAML_PATH,      "YAML config"),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"{name} not found: {path}")
        print(f"✅ {name}: {path}")

    # ── Load base config ──
    print("\nLoading config...")
    cfg = OmegaConf.load(YAML_PATH)

    # ── Override config ──
    overrides = OmegaConf.create({
        "model": {
            "pretrained_model": str(PARAKEET_MODEL),
            "adapter": {
                "adapter_name": "asr_children_orthographic",
                "adapter_type": "linear",
                "adapter_module_name": "encoder",
                "adapter_state_dict_name": "adapter_weights.pt",
                "linear": {
                    "in_features": 1024,
                    "dim": 256,
                    "activation": "relu",
                    "norm_position": "pre",
                    "dropout": 0.1,
                },
            },
            "train_ds": {
                "manifest_filepath": str(TRAIN_MANIFEST),
                "batch_size": BATCH_SIZE,
                "num_workers": NUM_WORKERS,
                "use_lhotse": False,
                "channel_selector": "average",
            },
            "validation_ds": {
                "manifest_filepath": str(VAL_MANIFEST),
                "batch_size": BATCH_SIZE,
                "num_workers": NUM_WORKERS,
                "use_lhotse": False,
                "channel_selector": "average",
            },
            "optim": {
                "name": "adamw",
                "lr": LR,
                "weight_decay": WEIGHT_DECAY,
                "sched": {
                    "name": "CosineAnnealing",
                    "warmup_steps": WARMUP_STEPS,
                    "min_lr": 1e-6,
                },
            },
        },
        "trainer": {
            "devices": DEVICES,
            "accelerator": "gpu",
            "strategy": "auto",
            "precision": PRECISION,
            "max_steps": MAX_STEPS,
            "val_check_interval": VAL_INTERVAL,
            "log_every_n_steps": LOG_STEPS,
            "enable_progress_bar": True,
        },
        "exp_manager": {
            "exp_dir": str(OUTPUT_DIR),
            "name": "ASR-Adapter",
            "create_tensorboard_logger": False,
            "create_checkpoint_callback": True,
            "resume_if_exists": False,
            "checkpoint_callback_params": {
                "monitor": "val_wer",
                "mode": "min",
                "save_top_k": 3,
                "save_last": True,
                "always_save_nemo": True,
                "filename": "ASR-Adapter--val_wer={val_wer:.4f}-step={step}",
            },
        },
    })

    cfg = OmegaConf.merge(cfg, overrides)
    print("✅ Config loaded!")

    # ── Setup Trainer ──
    # ── Setup Trainer ──
    print("\nSetting up trainer...")
    trainer = pl.Trainer(
    **resolve_trainer_cfg(cfg.trainer),
    logger=False,
    enable_checkpointing=False,
)
    exp_log_dir = exp_manager(trainer, cfg.get("exp_manager", None))
    print(f"✅ Experiment dir: {exp_log_dir}")
    # ── Load Model ──
    print("\nLoading Parakeet model...")
    PRETRAINED_NAME = "nvidia/parakeet-tdt-0.6b-v2"
    model_cfg = ASRModel.from_pretrained(
        PRETRAINED_NAME,
        return_config=True
    )
    update_model_config_to_support_adapter(model_cfg, cfg)
    model = ASRModel.restore_from(
        str(PARAKEET_MODEL),
        override_config_path=model_cfg,
        trainer=trainer,
    )
    print("✅ Model loaded!")

    # ── Disable CUDA graph decoder ──
    with open_dict(model.cfg):
        model.cfg.decoding.greedy.use_cuda_graph_decoder = False
    model.change_decoding_strategy(model.cfg.decoding)

    # ── Setup Data ──
    print("\nSetting up data...")
    cfg.model.train_ds = update_model_cfg(model.cfg.train_ds, cfg.model.train_ds)
    model.setup_training_data(cfg.model.train_ds)

    cfg.model.validation_ds = update_model_cfg(
        model.cfg.validation_ds, cfg.model.validation_ds
    )
    model.setup_multiple_validation_data(cfg.model.validation_ds)
    print("✅ Data ready!")

    # ── Setup Optimizer ──
    model.setup_optimization(cfg.model.optim)
    if "spec_augment" in cfg.model:
        model.spec_augmentation = model.from_config_dict(cfg.model.spec_augment)
    else:
        model.spec_augmentation = None
        if hasattr(model.cfg, "spec_augment"):
            del model.cfg.spec_augment

    # ── Setup Adapter ──
    # ── Setup Adapter ──
    print("\nSetting up adapter...")
    from nemo.core.classes.mixins.adapter_mixins import AdapterConfig
    from dataclasses import dataclass
    from hydra.utils import instantiate
    from omegaconf import MISSING

    adapter_name = "encoder:asr_children_orthographic"

    # Use NeMo's built-in linear adapter config
    adapter_cfg = OmegaConf.create({
        "_target_": "nemo.collections.common.parts.adapter_modules.LinearAdapter",
        "in_features": 1024,
        "dim": 256,
        "activation": "relu",
        "norm_position": "pre",
        "dropout": 0.1,
    })

    model.add_adapter(adapter_name, cfg=adapter_cfg)
    assert model.is_adapter_available()

    model.set_enabled_adapters(enabled=False)
    model.set_enabled_adapters(adapter_name, enabled=True)
    model.freeze()
    model = model.train()
    model.unfreeze_enabled_adapters()

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✅ Total parameters    : {total_params:,}")
    print(f"✅ Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
    adapter_state_dict_name = "adapter_weights.pt"

    # ── Train ──
    print(f"\n🚀 Starting training for {MAX_STEPS} steps...")
    print(f"   Eval every {VAL_INTERVAL} steps")
    print(f"   Best model saved automatically")
    print("=" * 60)

    trainer.fit(model)

    # ── Save Adapter Weights ──
    print("\nSaving adapter weights...")
    if adapter_state_dict_name is not None:
        state_path = exp_log_dir if exp_log_dir is not None else os.getcwd()
        ckpt_path = os.path.join(state_path, "checkpoints")
        if os.path.exists(ckpt_path):
            state_path = ckpt_path
        state_path = os.path.join(state_path, adapter_state_dict_name)
        model.save_adapters(str(state_path))
        print(f"✅ Adapter saved to: {state_path}")

    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE!")
    print(f"  Checkpoints: {exp_log_dir}/checkpoints/")
    print("=" * 60)


if __name__ == "__main__":
    main()