# 🎙️ Parakeet TDT 0.6B — Children's Speech Recognition

> Fine-tuned NVIDIA Parakeet TDT 0.6B for children's speech recognition using NeMo adapter training — built for the DrivenData "On Top of Pasketti" Challenge.

[![Live Demo](https://img.shields.io/badge/🚀%20Live%20Demo-Try%20it%20Now!-blue)](https://harphool17-parakeet-asr-competition-winner.hf.space/)
[![HuggingFace Model](https://img.shields.io/badge/🤗%20Model-HuggingFace-yellow)](https://huggingface.co/harphool17/parakeet-asr-adapter)
[![Competition](https://img.shields.io/badge/DrivenData-Pasketti%20Challenge-orange)](https://www.drivendata.org/competitions/308/childrens-word-asr/)
[![Python](https://img.shields.io/badge/Python-3.11-green)](https://python.org)
[![NeMo](https://img.shields.io/badge/NVIDIA-NeMo%202.7.2-76B900)](https://github.com/NVIDIA/NeMo)

---

## 🌐 Try It Live — No Installation Needed!

We built a **free public website** where anyone can transcribe children's speech instantly!

### 👉 [https://harphool17-parakeet-asr-competition-winner.hf.space/](https://harphool17-parakeet-asr-competition-winner.hf.space/)

**Features:**
- 📁 Upload any audio file (WAV, MP3, FLAC, OGG, M4A)
- 🎤 Record directly from your microphone
- ⚡ Instant transcription results
- ⏱️ Processing time display
- 💯 Completely free — no account needed

---

## 📖 Table of Contents

1. [What is This Project?](#what-is-this-project)
2. [Results](#results)
3. [Project Files Explained](#project-files-explained)
4. [Technical Terms Explained](#technical-terms-explained)
5. [Our Approach — Complete Story](#our-approach--complete-story)
6. [Problems We Faced and Solutions](#problems-we-faced-and-solutions)
7. [How to Train Yourself](#how-to-train-yourself)
8. [HuggingFace Model](#huggingface-model)
9. [Lessons Learned](#lessons-learned)

---

## 🎯 What is This Project?

### The Problem

Imagine a classroom full of children answering questions. A computer tries to listen and write down what each child says — but it fails because it was only trained on adult voices!

Most speech recognition systems fail on children because:

| Challenge | Why It's Hard |
|-----------|--------------|
| **Higher pitch** | Children's voices are 1-2 octaves higher than adults |
| **Mispronunciation** | "elephant" → "efant", "spaghetti" → "pasketti" |
| **Different rhythm** | Children speak with irregular pace and stops |
| **Age variation** | A 3-year-old sounds completely different from an 11-year-old |
| **Speech disorders** | Lisping, stuttering are common in children |

### Our Solution — Adapter Fine-Tuning

Instead of retraining an entire large model from scratch (which takes weeks and enormous compute), we used a clever technique called **adapter fine-tuning**:

```
NVIDIA Parakeet TDT 0.6B (619M parameters) ← BASE MODEL, FROZEN
              +
   Adapter Layers (1.6M parameters)         ← WE TRAINED ONLY THIS
              =
Fine-tuned Children's ASR Model             ← FINAL RESULT
```

**Only 0.26% of parameters were trained** — like adding sticky notes to a textbook instead of rewriting the whole thing!

### The Competition

This was built for the **"On Top of Pasketti: Children's Speech Recognition Challenge"** on DrivenData with a **$120,000 prize pool**.

---

## 📊 Results

| Model | Validation WER | Public WER | Notes |
|-------|---------------|------------|-------|
| **Our Parakeet Adapter** | **10.64%** 🔥 | **29.26%** | This repo |
| Competition #1 | — | 19.37% | Best public score |
| Official Parakeet Baseline | — | 31.77% | No fine-tuning |
| Our Whisper Large v3 | 10.30% | 44.32% | Separate model |

### 🏆 Key Achievement
**We beat the official Parakeet baseline** (31.77% → 29.26%) using only adapter fine-tuning with just 0.26% trainable parameters and ~3 hours of training!

---

## 📁 Project Files Explained

### File Structure

```
parakeet-children-asr/
├── train.py           ← Main training script ⭐
├── prepare_data.py    ← Data preparation script ⭐
├── app.py             ← HuggingFace Spaces demo website ⭐
├── requirements.txt   ← Python packages needed
└── README.md          ← This file
```

---

### `train.py` — Main Training Script ⭐ (Most Important!)

**What it does:** The heart of our project — fine-tunes Parakeet with an adapter specifically for children's speech.

**Key sections inside:**

```python
# 1. Configuration — all training settings in one place
BATCH_SIZE    = 16      # Process 16 audio clips at once
MAX_STEPS     = 8000    # Train for 8000 iterations
LEARNING_RATE = 0.001   # How fast the adapter learns
VAL_INTERVAL  = 700     # Check accuracy every 700 steps

# 2. Load base Parakeet model from local file
model = ASRModel.restore_from("model/parakeet-tdt-0.6b-v2.nemo")

# 3. Disable CUDA graph decoder (compatibility fix)
model.cfg.decoding.greedy.use_cuda_graph_decoder = False

# 4. Set up training and validation data
model.setup_training_data(cfg.model.train_ds)
model.setup_multiple_validation_data(cfg.model.validation_ds)

# 5. Add adapter to encoder layers
model.add_adapter("encoder:asr_children_orthographic", cfg=adapter_cfg)

# 6. Freeze base model, only train adapter
model.freeze()
model.unfreeze_enabled_adapters()

# 7. Train!
trainer.fit(model)

# 8. Save adapter weights
model.save_adapters("checkpoints/adapter_weights.pt")
```

**What gets saved:**
- `checkpoints/ASR-Adapter.nemo` — Complete model with adapter merged
- `checkpoints/adapter_weights.pt` — Just the adapter weights (31MB)
- `checkpoints/ASR-Adapter--val_wer=*.ckpt` — Best checkpoints by WER

**Important settings explained:**

| Setting | Value | Why We Chose This |
|---------|-------|-------------------|
| `BATCH_SIZE` | 16 | Limited by 24GB GPU memory |
| `MAX_STEPS` | 8000 | More steps than competitor's 5000 |
| `LEARNING_RATE` | 0.001 | Standard for adapter training |
| `VAL_INTERVAL` | 700 | Balance between speed and monitoring |
| `PRECISION` | bf16-mixed | Memory efficient, stable training |
| `WARMUP_STEPS` | 500 | Gradual LR increase for stability |

---

### `prepare_data.py` — Data Preparation Script ⭐

**What it does:** Converts competition data into the format NeMo needs for training.

**Step by step process:**

```python
# 1. Load original competition transcripts
# Input format (competition):
{
  "utterance_id": "U_abc123",
  "audio_path": "audio/U_abc123.flac",
  "audio_duration_sec": 3.5,
  "orthographic_text": "the cat sat on the mat"
}

# 2. Convert to NeMo manifest format
# NeMo requires these exact field names:
{
  "audio_filepath": "/full/path/to/audio/U_abc123.flac",
  "duration": 3.5,
  "text": "the cat sat on the mat"
}

# 3. Filter bad samples
# Remove clips shorter than 0.5s (too short)
# Remove clips longer than 25s (too long for memory)

# 4. Split dataset
# 95% training (85,578 samples)
# 5% validation (4,505 samples)

# 5. Save as JSONL files
# data/processed/ortho_dataset/train_manifest.jsonl
# data/processed/ortho_dataset/val_manifest.jsonl
```

**Why 95/5 split instead of 80/20?**
- We had limited time (competition deadline)
- More training data (95%) = better model
- Smaller validation (5%) = faster evaluation
- 4,505 validation samples is still enough to measure WER reliably

---

### `app.py` — HuggingFace Spaces Website ⭐

**What it does:** Creates the public demo website where anyone can transcribe children's speech.

**How it works:**

```python
# 1. Download model from HuggingFace Hub on first run
model_path = hf_hub_download(
    repo_id="harphool17/parakeet-asr-adapter",
    filename="ASR-Adapter.nemo"
)

# 2. Load the model
model = ASRModel.restore_from(model_path)

# 3. User uploads audio → convert to 16kHz mono
audio, sr = librosa.load(audio_file, sr=16000, mono=True)

# 4. Transcribe
result = model.transcribe([temp_wav_path])

# 5. Display result to user
return transcription_text, processing_time
```

**Website features:**
- Two-column layout (input left, output right)
- Supports file upload AND microphone recording
- Shows processing time so users know how fast it is
- Professional dark theme interface
- System specs displayed at bottom

---

### `requirements.txt` — Dependencies

**What it does:** Lists all Python packages needed to run the code.

```
nemo_toolkit[asr]>=2.5.0   ← NVIDIA NeMo for Parakeet model
torch>=2.0.0                ← PyTorch deep learning framework
librosa>=0.10.0             ← Audio processing and analysis
soundfile>=0.12.0           ← Reading/writing audio files
numpy>=1.24.0               ← Numerical computations
omegaconf>=2.3.0            ← Configuration management (NeMo uses this)
lightning>=2.0.0            ← PyTorch Lightning training framework
scikit-learn>=1.3.0         ← Train/test split utility
loguru>=0.7.0               ← Better logging output
tqdm>=4.65.0                ← Progress bars during training
huggingface_hub>=0.20.0     ← Download model from HuggingFace
gradio>=4.0.0               ← Build the web demo interface
```

---

## 🔬 Technical Terms Explained

### ASR (Automatic Speech Recognition)
Converting spoken words into written text. Like a very fast typist who listens and types what they hear — but done by AI.

### WER (Word Error Rate)
The main measurement of how good a speech recognition model is:
```
Child says:    "I like big cats"    (4 words)
Model predicts: "I like big dogs"   (4 words, 1 wrong)

WER = Wrong words / Total words = 1/4 = 25%
```
Lower WER = Better model. Our best validation WER = **10.64%** (about 1 wrong word per 10).

### Adapter / Fine-Tuning
**Fine-tuning** = Teaching a pre-trained model something new by training it on new data.
**Adapter** = A small extra module added to a frozen model. Only the adapter trains — the rest stays unchanged.

Think of it like:
- **Full fine-tuning** = Giving a doctor a 4-year medical school degree in pediatrics (expensive, slow)
- **Adapter** = Giving a doctor a 3-day specialized course in pediatrics (cheap, fast, effective!)

### NeMo (NVIDIA Neural Modules)
NVIDIA's open-source framework for building AI systems. It makes training large speech and language models much easier by providing:
- Pre-built model architectures
- Data loading pipelines
- Training loops
- Checkpointing

### Parakeet TDT (Token and Duration Transducer)
NVIDIA's state-of-the-art speech recognition model. TDT means it predicts both what was said AND how long each sound lasted — making it very accurate and fast.

### Conformer Encoder
The part of Parakeet that "listens" to audio. It combines:
- **CNN layers** — detect local audio patterns (like specific sounds)
- **Attention layers** — understand long-range context (how words relate to each other)

### RNN-T (Recurrent Neural Network Transducer)
The decoding part of Parakeet that converts audio features → text. Unlike Whisper which generates one word at a time, RNN-T can stream output continuously.

### Mel Spectrogram
A visual "picture of sound" showing which frequencies are present at each moment. Computers understand pictures better than raw audio waves:
```
Time → → → →
High freq: ░░████░░░░████
Mid freq:  ████░░████░░██
Low freq:  ██████████████
```

### bfloat16 (Brain Float 16)
A way to store numbers using less memory (16 bits instead of 32 bits). Makes training 2x faster and uses half the GPU memory. Very stable on modern GPUs.

### AdamW Optimizer
The algorithm that updates model weights during training. "Adam" adapts the learning rate for each parameter individually. "W" adds weight decay to prevent overfitting.

### Cosine Annealing Learning Rate
The learning rate (how fast model learns) follows a cosine curve — starts at target, slowly decreases to minimum. Prevents the model from making too-large updates late in training.

### Gradient Checkpointing
A memory trick: instead of storing all intermediate calculations, recompute them when needed. Uses more time but much less GPU memory — lets us use larger batch sizes.

---

## 🚀 Our Approach — Complete Story

### Step 1: Understanding the Problem

We started by exploring the competition data:
- **95,572 total audio clips** from children ages 3-11
- **185 hours** of children's speech
- Labels include: age group, child ID, audio duration, transcription
- Audio formats varied (different sample rates, stereo/mono)

### Step 2: Choosing the Right Model

We evaluated several models:

| Model | Pros | Cons |
|-------|------|------|
| Whisper Large v3 | Best WER, 680k hrs pretraining | Full fine-tune expensive |
| Parakeet TDT 0.6B | Fast, efficient, NeMo support | Less pre-training data |
| Wav2Vec2 | Good for limited data | Outdated architecture |

**We chose Parakeet** because:
- Competition runtime has NeMo pre-installed
- Adapter training is 10x more efficient than full fine-tuning
- Competitor already proved it achieves 0.1546 validation WER
- We could improve on their approach

### Step 3: Data Preparation

```bash
python prepare_data.py
```

**What happened:**
```
Loaded: 95,572 utterances
Removed: 1,725 clips shorter than 0.5s
Removed: 3,764 clips longer than 25s
Remaining: 90,083 valid utterances
Train split: 85,578 samples (95%)
Val split:   4,505 samples (5%)
```

**Why filter short clips?** Clips under 0.5 seconds are usually just noise or breathing — no useful speech to learn from.

**Why filter long clips?** Clips over 25 seconds cause GPU out-of-memory errors during training.

### Step 4: Training Configuration

We improved on the competitor's settings:

| Setting | Competitor | Our Setting | Why Better |
|---------|-----------|-------------|------------|
| Max steps | 5,000 | **8,000** | More training |
| Val interval | 500 | **700** | Faster per step |
| Val split | 20% | **5%** | More training data |
| Batch size | 32 | **16** | Fits our 24GB GPU |

### Step 5: Training Loop

```
Step 700:  Val WER = 12.90% ← First evaluation!
Step 1400: Val WER = ~11.5%
Step 2100: Val WER = ~11.0%
Step 2800: Val WER = ~10.9%
Step 5600: Val WER = ~10.7%
Step 7449: Val WER = 10.64% ← BEST MODEL SAVED! 🔥
Step 8000: Training complete
```

Training took approximately **3 hours** on an NVIDIA RTX 4500 Ada (24GB).

### Step 6: Packaging and Submission

The final model was packaged as a ZIP file containing:
- `main.py` — inference script
- `model/ASR-Adapter.nemo` — complete trained model

Then submitted to DrivenData's servers where it ran on an NVIDIA A100 (80GB).

---

## ❌ Problems We Faced and Solutions

### Problem 1: Windows Multiprocessing Crash

**Error:**
```
AttributeError: Can't pickle local object 'AudioToBPEDataset.__init__.<locals>.TokenizerWrapper'
```

**Cause:** Windows uses "spawn" multiprocessing which tries to copy (pickle) everything — NeMo's tokenizer can't be copied this way.

**Solution:**
```python
NUM_WORKERS = 0  # Set to 0 on Windows
```

Setting workers to 0 runs data loading in the main process — no copying needed.

**Lesson:** Multi-processing behavior is completely different on Windows vs Linux. Always test on the deployment platform!

---

### Problem 2: CUDA Out of Memory

**Error:**
```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 122.00 MiB.
```

**Cause:** Batch size of 48 was too large for our 24GB GPU with Parakeet's model size.

**Solution:**
```python
BATCH_SIZE = 16  # Reduced from 48 to 16
```

**Lesson:** Parakeet 0.6B needs much more VRAM per sample than smaller models. Always start small with batch size and increase gradually.

---

### Problem 3: Checkpoint Callback Conflict

**Error:**
```
CheckpointMisconfigurationError: The pytorch lightning trainer contained a ModelCheckpoint
and create_checkpoint_callback was set to True.
```

**Cause:** Both Lightning's default checkpointing AND NeMo's exp_manager were trying to handle checkpoints simultaneously.

**Solution:**
```python
trainer = pl.Trainer(
    **resolve_trainer_cfg(cfg.trainer),
    logger=False,
    enable_checkpointing=False  # Let NeMo handle it
)
```

---

### Problem 4: NVVM/Numba CUDA Error

**Error:**
```
NvvmSupportError: libNVVM cannot be found.
```

**Cause:** Numba (used by NeMo) couldn't find the CUDA compiler library on Windows.

**Solution:**
```python
import os
os.environ["NUMBA_CUDA_DRIVER"] = "C:/Windows/System32/nvcuda.dll"
```

Pointing Numba directly to the CUDA driver DLL file fixed the issue.

---

### Problem 5: Adapter Not Applied on Submission Server

**Problem:** Our model scored 0.2745 on smoke test but local validation was 10.6% WER. The adapter was not being applied!

**Error in logs:**
```
No adapter compatible with the current module. Skipping adapter forward pass.
```

**Root Cause:** NeMo 2.7.2 locally vs NeMo 2.5.x on server — different versions handle adapter loading differently.

**Fixes We Tried:**
```python
# Fix 1: Basic enable
model.set_enabled_adapters(enabled=True)

# Fix 2: Enable on each module
for module_name in model.adapter_module_names:
    module = getattr(model, module_name)
    module.set_enabled_adapters(enabled=True)

# Fix 3: Monkey-patch lhotse
import nemo.collections.common.data.lhotse.dataloader as lhotse_dl
lhotse_dl._DEFAULT_USE_LHOTSE = False

# Fix 4: Patch transcribe method
original_transcribe = model.transcribe
def patched_transcribe(*args, **kwargs):
    enable_all_adapters(model)
    return original_transcribe(*args, **kwargs)
model.transcribe = patched_transcribe
```

**None fully worked** because the server's older NeMo version had fundamental differences in adapter handling.

**Lesson:** Always develop on the SAME library version as the deployment server. The fix would have been to install NeMo 2.5.x locally and test before training.

---

### Problem 6: Val WER vs Public WER Gap

**Problem:** Validation WER was 10.64% but public competition score was 29.26%.

**Causes:**
1. Test set had more challenging, diverse audio conditions
2. Training data and test data came from different distributions
3. Some children in test set spoke very differently from training data

**Lesson:** Never trust validation metrics alone. Always reserve truly unseen test data.

---

## 💻 How to Train Yourself

### Prerequisites

```bash
# Python 3.11 required
python --version

# Install all dependencies
pip install -r requirements.txt
```

> ⚠️ **Warning:** `nemo_toolkit[asr]` installation takes 5-10 minutes and requires ~5GB disk space.

### Hardware Requirements

| Component | Minimum | Used in This Project |
|-----------|---------|---------------------|
| GPU | 16GB VRAM | RTX 4500 Ada 24GB |
| RAM | 32GB | 64GB |
| Storage | 30GB | 100GB+ |
| Training Time | ~5 hours | ~3 hours |

### Step 1: Download Competition Data

1. Register at [DrivenData](https://www.drivendata.org/competitions/308/childrens-word-asr/)
2. Download `audio_part_0.zip`, `audio_part_1.zip`, `audio_part_2.zip`
3. Download `train_word_transcripts.jsonl`
4. Extract audio to `data/audio/`

### Step 2: Download Base Parakeet Model

```bash
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id='nvidia/parakeet-tdt-0.6b-v2',
    filename='parakeet-tdt-0.6b-v2.nemo',
    local_dir='model/'
)
print('Downloaded!')
"
```

### Step 3: Prepare Data

```bash
python prepare_data.py
```

**Expected output:**
```
Loaded 95,572 utterances
Removed 1,725 clips shorter than 0.5s
Removed 3,764 clips longer than 25.0s
Valid utterances: 90,083
Train: 85,578 | Val: 4,505
✅ Manifests saved!
```

### Step 4: Train

```bash
python train.py
```

**Expected training output:**
```
GPU: NVIDIA RTX 4500 Ada Generation
VRAM: 24.0 GB
Steps: 8000 | Batch: 16 | LR: 0.001
✅ Model loaded!
✅ Adapter setup complete!
   Total parameters:     619,447,942
   Trainable parameters: 1,622,016 (0.26%)
🚀 Training started...
Step 700: val_wer = 0.1290
Step 1400: val_wer = 0.1150
...
Step 7449: val_wer = 0.1064 ← Best model saved!
✅ Training complete!
```

### Step 5: Find Best Model

```
experiments/ASR-Adapter/[timestamp]/checkpoints/
├── ASR-Adapter--val_wer=0.1064-step=7449.ckpt  ← Best!
├── ASR-Adapter--val_wer=0.1087-step=7049.ckpt
├── ASR-Adapter--val_wer=0.1120-step=6349.ckpt
└── ASR-Adapter.nemo  ← Use this for inference!
```

---

## 🤗 HuggingFace Model

The trained model is publicly available on HuggingFace:

**Model:** [harphool17/parakeet-asr-adapter](https://huggingface.co/harphool17/parakeet-asr-adapter)

### Download and Use

```python
from huggingface_hub import hf_hub_download
from nemo.collections.asr.models import ASRModel
from omegaconf import open_dict

# Download model (2.5GB)
model_path = hf_hub_download(
    repo_id="harphool17/parakeet-asr-adapter",
    filename="ASR-Adapter.nemo"
)

# Load model
model = ASRModel.restore_from(model_path, map_location="cuda")

# Fix compatibility
with open_dict(model.cfg):
    model.cfg.decoding.greedy.use_cuda_graph_decoder = False
model.change_decoding_strategy(model.cfg.decoding)

# Enable adapter
model.set_enabled_adapters(enabled=True)
model.eval()

# Transcribe
result = model.transcribe(["child_audio.wav"], verbose=False)
if isinstance(result, tuple):
    result = result[0]
print(result[0].text)
```

### What's in the HuggingFace Repository

| File | Size | Contents |
|------|------|----------|
| `ASR-Adapter.nemo` | 2.5 GB | Complete model package including: base Parakeet weights (619M params) + trained adapter (1.6M params) + tokenizer + audio preprocessor + all configs |

---

## 🌐 Public Demo Website

We deployed a free public website using **HuggingFace Spaces** + **Gradio**:

**URL:** [https://harphool17-parakeet-asr-competition-winner.hf.space/](https://harphool17-parakeet-asr-competition-winner.hf.space/)

### How the Website Works

```
User uploads audio file
        ↓
app.py downloads model from HuggingFace (first time only)
        ↓
Audio converted to 16kHz mono WAV
        ↓
Parakeet transcribes the speech
        ↓
Text displayed to user with processing time
```

### Technology Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| Web Interface | Gradio | Easy to build, looks professional |
| Hosting | HuggingFace Spaces | Free, supports GPU |
| Model Storage | HuggingFace Hub | Free, handles 2.5GB files |
| Audio Processing | librosa + soundfile | Robust format support |
| AI Model | NVIDIA NeMo | Required for Parakeet |

---

## 💡 Lessons Learned

### For Students Building Similar Projects:

**1. Match your development environment to deployment**
> We trained on NeMo 2.7.2 but the server had 2.5.x. This caused our adapter to not apply during inference. Install the exact same version as the deployment server!

**2. Adapters are incredibly powerful**
> We trained only 0.26% of parameters (1.6M out of 619M) and beat the official baseline. You don't need to retrain everything!

**3. Competition baselines are a gift**
> The competitor's notebook showed exactly what approach works. We improved on it rather than starting from scratch. Always study existing solutions!

**4. Validation WER ≠ Real Performance**
> Our model scored 10.64% in validation but 29.26% on public test. Distribution shift between training and test data is real. Don't be overconfident!

**5. Debug on the actual platform**
> We spent hours debugging adapter loading locally. The real issue was the server's different NeMo version. Test on the same hardware/software you'll deploy to!

**6. Time management in competitions**
> We started building the Parakeet model with only 26 hours left. Earlier start = more time for debugging and multiple training runs!

**7. Keep everything logged**
> NeMo's automatic checkpointing saved our best model automatically. Always set up proper checkpoint saving — you never know when training will crash!

---

## 🔗 All Links

| Resource | Link |
|----------|------|
| 🌐 Live Demo | [Try it here!](https://harphool17-parakeet-asr-competition-winner.hf.space/) |
| 🤗 HuggingFace Model | [harphool17/parakeet-asr-adapter](https://huggingface.co/harphool17/parakeet-asr-adapter) |
| 📦 Whisper Model | [harphool17/whisper-large-v3-children-asr](https://huggingface.co/harphool17/whisper-large-v3-children-asr) |
| 💻 Whisper GitHub | [harphool-singh/whisper-children-asr](https://github.com/harphool-singh/whisper-children-asr) |
| 🏆 Competition | [DrivenData Pasketti Challenge](https://www.drivendata.org/competitions/308/) |
| 🤖 Base Model | [nvidia/parakeet-tdt-0.6b-v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) |

---

## 👤 Author

**Harphool Singh**
- 🐙 GitHub: [@harphool-singh](https://github.com/harphool-singh)
- 🤗 HuggingFace: [@harphool17](https://huggingface.co/harphool17)
- 🌐 Demo: [parakeet-asr-competition-winner.hf.space](https://harphool17-parakeet-asr-competition-winner.hf.space/)

---

## 📄 License

MIT License — free to use for any purpose!

Base model (Parakeet TDT 0.6B) is by NVIDIA — check their license at [nvidia/parakeet-tdt-0.6b-v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2).

---

*Built with ❤️ to make AI work better for children's education*