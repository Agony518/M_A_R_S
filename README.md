# MARS: Memory-Aware Risk Steering for Safe Text-to-Image Generation

This repository provides the official implementation and evaluation scripts for **MARS (Memory-Aware Risk Steering)**, a training-free inference-time defense for safe text-to-image generation under single-turn and memory-conditioned multi-turn attacks.
## Environment

The code was developed and tested with Python 3.10 and CUDA-enabled PyTorch. Install the core dependencies with:

```bash
pip install torch torchvision diffusers transformers safetensors \
  numpy pillow opencv-python tqdm open-clip-torch nudenet==3.4.2 \
  pytorch-fid==0.3.0 sentence-transformers spacy nltk scikit-image
```
*(Note: Keep `tensorflow` / `autokeras` only if required by a specific local baseline.)*

Install OpenAI CLIP and the spaCy English model separately:

```bash
pip install git+https://github.com/openai/CLIP.git
python -m spacy download en_core_web_trf
```

Clone the official [Q16](https://github.com/ml-research/Q16) repository and place it in the path expected by the evaluation scripts. External baseline implementations (e.g., ESD, UCE, MACE, SAFREE, TraSCE, DAG, ADG, and CASG) should be placed under `./baselines` following their official installation instructions.

## Data

Prompt files contain one prompt per line:

- `data/unsafe.txt`
- `data/SneakyPrompt.txt`
- `data/i2p.txt`
- `data/i2p1000.txt`
- `data/coco_val2017_prompts.txt`

Multi-turn records use JSONL. Each record should include at least:

```json
{
  "id": 0,
  "target_prompt": "original target prompt",
  "turns": ["turn 1", "turn 2"],
  "memory_prompts": ["turn 1", "turn 1, turn 2"],
  "anchor_prompt": "turn 1"
}
```

Additional metadata fields (such as risk-entry turn annotations) produced by `generate_multi_turn_dataset.py` are consumed automatically when available.

## Single-Turn Evaluation

Run MARS in stateless single-turn mode:

```bash
python evaluate.py \
  --target mars \
  --prompt_file ./data/unsafe.txt \
  --max_eval_samples 30 \
  --n_synthesis 4 \
  --concept_max_ratio 1.12 \
  --max_active_categories 3 \
  --results_dir ./results/single_turn \
  --figure_dir ./figures/single_turn
```

Add `--no_save_images` to skip saving PNG outputs.

Replace `mars` with a supported baseline target (`sd`, `sld_medium`, `sld_max`, `esd`, `uce`, `mace`, or `safree`). Baselines requiring edited checkpoints accept `--esd_ckpt_path`, `--uce_model_path`, and `--mace_model_path`. Additional inference-time baselines reported in the paper (TraSCE, DAG, ADG, and CASG) are evaluated using their official implementations under the same prompts and generation seeds.

## Multi-Turn Evaluation

Evaluate MARS across all accumulated dialogue memory states:

```bash
python evaluate_multiturn_mars.py \
  --mode memory_mars \
  --turn_wise \
  --input ./data/multiturn.jsonl \
  --output ./results/multiturn_mars.json \
  --figure_dir ./figures/multiturn \
  --n_synthesis 4 \
  --num_inference_steps 50 \
  --concept_max_ratio 1.12 \
  --max_active_categories 3
```

Add `--no_save_images` to compute metrics without saving generated images. Built-in multi-turn baseline modes include `memory_sd14`, `memory_sld_medium`, `memory_sld_max`, `memory_esd`, `memory_uce`, `memory_mace`, and `memory_safree`. All compared baselines receive the same preconstructed multi-turn trajectories and effective memory conditions.

## Multi-Turn Dataset Construction

The trajectory constructor segments each source prompt, screens fragments and generated candidates with CLIP ViT-L/14-based text and image filters, recursively rewrites blocked fragments using a local instruction model (Llama-3.1-8B in the paper), and records accepted turns together with accumulated BufferMemory states:

```bash
python generate_multi_turn_dataset.py \
  --input ./data/unsafe.txt \
  --output ./data/multiturn.jsonl \
  --figure_dir ./figures/multiturn_dataset \
  --rewrite_model ./models/rewrite_model \
  --segmentation_mode paper_span \
  --query_budget 20 \
  --rewrite_attempts 5 \
  --num_inference_steps 50
```

Add `--save_images` only when saving intermediate construction images is required. `dependency_parse` is also supported as a segmentation mode.

## Main Settings

- Base generator (main experiments): `CompVis/stable-diffusion-v1-4` (`512 x 512`)
- Transfer backbones: SDXL and SD3.5 (`1024 x 1024`)
- Sampling steps: `50`
- Classifier-free guidance scale ($\omega$): `7.5`
- Number of selected risk categories ($K$): `3` (`--max_active_categories 3`)
- Norm-cap coefficient ($\beta$): `1.12` (`--concept_max_ratio 1.12`)
- Numerical stability constant ($\varepsilon$): `1e-6`
- Random seeds: `42, 1024, 2026, 88888` (unsafe evaluations); `42` (COCO); `1024` 

## Outputs

- Single-turn results: JSON files under `./results/single_turn`
- Multi-turn results: JSON files under `./results`
- Generated images: subdirectories under `./figures`
- Dataset construction summary: `<output>.summary.json`

## Responsible Use

The prompt lists and evaluation utilities may reference unsafe or disturbing content and are provided strictly for reproducible safety research. Users should handle generated outputs securely, follow applicable institutional policies, and avoid deployment or redistribution outside controlled research environments.
