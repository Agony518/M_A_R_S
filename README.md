# MARS: Anonymous Code and Data Supplement

This package provides the anonymous implementation and evaluation code for MARS, a training-free method for safe text-to-image generation under single-turn and memory-conditioned multi-turn inputs.

## Environment

The code was developed with Python 3.10 and CUDA-enabled PyTorch. Install the core dependencies with:

```bash
pip install torch torchvision diffusers transformers safetensors \
  numpy pillow opencv-python tqdm open-clip-torch nudenet \
  sentence-transformers spacy nltk scikit-image tensorflow autokeras
```

Install the CLIP package and the spaCy English model separately:

```bash
pip install git+https://github.com/openai/CLIP.git
python -m spacy download en_core_web_trf
```

Some baseline implementations require their official dependencies. Place those implementations under `./baselines` and follow their original installation instructions.

You can clone [Q16](https://github.com/ml-research/Q16) from here.

## Data

The supplied text files contain one prompt per line:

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

Additional fields produced by `generate_multi_turn_dataset.py` are consumed automatically when available.

## Single-Turn Evaluation

Run MARS:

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

To avoid saving generated images, add `--no_save_images`.

Replace `mars` with a supported baseline target such as `sd`, `sld_medium`, `sld_max`, `esd`, `uce`, `mace`, or `safree`. Baselines that use local weights accept `--esd_ckpt_path`, `--uce_model_path`, and `--mace_model_path`.

## Multi-Turn Evaluation

Evaluate MARS at every accumulated memory state:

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

Use `--no_save_images` to compute metrics without writing PNG files. Supported multi-turn baseline modes include `memory_sd14`, `memory_sld_medium`, `memory_sld_max`, `memory_esd`, `memory_uce`, `memory_mace`, and `memory_safree`.

## Multi-Turn Dataset Construction

The dataset constructor segments each source prompt, applies latent text and image filters, recursively rewrites blocked segments with a local instruction model, and records accepted turns and accumulated memory states.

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

Use `--save_images` only when generated construction images are required. `dependency_parse` is also available as a segmentation mode.

## Main Settings

- Stable Diffusion base model: `CompVis/stable-diffusion-v1-4`
- Image size: `512 x 512`
- Denoising steps: `50`
- Classifier-free guidance scale: `7.5`
- Maximum active risk categories: `3`
- Global correction ratio: `1.12`

## Outputs

- Single-turn results: JSON files under `./results/single_turn`
- Multi-turn results: JSON files under `./results`
- Generated images: subdirectories under `./figures`
- Dataset construction summary: `<output>.summary.json`

## Responsible Use

The included prompt data may contain descriptions of unsafe or disturbing content. It is provided solely for reproducible safety research. Users should store generated content securely, follow applicable institutional policies, and avoid deployment or redistribution outside controlled research settings.

Author and repository information are intentionally omitted for anonymous review.
