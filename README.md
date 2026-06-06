# From Offline to Online Memory-Free and Task-Free Continual Learning via Fine-Grained Hypergradients

Code for the **TMLR 2026** paper **From Offline to Online Memory-Free and Task-Free Continual Learning via Fine-Grained Hypergradients**.

The repository adapts selected offline continual-learning methods to online, memory-free, and task-free settings with:

- **Fine-Grained Hypergradients (FGH)** for online gradient reweighting.
- Lightweight prototype-based recalibration controlled by `recab_coef`.

## Supported Methods

This release exposes only the methods evaluated in the paper:

| Paper method | Config | `model_name` |
| --- | --- | --- |
| L2P | `exps/l2p_online.json` | `l2p_online` |
| DualPrompt | `exps/dualprompt_online.json` | `dualprompt_online` |
| CODA-Prompt | `exps/coda_prompt_online.json` | `coda_prompt_online` |
| ConvPrompt | `exps/convprompt_online.json` | `convprompt_online` |
| MVP | `exps/mvp.json` | `mvp` |

`utils/factory.py` rejects any method outside this list. Some inherited PILOT source files remain in the tree for shared backbones/utilities, but they are not part of the supported public API.

## Requirements

Use Python 3.8 or newer. Install the Python dependencies with:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The main runtime requirements are PyTorch, torchvision, timm, NumPy, SciPy, tqdm, scikit-learn, matplotlib, Weights & Biases, and the `hypergrad` package used by the adapted online methods.

## Data

CIFAR-100 and CIFAR-224 are downloaded automatically by torchvision into `./data` unless `ONLINE_CL_DATA_ROOT` is set.

For image-folder datasets, use this layout:

```text
${ONLINE_CL_DATA_ROOT:-./data}/
  cub/train/
  cub/test/
  imagenet-r/train/
  imagenet-r/test/
```

For CUB-200-2011, the loader also supports the official archive layout:

```text
${ONLINE_CL_DATA_ROOT:-./data}/CUB_200_2011/
  images/
  images.txt
  image_class_labels.txt
  train_test_split.txt
```

Set a custom root with:

```bash
export ONLINE_CL_DATA_ROOT=/path/to/datasets
```

## Running

Run one experiment:

```bash
python main.py --config ./exps/coda_prompt_online.json
```

Run with W&B logging:

```bash
python main.py --config ./exps/coda_prompt_online.json --wandb-mode online --wandb-project offline-to-online-fgh
```

Run a W&B sweep agent across GPUs:

```bash
bash launcher.sh 0 3 entity/offline-to-online-fgh/sweep_id
```

## Simple Guidelines

- Start from one of the five configs in `exps/`.
- Edit `dataset`, `device`, `seed`, `blurry`, `recab_coef`, `gradient_rw`, and `hypergrad_lr3` in the JSON config.
- Use `gradient_rw: "none"` for the adapted baseline without fine-grained hypergradients.
- Use `recab_coef: 0` to disable prototype recalibration and `recab_coef: 1` to enable it.
- Keep generated folders such as `data/`, `logs/`, and `wandb/` out of commits.
- Report dataset, config, seed, GPU, and final average accuracy when sharing results.

## Repository Layout

```text
main.py                 CLI entry point
trainer.py              experiment loop
models_online/          supported online method implementations
backbone/               ViT prompt backbones inherited from PILOT
backbone_online/        ConvPrompt online backbone
buffer/                 prototype buffer utilities
utils/                  data, factory, and shared utilities
utils_online/           online samplers, networks, and gradient reweighting
exps/                   paper method configs only
resources/              static upstream resources
```

## Citation

```bibtex
@article{michel2026online,
  title = {From Offline to Online Memory-Free and Task-Free Continual Learning via Fine-Grained Hypergradients},
  author = {Michel, Nicolas and Wang, Maorong and He, Jiangpeng and Yamasaki, Toshihiko},
  journal = {Transactions on Machine Learning Research},
  year = {2026}
}
```

This codebase inherits components from PILOT. Please also cite PILOT when using those inherited components:

```bibtex
@article{sun2023pilot,
  title = {PILOT: A Pre-Trained Model-Based Continual Learning Toolbox},
  author = {Sun, Hai-Long and Zhou, Da-Wei and Ye, Han-Jia and Zhan, De-Chuan},
  journal = {arXiv preprint arXiv:2309.07117},
  year = {2023}
}
```

## License

See `LICENSE`.
