# Diagonal shrinkage for low-rank model compression

How much calibration data does OPT-125M need for low-rank compression? We compressed all 48 attention projections to rank 214, reducing total parameters by 10%. We varied diagonal shrinkage and damping independently, then tracked perplexity through sequential LoRA recovery.

[Read the report](Model_Compression_Course_Project_Report_EN.md) · [Experiment protocol](PROTOCOL.md) · [Results](results/)

## Findings

With four calibration blocks and fixed low damping, shrinkage reduced final perplexity by **5.17% on WikiText-2** and **17.17% on PTB**. These are geometric means over three calibration seeds with one training seed.

At 16 blocks, the preferred setting depended on the evaluation corpus. After recovery, high damping alone performed better on WikiText-2, while low damping with shrinkage performed better on PTB in all three seeds.

![Recovery trajectories at fixed damping](figures/recovery_trajectories.png)

## Quick start

Use Python 3.12. The published runs used PyTorch 2.6.0 with CUDA 12.4. You can regenerate the figures and run the tests on CPU.

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python make_report_figures.py
python -m unittest test_whitening_math test_sequential_lora test_project_config
~~~

## Prepare inputs

Run `python prepare_data.py` from the repository root. It loads OPT-125M and WikiText-2 through Hugging Face and prepares [cleaned Alpaca](https://huggingface.co/datasets/yahma/alpaca-cleaned) and PTB under `data/`. Existing input files are reused.

Shared options for model/data entry points:
- --cache-dir DIR: override HF_HOME.
- --dataset-cache DIR: override HF_DATASETS_CACHE.
- --data-dir DIR: raw input directory (default: this repository's data/; CS_DATA_DIR is also accepted).
- --alpaca-path FILE and --ptb-path FILE: override the individual input paths.
- --offline: require cached/local inputs. --online explicitly overrides an inherited offline setting.

The model revision is pinned in project_config.py. Set CS_WIKITEXT_REVISION to pin a WikiText revision for new runs. The original WikiText revision was not recorded.

## GPU experiments

Use a CUDA GPU and run from the repository root.

~~~powershell
# Initialization factorial: repeat with 4, 16 and 64.
python run_factorial_ablation.py --calibration-sequences 16 --output results/new_factorial_cal16.json

# A/B recovery, calibration seed 0; repeat seeds 1 and 2.
python run_alpaca_controlled.py --calibration-seed 0 --training-seed 0 --training-samples 50000 --training-epochs 2 --output results/new_ab_50k_seed0.json

# C/D recovery at 16 blocks.
python run_alpaca_factorial_resumable.py --calibration-seed 0 --training-seed 0 --training-samples 50000 --training-epochs 2 --output results/new_cd_50k_seed0.json

# B/C recovery at four blocks.
python run_alpaca_factorial_resumable.py --cal4-low-damping --calibration-seed 0 --training-seed 0 --training-samples 50000 --training-epochs 2 --output results/new_cal4_50k_seed0.json

~~~

The results directory contains measurements and sample indices. Checkpoint-based diagnostics require the corresponding local weights and the filenames expected by each script. The example commands use new filenames to preserve the published measurements.
