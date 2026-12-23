# RichPLM on Hugging Face Jobs

The default experiment trains **three matched 114M models** on [RichPLM UniRef90 2025_03](https://huggingface.co/datasets/MichelNivard/RichPLM-UniRef90-2025-03). One H200 job prepares the data once, then runs the 1-, 5- and 8-loss models sequentially. Every model uses the same 100,000 training proteins, 5,000 held-out proteins, 512-position context, 98,304 padded tokens per step, seed 7, compiled BF16 and fused AdamW. The default is a bounded pilot. The [Anvil run plan](https://github.com/MichelNivard/RichPLM-Pilot#readme) covers the whole release and larger sizes.

## Start a comparison

Use Python 3.11 or 3.12. Choose an unused model repository name under your own Hugging Face username. The account needs Jobs access, compute credits and permission to create private model repositories.

```bash
git clone https://github.com/MichelNivard/RichPLM-HF.git
cd RichPLM-HF
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
hf auth login
hf auth whoami
export OUT=YOUR_USERNAME/richplm-uniref90-100k
python launch.py gpu --repo "$OUT"
```

The last command checks the account, job history and hardware price and prints a dry run. The defaults are `--losses 1 5 8 --proteins 100000 --minutes 55 --max-usd 5`. The launcher includes two extra minutes in its cost estimate, verifies the live rate and rejects a price above its configured ceiling. Only the next `--execute` command creates the private output and starts paid compute.

```bash
python launch.py gpu --repo "$OUT" --execute
python launch.py status --repo "$OUT"
```

Use the job URL printed by the launcher for live logs. Preparation happens on the same worker. It downloads verified Parquet shards until the requested rows are available and packs the same contiguous sequence crop and aligned targets for all runs. Each training row is presented once per model. The learning rate peaks at 0.0003 after 3% of the planned non-padding residues, then follows a cosine schedule.

To change the pilot, supply `--proteins N` (up to 1,000,000 training proteins per arm) or a subset such as `--losses 5 8` on both the preview and submission. Use a new output name for each comparison. Increase `--minutes` and the cumulative `--max-usd` explicitly if needed. The time limit includes preparation, compilation and uploads.

## Read results or resume

Look in the private model repository under `runs/`.

| File | How to use it |
| --- | --- |
| `plan.json`, `manifest.json`, `geometry.json` | Check the pinned source, protein count, actual cropped residues and pack identity. |
| `{1,5,8}/steps.jsonl` | Each model directory has its own log of loss components, label counts, throughput and peak memory. |
| `{1,5,8}/validation_curve.json` | Compare fixed-mask MLM negative log likelihood at matched residue exposure. Lower is better. |
| `{1,5,8}/latest.pt` | Resume model, optimizer, RNG and minibatch cursor. |
| `{1,5,8}/final.pt` | Load a finished model for evaluation. |
| `summary.json` | Confirms matching steps and validation masks and lists final MLM losses. |

Compare MLM on the same masks. The total training loss combines different targets in each model. The worker periodically uploads checkpoints and saves after each model. If the time reserve is reached, a job may exit with partial progress. Check `status` and the saved files. After the worker stops, use the same output, protein count and loss selection with `--resume`. The example below allows up to $10 **in total** across the original job and the retry.

```bash
python launch.py gpu --repo "$OUT" --resume --max-usd 10
python launch.py gpu --repo "$OUT" --resume --max-usd 10 --execute
```

Resume uses the original code bundle, reconstructs the pack and verifies its recorded hashes. It skips completed models and continues the incomplete one from the last uploaded checkpoint. A failure before that first checkpoint can require restarting an arm. The launcher refuses to start another job for an active or completed comparison.

## What the three models learn

Each model starts from the same encoder initialization and sees the same crops, minibatch order and masked positions within a size. Inputs are amino acids only. The number in each run directory identifies the loss recipe.

| Run | Training targets | Coefficients |
| --- | --- | --- |
| `1` | Masked amino acids (MLM) | 100% MLM |
| `5` | MLM, 3Di, CS219, global and long-range Cα log distance | 20% each |
| `8` | All five plus backbone torsions, bond angles and side-chain reconstruction angles | 20% MLM and 80% divided equally among seven auxiliaries |

These are fixed loss coefficients. Gradient magnitudes can differ. The two distance terms use all eligible pairs with pLDDT ≥70 at both ends. The global target is capped at 64 Å. The long-range term uses sequence separation ≥24 with an uncapped target. Only 22,406,440 of 138,315,685 proteins have CS219. Its cross-entropy averages over labeled positions, including unmasked ones. State 219 is ignored. A batch with no labels contributes zero to that term. Missing CS219 never removes a protein.

The three Foldcomp fields stay separate. The loader decodes `minimum + code × step` for the selected targets in each batch. Torsions use sine and cosine, bonds use training-only means and standard deviations, and undefined slots are masked. To run a custom subset, use the [separate head instructions](LEGACY.md#optional-foldcomp-prediction-heads) with `--arm` and an explicit token budget. That historical interface gives each enabled term equal weight.

The source is [RichPLM UniRef90 2025_03](https://huggingface.co/datasets/MichelNivard/RichPLM-UniRef90-2025-03/tree/a33918e2c5dee56f0197655cd7b7d732b14fff78). `uniref90.py` verifies the pinned shard receipts, sequence hashes and track alignment. It reserves the first 5,000 rows as a fixed internal panel and checks for exact sequence overlap with training. The panel comes from the start of the release and may have different coverage from later shards. This check allows related sequences. External benchmark exclusion and homology screening would require a separately defined split.

## Run locally or test without credits

For a local run, install PyTorch 2.5–2.x with the correct accelerator support, PyArrow 16–26 and NumPy 2. Use Linux with `curl`. The following test works offline on CPU with synthetic Parquet fixtures. It covers an interrupted eight-loss run and checks the final weights against uninterrupted training.

```bash
OMP_NUM_THREADS=1 python -m unittest test_recipes test_uniref90 test_hf90
```

The following example downloads a verified subset and trains on one local GPU. Use a fresh directory. It will consume GPU time. `--limit` counts all rows including validation, while the Jobs option `--proteins` counts training rows only.

```bash
python uniref90.py work/pack --limit 105000 --valid 5000 --context 512
for k in 1 5 8; do
  python train.py work/pack "work/runs/$k" --losses "$k" --compile
done
```

For the optional frozen-encoder evaluation, run `python evaluate.py work/pack work/pack/geometry work/runs/8/final.pt work/eval/8`, substituting 1 and 5 for the other arms. This fits fresh probes on half of the 5,000 held-out proteins and scores the other half. The Jobs summary itself reports fixed-mask MLM.

The [historical runbook](LEGACY.md) preserves the screened UniRef30 experiment, PSSM supervision and precision trials. Its CPU preparation step is specific to that workflow. Use `launch.py gpu --legacy` for its matching GPU step.
