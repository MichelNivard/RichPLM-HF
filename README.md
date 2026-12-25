# RichPLM on Hugging Face Jobs

The default experiment trains **three matched models of about 129M parameters each** on [RichPLM UniRef90 2025_03](https://huggingface.co/datasets/MichelNivard/RichPLM-UniRef90-2025-03). One H200 job prepares the data once, then runs the 1-, 5- and 8-loss models sequentially. Every model uses the same 100,000 training proteins, 5,000 held-out proteins, 512-position context, 98,304 padded tokens per step, seed 7, packed attention and grouped Muon plus AdamW. The default is a bounded pilot. The [Anvil run plan](https://github.com/MichelNivard/RichPLM-Pilot#readme) covers the whole release and larger sizes.

The H200 worker uses the Speedrun mixed-precision schedule. Attention, embeddings, heads, and the first and last two transformer layers stay out of FP8. Only the inner layers’ linear projections use FP8 from 3% to 80% of training. Validation uses the native model. Resumable checkpoints include optimizer and Transformer Engine scaling state.

[Start a comparison](#start-a-comparison) · [Read results or resume](#read-results-or-resume) · [Training defaults](#uniref90-training-defaults) · [Run locally](#run-locally-or-test-without-credits)

## Learning more from each protein

The eight-loss Speedrun model needed only **5 million proteins** to reach a lower validation loss than the original eight-loss model reached after **15 million** (2.37409 versus 2.38923 nats per masked amino acid). Speedrun finished at **2.20338** after 15 million. All four runs used the same 214,270 masked positions across 5,000 held-out proteins. Lower is better.

![Held-out masked amino-acid loss through 15M proteins. Final losses were 2.45587 for MLM alone, 2.41698 for five losses, 2.38923 for eight losses and 2.20338 for Speedrun with eight losses.](RichPLM-15M-MLM.png)

### How structure and evolution help predict amino acids

Consider two residues far apart in the sequence that sit next to each other in the folded protein. A distance loss teaches the shared encoder about that contact even when neither residue is masked. The [five-loss model](#what-the-three-models-learn) combines masked language modeling (MLM) with two distance losses, local structural environments (3Di) and evolutionary information (CS219). The eight-loss model also predicts backbone torsions, bond angles and side-chain torsions. All these targets train the same encoder. At inference it needs only the amino-acid sequence.

In the three original runs at 15M proteins, adding the first four auxiliary losses reduced held-out MLM loss from **2.45587 to 2.41698**. Adding the three angle losses brought it to **2.38923**. That is a gain in **sample efficiency**. The extra predictions take computation during training, but each protein supplies more information about which amino acids fit its context.

### How Muon affected loss and training time

Inspired by [Keller Jordan’s modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt), we tested [Muon](https://github.com/KellerJordan/Muon) in [RichPLM-Speedrun-HF](https://github.com/MichelNivard/RichPLM-Speedrun-HF). Muon approximately orthogonalizes the momentum updates for attention and feed-forward weight matrices. AdamW handles the remaining parameters, including embeddings and prediction heads.

The [1M-protein comparisons](https://github.com/MichelNivard/RichPLM-Speedrun-HF/blob/1fa435bee3e5d5d813a633953492923453c23231/results.csv) separate the optimizer change from the rest of the recipe. Each run used eight losses and 3,295 updates on one H200.

| Training recipe | Held-out MLM loss ↓ | Trainer time |
| --- | ---: | ---: |
| AdamW, packed attention, 10% dropout | 2.60956 | 747 s |
| Muon + AdamW, same packing and dropout | 2.53095 | 761 s |
| Full Speedrun recipe | **2.48426** | **627 s** |

Switching the encoder matrices to Muon improved loss at the same update count and cost 14 extra seconds. The full recipe also tuned learning rates by parameter group, added a lookup table for neighboring amino acids (the engram), disabled dropout and used selective FP8. The full recipe reached a lower loss in **16% less trainer time** than the packed AdamW run.

### How the eight objectives changed

![Original and Speedrun training curves for MLM, CS219, 3Di, three angle losses and two distance losses. All eight were lower for Speedrun over the final million proteins.](RichPLM-15M-eight-losses.png)

Each curve averages **training losses** from logged batches over the preceding million proteins. Speedrun finished lower on all eight. The largest reductions over 14–15M were in global (30.9%) and long-range (29.2%) distance loss. CS219 changed the least (1.9%). The distance percentages refer to squared errors on the log scale.

The original runs used 10% dropout and a 5M schedule followed by a 10M continuation. Speedrun used one 15M schedule and added about 15M engram parameters to the same 16-layer backbone. The runs logged different batches after 5M. Only MLM was measured on the fixed validation panel. These single runs compare complete recipes, so the 15M gap cannot be attributed to Muon alone.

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

The last command checks the account, job history and hardware price and prints a dry run. The defaults are `--size 100m --losses 1 5 8 --proteins 100000 --minutes 55 --max-usd 5`. The launcher includes two extra minutes in its cost estimate, verifies the live rate and rejects a price above its configured ceiling. Only the next `--execute` command creates the private output and starts paid compute.

```bash
python launch.py gpu --repo "$OUT" --execute
python launch.py status --repo "$OUT"
```

Use the job URL printed by the launcher for live logs. Preparation happens on the same worker. It downloads verified Parquet shards until the requested rows are available and packs the same contiguous sequence crop and aligned targets for all runs. Each training row is presented once per model. The job records the encoder and optimizer settings in `runs/plan.json`.

To change the pilot, supply `--proteins N` (up to 1,000,000 training proteins per arm) or a subset such as `--losses 5 8` on both the preview and submission. Use a new output name for each comparison. Increase `--minutes` and the cumulative `--max-usd` explicitly if needed. The time limit includes preparation, training and uploads.

Choose `--size 100m`, `400m`, `600m` or `1b`. The launcher selects 512 positions at 100M, 768 at 400M and 1,024 at 600M and 1B. It prints the [batch and optimizer settings](#uniref90-training-defaults) before submission. This preview selects eight losses at 600M and starts no job.

```bash
python launch.py gpu --repo YOUR_USERNAME/richplm-600m-8 --size 600m --losses 8
```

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

Compare MLM on the same masks. The total training loss combines different targets in each model. The worker periodically uploads checkpoints and saves after each model. If the time reserve is reached, a job may exit with partial progress. Check `status` and the saved files. After the worker stops, use the same output, size, protein count and loss selection with `--resume`. The example below allows up to $10 **in total** across the original job and the retry.

```bash
python launch.py gpu --repo "$OUT" --resume --max-usd 10
python launch.py gpu --repo "$OUT" --resume --max-usd 10 --execute
```

Resume uses the original code bundle, reconstructs the pack and verifies its recorded hashes. It skips completed models and continues the incomplete one from the last uploaded checkpoint. A failure before that first checkpoint can require restarting an arm. The launcher refuses to start another job for an active or completed comparison.

## Speedrun encoder

The 1-, 5- and 8-loss runs share the encoder from the [15M-protein Speedrun recipe](https://github.com/MichelNivard/RichPLM-Speedrun-HF/tree/1fa435bee3e5d5d813a633953492923453c23231). The engram reads **only the corrupted amino-acid sequence**. One table uses neighbours at −1 and +1. The other uses −2, −1, +1 and +2. Both exclude the centre. The alphabet contains 20 residues, a boundary and a mask. Keys are formed separately for each chain before packing.

Each lookup returns a vector of the width below. A bias-free projection combines the two vectors, then a learned gain per channel, initialized to 0.25, scales the addition to the token and position embeddings. All transformer layers are retained. Dropout is zero. No structural labels, protein names or family annotations enter the network.

| Backbone preset | Layers × hidden width | Context shown | Width per lookup | Engram parameters | Total with 8 losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| `100m` | 16 × 768 | 512 | 64 | 15,122,432 | 129,361,186 |
| `200m` | 16 × 1,024 | 512 | 64 | 15,155,456 | 217,805,090 |
| `400m` | 32 × 1,024 | 768 | 64 | 15,155,456 | 419,607,074 |
| `600m` | 32 × 1,280 | 1,024 | 128 | 30,375,680 | 662,096,930 |
| `1b` | 36 × 1,536 | 1,024 | 128 | 30,441,472 | 1,052,827,682 |

The preset determines engram width independently of context. `200m` is available through `train.py --model-size 200m`. The 15M-protein experiment used the `100m` preset with eight losses. The larger presets have short eight-loss measurements below.

Muon updates the encoder attention and feed-forward matrices with five Newton–Schulz steps. AdamW uses 10× the base rate for token, position and engram tables, 3× for prediction heads and 1× for remaining parameters. The two optimizers have independent peak rates. Both use a 3% warmup and cosine decay to 10% of peak by real residue count. The global gradient norm limit is 1.0.

### UniRef90 training defaults

The 1-, 5- and 8-loss arms share these settings within each size. The batch is a ceiling on padded tokens per update. The number of real residues varies with sequence length.

| Preset | Padded tokens | AdamW base peak | Muon peak | Eight-loss H200 peak |
| --- | ---: | ---: | ---: | ---: |
| `100m` | 98,304 | 0.00030 | 0.012 | — |
| `200m` | 49,152 | 0.00030 | 0.012 | — |
| `400m` | 46,080 | 0.00030 | 0.012 | 56.77 GB |
| `600m` | 36,864 | 0.00024 | 0.012 | 58.81 GB |
| `1b` | 23,040 | 0.00008 | 0.004 | 52.35 GB |

Short eight-loss H200 tests with selective FP8 used identical examples and masks within each size. Increasing the three largest batches by 50% raised throughput by 9.6%, 10.7% and 16.9%, respectively. The peaks above are sampled whole-device usage in decimal GB. They cover the tested mixed-precision path only. Verify memory on the target GPU and backend.

At 1B, reducing only the AdamW base peak by 20% lowered clipping from 10 to 6 of the last 80 updates. Mean held-out MLM loss across steps 160, 200 and 240 went from 2.67635 to 2.67395 nats. The 600M preset applies the same 20% reduction by extrapolation. Its batch test used 0.00030. Only 1B received a learning-rate comparison. These single-seed checks cover early training.

Use `model.load_checkpoint_model(path, device)` for inference. It reads the saved engram dimensions and supports the original Speedrun model and older checkpoints without an engram. The historical `--arm` interface retains the original encoder and AdamW. Use a fresh run directory for a new recipe. Resume an older run with its original code.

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

For a local run, install PyTorch 2.5–2.x with the correct accelerator support, PyArrow 16–26 and a NumPy version compatible with that PyTorch build. The NVIDIA 25.06 Jobs worker pins NumPy 1.26.4 and PyArrow 19.0.1. Keep the local submission environment separate from the worker image. Use Linux with `curl`. The following test works offline on CPU with synthetic Parquet fixtures. It covers an interrupted eight-loss run and checks the final weights against uninterrupted training.

```bash
OMP_NUM_THREADS=1 python -m unittest test_engram test_recipes test_uniref90 test_hf90
```

The Jobs launcher defaults to `100m` at 512 positions. For a larger local run, pack the matching context and pass `--model-size` to `train.py`. For local single-GPU training, `--backend mixed` reproduces the H200 execution path with NVIDIA Transformer Engine in `nvcr.io/nvidia/pytorch:25.06-py3`. Use it without `--compile`. Use `--backend packed --compile` for packed BF16 on a supported CUDA FlashAttention build. The local default `--backend native` uses regular padded PyTorch attention and the same engram and optimizer.

The following example downloads a verified subset and trains on one local GPU. Use a fresh directory. It will consume GPU time. `--limit` counts all rows including validation, while the Jobs option `--proteins` counts training rows only.

```bash
python uniref90.py work/pack --limit 105000 --valid 5000 --context 512
for k in 1 5 8; do
  python train.py work/pack "work/runs/$k" --losses "$k" --compile
done
```

For the optional frozen-encoder evaluation, run `python evaluate.py work/pack work/pack/geometry work/runs/8/final.pt work/eval/8`, substituting 1 and 5 for the other arms. This fits fresh probes on half of the 5,000 held-out proteins and scores the other half. The Jobs summary itself reports fixed-mask MLM.

The [historical runbook](LEGACY.md) preserves the screened UniRef30 experiment, PSSM supervision and precision trials. Its CPU preparation step is specific to that workflow. Use `launch.py gpu --legacy` for its matching GPU step.
