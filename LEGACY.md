> **Historical workflow.** For the current UniRef90 1/5/8 experiment, use the [main README](README.md). Defaults mentioned below apply only to this older workflow.

# RichPLM-HF

Train two **114M-parameter protein language models** on the same one million UniRef30 representatives. The control learns masked amino-acid prediction. **The default joint model (v9) averages five losses** for masked amino acids, observed 3Di, CS219, global log distance and long-range log distance. The encoder receives only corrupted amino acids and a padding mask. Inference needs only the amino-acid sequence.

This repository runs independently on Hugging Face Jobs or a single Linux GPU machine. The base dataset supplies all five targets, including the discrete evolutionary states in CS219. The default workflow skips the companion PSSM download and join. [Opt into v10 during CPU preparation](#optional-seven-loss-training) to add two profile losses. A separate [5M H200 comparison](#h200-precision-comparison-at-5m) measures masked language modelling (MLM) with compiled BF16 and Transformer Engine FP8. Data, credentials and model weights stay outside Git.

**On H200, start with compiled BF16 and calibrate at 147,456 padded tokens per GPU.** FP8 processed 16.1% more residues per second in the matched MLM runs. Compiled BF16 finished with lower validation loss. Joint training needs its own memory and throughput measurements.

## Optional Foldcomp prediction heads

`train.py --foldcomp-heads` adds any subset of the following losses. Omit the option for the original model and checkpoint format. The names match the three nested columns of the [335-protein pilot](https://huggingface.co/datasets/MichelNivard/RichPLM-Foldcomp-pilot/viewer/default/data). Each selected head is a separate linear projection from the final encoder state. Only the selected heads are allocated and their labels read.

| Name | Output per residue | Loss |
|---|---|---|
| `backbone_torsion` | Three sine/cosine pairs for φ, ψ and outgoing ω | Mean squared error on both components |
| `bond_angle` | Three standardized values for N–Cα–C, Cα–C–N and C–N–Cα | Mean squared error using training-only means and standard deviations |
| `sidechain_torsion` | Up to 11 sine/cosine pairs in [native slot order](https://huggingface.co/datasets/MichelNivard/RichPLM-Foldcomp-pilot/blob/main/slots.json) | Mean squared error on defined slots |

The side-chain stream includes O and Cβ placement angles as well as more distant atoms. It is broader than canonical χ angles. Each group contributes one term averaged over its observed angles, including at visible amino acids. All three together turn the default five-term joint objective into an equal-weight mean of eight terms. Termini with missing angles, absent slots and padding have zero weight. The pLDDT filter for Cα distances stays separate. The encoder never receives angle labels, slot masks or compression parameters.

### Reproduce the pilot on CPU

From this checkout, use Python 3.11 or later with NumPy 2, PyArrow 16 or later and PyTorch 2.5 or later. These commands use the single public Parquet file and run locally.

```bash
mkdir -p work
rev=3735eeeee180a904fd19da6757747ccd31c9d0b8
curl -fLsS "https://huggingface.co/datasets/MichelNivard/RichPLM-Foldcomp-pilot/resolve/$rev/data/data-00000-of-00001.parquet" -o work/pilot.parquet
echo '5964e5e07eed88d0f52d3cdd9c81241c22bf025c3afb3757ea527620afc03fbf  work/pilot.parquet' | sha256sum -c -
python smoke_foldcomp.py work/pilot.parquet
```

The check runs all eight combinations using a small two-layer encoder. Each run updates on 299 proteins and scores 22 validation and 14 test proteins without gradients. The split uses a hash of the UniRef30 cluster ID, with each unique sequence retained once. The default 512-residue context crops 12 chains, leaving 59,114 residues and 641,019 observed angles. A separate fixed-batch check fits eight training proteins to confirm all three losses can decrease.

### Train and evaluate an ablation

Prepare once, then use a fresh run directory for each selection. Pass just `--foldcomp-heads bond_angle` for one head, or list two or three names in any order. Keep the same seed and pack across runs. To train with the regular model, remove `--tiny` and choose a suitable device and batch budget.

```bash
export OMP_NUM_THREADS=2
pack=work/foldcomp
run=work/all-angles
python foldcomp_pack.py work/pilot.parquet "$pack"
tokens=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["splits"]["train"]["tokens"])' "$pack/manifest.json")
python train.py "$pack" "$run" --arm joint --tiny --device cpu \
  --tokens "$tokens" --padded-tokens 2048 --log-every 1 \
  --foldcomp-heads backbone_torsion bond_angle sidechain_torsion
python evaluate.py "$pack" "$pack/geometry" "$run/final.pt" "$run/valid" \
  --device cpu --split valid --probe-steps 2
```

`foldcomp_pack.py` accepts a Parquet file or a directory of shards. It decodes `minimum + code * step` to degrees once, before applying the amino-acid crop. The local memory-mapped tracks cost 68 bytes per residue for all three groups. To pack fewer columns, give the packer the same `--foldcomp-heads` option. Training can then select any subset of the prepared groups. The original UniRef30 snapshot lacks these columns, so its established production workflow keeps the original objectives.

`steps.jsonl` reports losses and label counts. The checkpoint stores the enabled heads and bond statistics. Resuming with a different set of heads fails. In `summary.json`, `native_foldcomp` reports mean absolute error in degrees across valid angles and separately at positions selected for MLM, with circular differences for torsions. For sequence-only prediction, call `model(ids, valid, objectives=tuple(model.foldcomp_heads))` on a loaded model and convert each prediction with `model.angle_degrees(name, output[name])`.

## What the comparison measures

| Training arm | Active losses | Weight per term |
| --- | --- | ---: |
| `mlm` baseline | Cross-entropy on the 15% of residues selected for corruption | 1 |
| `joint` by default (v9) | MLM, observed 3Di, CS219, global log distance and long-range log distance | 1/5 |
| `joint` with profiles (v10) | The five v9 terms plus AA profile KL and 3Di profile KL | 1/7 |

Both arms start from seed 7 with identical weights, 16 layers, width 768 and 12 heads. They see the same crops, length buckets, corruption masks and optimizer updates. Each makes one pass over 1,000,000 **training** proteins. Separate validation and test splits come from the full pinned snapshot. The optimizer is fused AdamW with a peak learning rate of 0.0003, 3% warmup and cosine decay measured in actual residues.

The 3Di and CS219 classifiers predict all defined states, including at visible amino acids. The geometry head scores all confident pairs in each crop and uses one symmetric prediction map for both distance terms. Both minimize squared differences of log(1 + distance in Å). Both endpoints require pLDDT ≥ 70. Long-range pairs have separation ≥ 24. The global target caps at 64 Å. The long-range target and both predictions are uncapped.

The linear distance loss is absent from both joint protocols. In the [A100 ablation at 5M proteins](https://huggingface.co/MichelNivard/RichPLM-Pilot-5M-PSSM-no-linear/blob/main/comparison/comparison.json), removing that term reduced masked validation loss from 2.59800 to 2.52720 with both profiles, and from 2.60758 to 2.52567 without profiles. The seven-term model scored 0.00153 nats above the five-term model (paired 95% interval −0.00083 to +0.00398). The incremental benefit of profiles remains uncertain. The A100 runs used 32,768 padded tokens and 33,706 updates, so compare objectives within that experiment.

## Training defaults

The single-GPU trainer uses BF16 autocast and fused AdamW. On H200 the trainer dynamically compiles each transformer block with explicit PyTorch scaled dot-product attention for both arms. Validation uses the native model. Other GPUs retain eager execution and a starting budget of 98,304 padded tokens. A local `train.py` run without a calibration plan selects the same hardware defaults. Pass `--no-compile` to disable compilation on a local run. A saved plan fixes the training configuration for a calibrated run.

Within each of the six length buckets the trainer groups full batches into 16-residue bands, retains random partial batches and shuffles batch order. This keeps the planner’s update count fixed for a given token budget. The validation split retains the original packing and corruption masks.

A replay of the five-million-protein pilot at 98,304 tokens reduced padding from 16.10% to 3.65%. It still made 11,222 updates. The earlier 32,768-token experiment made 33,706 updates. Changing batch size changes the optimization schedule in steps, even when residue exposure matches. In a short A100 benchmark of the earlier joint model, eager training processed about 94.7k, 98.1k and 100.2k residues/s at 32k, 65k and 98k tokens. Compiling the encoder reduced throughput in those trials.

The trainer derives the actual sample size from a verified prepared pack. The CPU launcher below still builds the pinned one-million-protein pilot. A full-corpus run requires a complete base snapshot, a correspondingly sized prepared pack and a separate time and storage budget. Fresh packs record `joint_loss_version`. An older calibration pack without this field defaults to v9 even if profile files are present. A frozen v10 production plan stays v10. To change objectives, use a fresh output repository or experiment directory, prepare the chosen pack and recalibrate. Old checkpoints remain loadable for inference with `model.load_checkpoint_model`. Resume a historical training run with its original source and data.

## Run on Hugging Face Jobs

Use Python 3.12, curl and a Hugging Face account with Jobs access, credits and permission to create a private model repository. The launcher bundles a standalone Linux x86-64 MMseqs2 binary into the private CPU job. You can prepare the job from another operating system. No Slurm installation or local GPU is required.

```bash
git clone https://github.com/MichelNivard/RichPLM-HF.git
cd RichPLM-HF
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
hf auth login

mkdir -p work
curl -fLsS --retry 4 https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz -o work/mmseqs.tar.gz
tar -xzf work/mmseqs.tar.gz -C work
python hf_holdout.py work/cache work/catalog
```

The exclusion catalog is prepared locally. Its FASTA must have the expected SHA-256 and 5,470 unique full chains. Check the MMseqs2 release you use. The original pilot run used build `32b48e93affa7df07b0c4331cff06cac1741716e`. The CPU job records its actual version.

### 1. Prepare once on CPU XL

Set a new output name under your personal account. A dry run checks the launch arguments. Adding `--execute` creates the private output repository and submits a billable job.

```bash
export OUT="YOUR_HF_USERNAME/RichPLM-Pilot-1M-v9"
python launch.py cpu --repo "$OUT" --mmseqs work/mmseqs/bin/mmseqs
python launch.py cpu --repo "$OUT" --mmseqs work/mmseqs/bin/mmseqs --execute
python launch.py status --repo "$OUT"
```

Wait for CPU completion. This stage checks free space, downloads about 49.5 GB of verified base shards, prepares candidates and removes benchmark hits. The prepared pack and its file checksums are committed together. CPU timeout is at most 115 minutes. For the default five losses, continue to step 2.

#### Optional seven-loss training

For v10, replace the step 1 commands above with these commands in a fresh repository. The `--profiles` flag takes no argument and applies only to CPU preparation. Both the dry run and submission should include it. GPU calibration and training follow the prepared pack.

```bash
export OUT="YOUR_HF_USERNAME/RichPLM-Pilot-1M-v10"
python launch.py cpu --repo "$OUT" --mmseqs work/mmseqs/bin/mmseqs --profiles
python launch.py cpu --repo "$OUT" --mmseqs work/mmseqs/bin/mmseqs --profiles --execute
python launch.py status --repo "$OUT"
```

This option downloads the pinned companion shards and joins both profiles on CPU. Both profile heads supervise all supported positions, including visible and conserved positions. At depth n ≥ 2 the weight is (n − 1)/(n + 3). Each alphabet uses its own per-residue depth. Unsupported sites get zero weight.

### 2. Calibrate and train on one GPU

Check live capacity with `hf jobs hardware`. A fresh run defaults to `rtx-pro-6000`. The example selects one H200. Alternatives include `--flavor a100-large` for an 80 GB A100 or `--flavor l40sx1` for a 48 GB L40S. The launcher prices the chosen device and calibrates both arms on that device. Once a calibration plan is saved, resume on the same GPU model.

```bash
python launch.py gpu --legacy --repo "$OUT" --flavor h200 --max-usd 24
python launch.py gpu --legacy --repo "$OUT" --flavor h200 --max-usd 24 --execute
python launch.py status --repo "$OUT"
```

The default estimate allows up to $24 for this experiment across CPU and GPU compute. The launcher checks rates, reserves startup time, counts earlier jobs with the same output repository, disables automatic retries and caps the GPU job at 478 minutes. The GPU queue window is six hours. The paid runtime limit is separate. A confirmed capacity timeout before a worker starts uses no compute. The accounting depends on the job history visible to your account. Use a dedicated repository and submit from one client at a time. The estimate excludes any storage charges. Check [Hugging Face pricing](https://huggingface.co/docs/hub/en/jobs-pricing) before use.

Calibration starts at **147,456 padded tokens per update on H200** and 98,304 on other devices. It checks the longest sequences, confirms both arms separately and selects one common batch. After an out-of-memory error or a reading above 90% reserved GPU memory, calibration tries the next smaller budget in the sequence 147,456 → 98,304 → 65,536 → 32,768 → 16,384 → 8,192. Check `runs/plan.json` for the selected batch and compilation mode. Each trial must record 60 seconds of steady throughput. Calibration weights are discarded. Both arms must fit the remaining time at 90% of measured speed with a 12-minute reserve.

The H200 job uses the NVIDIA PyTorch 25.06 container. The attention audit in `runs/attention.json` reports a native eager reference on one representative padded batch. Kernel selection can change with compilation, masks, shapes or hardware. To inspect another reference shape, run `python attention_audit.py --padded-tokens 147456 --length 512`.

### 3. Read results or resume

In your private Hub model repository, open `runs/curves.svg`, `runs/curves.csv` and `runs/comparison.json`. The curves compare held-out masked negative log likelihood in nats at 23 matched exposures. A negative **joint minus MLM** difference favours joint training. The 95% intervals use 2,000 paired bootstrap samples of validation proteins and are conditional on this training seed. A single pair tests the combined recipe. To measure the incremental effect of the profiles, compare matched v9 and v10 joint runs.

Final weights are in `runs/mlm/final.pt` and `runs/joint/final.pt`. Each `latest.pt` also carries optimizer state, random generators and the training cursor. Local checkpoints are saved every 500 steps. Uploads run approximately every 20 minutes and at the end of each arm. If interrupted after the plan has been recorded, use the same checkout, job hardware, budget and output repository.

```bash
python launch.py gpu --legacy --repo "$OUT" --resume --max-usd 24 --execute
```

The launcher verifies the original pack revision, core code hashes, PyTorch version and GPU model. It refuses to rerun a completed comparison. A failure before a saved plan requires a fresh calibration. Check the failed job log and remaining budget before retrying.

## Reuse a screened pack on a different machine

For another local run on the **same million proteins**, download only the frozen pack from the private output repository. Use the commit printed as `PREPARED_REVISION` by the CPU job. This reuses the prepared targets and screen. Pick a fresh directory for a fresh pair and verify the reported `loss_version` before interpreting results.

```bash
export PACK_REV="YOUR_CPU_OUTPUT_COMMIT"
hf download "$OUT" --revision "$PACK_REV" --include "prepared/*" --local-dir work/replay
CUDA_VISIBLE_DEVICES=0 python hf_train.py work/replay --minutes 478
```

The trainer verifies the downloaded files against `prepared/inventory.json`. In that directory, `screen.json` records the software version, thresholds, counts and provenance. `blocked.npy` contains the excluded indices in the original candidate pool. `pack/source_rows.bin` contains the selected indices as little-endian int32 values. Those indices apply only to the exact ordered pool recorded in `pool.json`. Reusing the pack requires no additional MMseqs2 work. New proteins require screening.

## Run on another cloud machine

Start with the same checkout, Python environment and holdout catalog. Use Linux, one visible BF16-capable CUDA GPU, local SSD and a compatible PyTorch build. These commands write to your local working directory. They submit no jobs. Keep that directory on persistent storage or copy it before releasing the machine.

```bash
python -m pip install pyarrow==26.0.1
export PATH="$PWD/work/mmseqs/bin:$PATH"
python hf_prepare.py work/experiment work/catalog --threads 14

# Example training environment for Blackwell
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
CUDA_VISIBLE_DEVICES=0 python hf_train.py work/experiment --minutes 478
python hf_compare.py work/experiment/runs
```

To select v10 locally, replace the preparation command above with `python hf_prepare.py work/experiment-v10 work/catalog --threads 14 --profiles` and use `work/experiment-v10` for training and comparison. Leave the training flags unchanged.

Preparation checks for 110 GB free. If you split CPU and GPU machines, transfer the entire `work/experiment/prepared/` directory and install the Python dependencies on the GPU machine. Use `--calibration-only` on the first invocation of `hf_train.py` to stop at the measured plan. Reuse the same directory to continue. Set your provider's own billing limit on other cloud machines.

## H200 precision comparison at 5M

The [public H200 results and checkpoints](https://huggingface.co/MichelNivard/RichPLM-5M-H200-147k) compare two **MLM-only** runs at 147,456 padded tokens per update. Each saw the same 5,000,000 proteins and 925,208,106 non-padding residues in 7,483 updates. Lower validation negative log likelihood (NLL) is better.

| Implementation | NLL at 1M | NLL at 5M | Residues/s | Training minutes | Peak allocated GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compiled BF16 | 2.637174 | 2.592048 | 396,317 | 38.91 | 70.47 |
| Transformer Engine FP8 | 2.637216 | 2.599959 | 460,227 | 33.51 | 59.43 |

FP8 minus BF16 was +0.000042 nats per masked residue at 1M (paired 95% interval −0.000302 to +0.000391) and **+0.007911 at 5M** (+0.005935 to +0.010136). FP8's final perplexity was 0.79% higher. The [45 matched measurements](https://huggingface.co/MichelNivard/RichPLM-5M-H200-147k/blob/main/comparison/mlm.csv) use the native model and 36,136 fixed masked sites in 1,302 proteins. The intervals use 2,000 paired bootstrap resamples of validation proteins and condition on training seed 7.

Both arms shared initial weights, input corruption seeds, batches and learning-rate schedules. The second stage retained AdamW state and restarted the learning rate after 1M proteins. The extra 4M had no additional sequence-similarity screen. FP8 used delayed scaling, fused normalization and a BF16 residual stream. The comparison includes differences in residual precision, kernels and dropout draws. Throughput includes compilation, periodic validation and in-loop checkpointing. It excludes setup and final uploads.

### Recompute the published comparison

From the repository root with Python 3.12 and the packages below, download only the public validation curves. This runs locally without a GPU, private data or a training job.

```bash
python -m pip install huggingface_hub==2.7.0 numpy==2.2.6
export PAIR="MichelNivard/RichPLM-5M-H200-147k"
hf download "$PAIR" --include "*/*/validation_curve.json" --local-dir work/precision
python compare_matched.py --root work/precision
```

The comparison verifies the common initialization, batch hashes, validation masks, stage boundary and exposures. It writes `comparison/mlm.json` and `comparison/mlm.csv` under the chosen root.

### Replay both training runs

Replay requires Bash, Hugging Face Jobs access, the original private 1M pack and the 4M extension. Choose a fresh personal output repository and a fresh directory for job IDs. The first command after login checks access, pricing and credits. The second submits **two billable H200 jobs**, each with a 58-minute runtime limit. The launcher caps the combined compute estimate at $10 including startup reserves. Results are private by default. Adding `--public` to the launch publishes both checkpoints, recovery states, code and metrics.

```bash
export REPLAY="YOUR_HF_USERNAME/RichPLM-5M-H200-replay"
hf auth login
python launch_matched.py --repo "$REPLAY" --out work/replay-ids
python launch_matched.py --repo "$REPLAY" --out work/replay-ids --execute
```

After both jobs complete, repeat the comparison above with `PAIR="$REPLAY"` and a new local directory. Final weights are in `bf16/second/final.pt` and `fp8/second/final.pt`. The [archived source bundle](https://huggingface.co/MichelNivard/RichPLM-5M-H200-147k/resolve/main/source/matched.tar.gz) preserves the exact code used in the published runs.

## H200 speed trials

At 98,304 padded tokens per step, the stock BF16 encoder measured **301k real residues/s**. Compiling the explicit BF16 blocks reached **399k**, compared with **109k** for eager TorchAO FP8. In the matched Transformer Engine suite, fused blocks with BF16 residuals reached **396k** in BF16 and **448k** with FP8 projections. Their respective final masked losses were 2.65596 and 2.65860 nats. Each figure comes from one short MLM run. These measurements do not predict joint training speed or long-run convergence.

The [public measurements](https://huggingface.co/MichelNivard/RichPLM-H200-speed/tree/main/speed) include two BF16 baselines. `native` uses PyTorch's encoder, while `bf16` uses the same explicit attention and projection layout as `torchao`. Compare `bf16` with `torchao` to isolate dynamic FP8 projection overhead. The Transformer Engine trials also change the implementation of the projections. `te_fused` fuses layer normalization and `te_flash` additionally packs attention within each protein.

Replay requires read access to the private 1M pack pinned in `speed.py`. For measurements on your own prepared pack, use the local benchmark below. To replay on one Hugging Face H200, set a fresh output repository under your account. The first command checks the budget and builds the bundle locally. The second submits a billable job. Omit `--public` for private results.

```bash
export SPEED_OUT="YOUR_HF_USERNAME/RichPLM-H200-speed"
python launch_speed.py --repo "$SPEED_OUT" --public
python launch_speed.py --repo "$SPEED_OUT" --public --execute
```

The default plan runs ten trials in separate processes on one GPU with a 48-minute job timeout. It starts with both BF16 baselines, then tests FP8 scaling, fusion, attention, compilation and a larger batch. It substitutes other configurations after failures. Check `runs` and `failed` in `speed/results.json` for actual coverage. To run just the three precision controls, add `--trials native,bf16,torchao`. Use `--retry` only after a failed job. The launcher limits total estimated compute under one output name to $6 including reserves.

Each trial resets weights and optimizer state, trains for 24 warmup and 104 timed updates, then scores the same masked sites with the native model. Rates count real residues and include batch preparation, forward and backward passes, clipping and optimizer updates. Warmup, validation and uploads are excluded. Check `batch_hash` and `total_residues` before comparing losses. The 147,456-token test sees more examples than the 98,304-token controls. A falling finite loss over 128 updates is only an early stability check. The benchmark saves measurements and discards weights.

### Compare the same Transformer Engine layers at both precisions

The [matched H200 trials](https://huggingface.co/MichelNivard/RichPLM-H200-paired) switch FP8 off and on within each of five pairs. The BF16 variants check for zero active FP8 projections. The FP8 variants check for 64. Each pair uses identical batch indices and validation masks.

```bash
export PAIR_OUT="YOUR_HF_USERNAME/RichPLM-H200-paired"
export TRIALS="te_fused_bf16,te_fused,te_fast,te_fast_bf16,te_slim_bf16,te_slim,te_flash,te_flash_bf16,te_slim_bf16_large,te_slim_large"
python launch_speed.py --repo "$PAIR_OUT" --trials "$TRIALS" --minutes 16 --public
python launch_speed.py --repo "$PAIR_OUT" --trials "$TRIALS" --minutes 16 --public --execute
```

| Variant | What changes |
| --- | --- |
| `te_fused` | Fuse the normalization with the input projection for self-attention and the feed-forward block. |
| `te_fast` | Keep the fused layers and skip a transpose before dropout. This can change which elements the dropout mask selects. |
| `te_slim` | Also use a BF16 residual stream. Master weights remain FP32. |
| `te_flash` | Start from the fused layers and pack valid residues for FlashAttention, preserving protein boundaries. |
| `te_slim_large` | Use the BF16 residual stream and increase the padded token budget to 147,456. |

The `_bf16` suffix disables FP8, with the size suffix last when present. The short trials use the NVIDIA PyTorch 25.06 container. To reproduce a given job exactly, use its archived source bundle. The original 5M TorchAO launcher below uses a different software stack.

## H200 FP8 MLM pilot

The separate launcher trains one 114M model on the two original snapshots, preserving the first one million proteins and the four-million-protein extension, AdamW state, learning-rate restart and fixed validation masks. It requires read access to the original private 1M pack and the 5M extension. Only the model owner or a collaborator with the necessary access can replay this exact cohort. The final four million proteins received no additional similarity screen.

On a client with the dependencies above and an authenticated HF account, use a new personal output name. The first command performs a dry run. The second submits one billable job and publishes the code, optimizer state, checkpoints, metrics and comparison in the requested public repository. Omit `--public` for private outputs.

```bash
export FP8_OUT="YOUR_HF_USERNAME/RichPLM-5M-MLM-H200-FP8"
python launch_fp8.py --repo "$FP8_OUT" --public
python launch_fp8.py --repo "$FP8_OUT" --public --execute
```

The launcher limits total estimated cost to $13, including failed attempts under that output name. Use `--resume` with the same visibility to retry a failed attempt. It trains with PyTorch 2.8.0 and TorchAO 0.13.0. The query/key/value projection, attention output and two feedforward projections per block use dynamic FP8 scaling. Attention uses PyTorch SDPA with BF16 autocast. Validation and inference use the native master model. The trainer verifies hardware scaled matrix multiplies on the first step of each stage. Read `fp8/second/final.pt`, `fp8/second/operators.json` and `comparison/mlm.json` in the output repository. Only the 1M and 5M endpoints have exact exposure parity with the earlier A100 run. Training batches and training masks change.

### Isolate precision overhead on one GPU

Install the pinned TorchAO alongside PyTorch 2.8.0 on a suitable GPU. The following local benchmark uses the same real batches for every setting. It discards trial weights, saves no data and submits no cloud jobs. Compare `batch_hash`, `residues_s`, peak memory and warmup time. The native arm uses the stock BF16 encoder. The other two arms use the same explicit attention layout to isolate projection precision. Compilation may add overhead when shapes vary.

```bash
python -m pip install --no-deps torchao==0.13.0
export PACK=work/experiment/prepared/pack
python benchmark_precision.py "$PACK" --precision native
python benchmark_precision.py "$PACK" --precision bf16
python benchmark_precision.py "$PACK" --precision bf16 --compile
python benchmark_precision.py "$PACK" --precision fp8
python benchmark_precision.py "$PACK" --precision fp8 --compile

# In NVIDIA PyTorch 25.06 with Transformer Engine installed
python benchmark_precision.py "$PACK" --precision te_slim_bf16
python benchmark_precision.py "$PACK" --precision te_slim
```

This local diagnostic uses a constant learning rate and reports training losses only. The hosted suite uses the pilot schedule, a fixed validation panel and a pinned prepared pack. Keep these two sources of measurements separate.

## Data provenance and exclusions

* [Base snapshot](https://huggingface.co/datasets/MichelNivard/uniref30-afdb-3di-cs219-ca/tree/c64a42115b909f2b8b100c0d8c72cdf97f54c886) has 13,907,411 published representatives in 157 verified shards. It is an intermediate snapshot of the larger collection.
* **Optional v10 only.** The [profile snapshot](https://huggingface.co/datasets/MichelNivard/uniref30-evolutionary-profiles/tree/326c164a49decc17f99bcb5216ef34fddfd4e5f1) has 248 verified shards. The loader reads the 52 containing sites with at least two contributors. It checks the UniRef30 ID, representative accession, full length and sequence digest before applying a shared crop of at most 512 residues.
* The first 64 bits of the sequence digest modulo 10,000 assign buckets 0 and 1 to validation and test. An independent 11% hash filter samples training candidates across all shards. The pool removes noncanonical sequences, chains shorter than 30 and duplicate full chains. The final seeded sample is drawn after screening.
* The screen checks exact sequences and MMseqs2 hits with ≥30% identity and ≥80% coverage of both full chains against ProteinGym, CLEAN, DeepLoc and TAPE test chains. Short shared domains can remain. The internal splits can share homologues. For v10, contributors to precomputed profiles cannot be screened individually.
* The holdout manifest is specific to exclusions. If preparing external evaluation tables with `benchmarks.py`, verify the identical holdout FASTA and shared source checksums. The scoring manifest includes additional files. Frozen contact probes in `evaluate.py` and external scoring are outside the two-arm training job.

## Checks

```bash
# With torch and pyarrow installed, this uses synthetic data and CPU only.
OMP_NUM_THREADS=2 python -m unittest discover -v
# Optional v10 profile checks
OMP_NUM_THREADS=2 python smoke_profiles.py
```

The additional v10 smoke test checks profile matching, crops, missing labels, loss normalization, checkpoint recovery and evaluation. Its throughput trials are simulated. Real rates are stored in `runs/calibrate/trials.json` and `runs/plan.json` on the training machine.
