# RichPLM-HF

Train two **114M-parameter protein language models** on the same one million UniRef30 representatives. The control learns masked amino-acid prediction. The joint model learns that task alongside sequence profiles, structure profiles, local structural tokens and distances. The encoder receives only corrupted amino acids and a padding mask. Inference needs only the amino-acid sequence.

This repository runs independently on Hugging Face Jobs or a single Linux GPU machine. It contains the v8 training implementation and a CPU preparation stage. Data, credentials and model weights stay outside Git.

## What the comparison measures

| Training arm | Losses |
| --- | --- |
| `mlm` | Cross-entropy on the 15% of residues selected for corruption |
| `joint` | MLM, observed 3Di, CS219, amino-acid profile KL, 3Di profile KL, global log distance, long-range log distance and scaled long-range linear distance. Each term has coefficient 1/8. |

Both arms start from seed 7 with identical weights, 16 layers, width 768 and 12 heads. They see the same crops, length buckets, corruption masks and optimizer updates. Each makes one pass over 1,000,000 **training** proteins. Separate validation and test splits come from the full pinned snapshot. The optimizer is fused AdamW with a peak learning rate of 0.0003, 3% warmup and cosine decay measured in actual residues.

Both profile heads supervise all supported positions, including visible and conserved positions. At depth n ≥ 2 the weight is (n − 1)/(n + 3). Each alphabet uses its own per-residue depth. Unsupported sites get zero weight. The geometry head scores all confident pairs in each crop and reuses one distance map across the three terms. Both endpoints require pLDDT ≥ 70. Long-range pairs have separation ≥ 24. The global target caps at 64 Å. Linear squared error is divided by 256.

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
export OUT="YOUR_HF_USERNAME/RichPLM-Pilot-1M-v8"
python launch.py cpu --repo "$OUT" --mmseqs work/mmseqs/bin/mmseqs
python launch.py cpu --repo "$OUT" --mmseqs work/mmseqs/bin/mmseqs --execute
python launch.py status --repo "$OUT"
```

Wait for CPU completion. This stage checks free space, downloads about 57.6 GB of verified shards, prepares candidates, removes benchmark hits and joins the profiles once. The prepared pack and its file checksums are committed together. CPU timeout is at most 115 minutes.

### 2. Calibrate and train on one GPU

Check live capacity with `hf jobs hardware`. A fresh run defaults to `rtx-pro-6000`. Supply `--flavor a100-large` for one 80 GB A100 or `--flavor l40sx1` for one 48 GB L40S. The example uses the A100. The launcher prices the chosen device and calibrates it on the same data. It never requests several devices in parallel. Once a calibration plan is saved, resume on the same GPU model.

```bash
python launch.py gpu --repo "$OUT" --flavor a100-large --max-usd 24
python launch.py gpu --repo "$OUT" --flavor a100-large --max-usd 24 --execute
python launch.py status --repo "$OUT"
```

The default estimate allows up to $24 for this experiment across CPU and GPU compute. The launcher checks rates, reserves startup time, counts earlier jobs with the same output repository, disables automatic retries and caps the GPU job at 478 minutes. The GPU queue window is six hours. The paid runtime limit is separate. A confirmed capacity timeout before a worker starts uses no compute. The accounting depends on the job history visible to your account. Use a dedicated repository and submit from one client at a time. The estimate excludes any storage charges. Check [Hugging Face pricing](https://huggingface.co/docs/hub/en/jobs-pricing) before use.

Calibration tests 8,192, 16,384 and 32,768 padded tokens, starting with two 512-residue stress batches. It selects the smallest safe joint batch within 5% of peak throughput, then confirms both arms independently. A safe result requires at least 60 seconds of steady measurements and at most 90% reserved GPU memory. Calibration weights are discarded. The job estimates both full passes at 90% of measured throughput and keeps an additional 12-minute reserve. If the pair does not fit, training stops before the first update. The cohort and objectives stay fixed.

### 3. Read results or resume

In your private Hub model repository, open `runs/curves.svg`, `runs/curves.csv` and `runs/comparison.json`. The curves compare held-out masked negative log likelihood in nats at 23 matched exposures. A negative **joint minus MLM** difference favours joint training. The 95% intervals use 2,000 paired bootstrap samples of validation proteins and are conditional on this training seed. A single pass tests the combined recipe. Isolating the effect of the profiles would require a third arm.

Final weights are in `runs/mlm/final.pt` and `runs/joint/final.pt`. Each `latest.pt` also carries optimizer state, random generators and the training cursor. Local checkpoints are saved every 500 steps. Uploads run approximately every 20 minutes and at the end of each arm. If interrupted after the plan has been recorded, use the same checkout, job hardware, budget and output repository.

```bash
python launch.py gpu --repo "$OUT" --resume --max-usd 24 --execute
```

The launcher verifies the original pack revision, core code hashes, PyTorch version and GPU model. It refuses to rerun a completed comparison. A failure before a saved plan requires a fresh calibration. Check the failed job log and remaining budget before retrying.

## Reuse a screened pack on a different machine

For another local run on the **same million proteins**, download only the frozen pack from the private output repository. Use the commit printed as `PREPARED_REVISION` by the CPU job. This skips all source downloads, screening and profile joins. Pick a fresh directory for a fresh pair.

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

Preparation checks for 110 GB free. If you split CPU and GPU machines, transfer the entire `work/experiment/prepared/` directory and install the Python dependencies on the GPU machine. Use `--calibration-only` on the first invocation of `hf_train.py` to stop at the measured plan. Reuse the same directory to continue. Set your provider's own billing limit on other cloud machines.

## Data provenance and exclusions

* [Base snapshot](https://huggingface.co/datasets/MichelNivard/uniref30-afdb-3di-cs219-ca/tree/c64a42115b909f2b8b100c0d8c72cdf97f54c886) has 13,907,411 published representatives in 157 verified shards. It is an intermediate snapshot of the larger collection.
* [Profile snapshot](https://huggingface.co/datasets/MichelNivard/uniref30-evolutionary-profiles/tree/326c164a49decc17f99bcb5216ef34fddfd4e5f1) has 248 verified shards. The loader reads the 52 containing sites with at least two contributors. It checks the UniRef30 ID, representative accession, full length and sequence digest before applying a shared crop of at most 512 residues.
* The first 64 bits of the sequence digest modulo 10,000 assign buckets 0 and 1 to validation and test. An independent 11% hash filter samples training candidates across all shards. The pool removes noncanonical sequences, chains shorter than 30 and duplicate full chains. The final seeded sample is drawn after screening.
* The screen checks exact sequences and MMseqs2 hits with ≥30% identity and ≥80% coverage of both full chains against ProteinGym, CLEAN, DeepLoc and TAPE test chains. Short shared domains can remain. The internal splits can share homologues. Contributors to precomputed profiles cannot be screened individually.
* The holdout manifest is specific to exclusions. If preparing external evaluation tables with `benchmarks.py`, verify the identical holdout FASTA and shared source checksums. The scoring manifest includes additional files. Frozen contact probes in `evaluate.py` and external scoring are outside the two-arm training job.

## Checks

```bash
# With torch and pyarrow installed, this uses synthetic data and CPU only.
OMP_NUM_THREADS=2 python smoke_profiles.py
```

This checks profile matching, crops, missing labels, loss normalization, checkpoint recovery and evaluation. Its throughput trials are simulated. Real rates are stored in `runs/calibrate/trials.json` and `runs/plan.json` on the training machine.
