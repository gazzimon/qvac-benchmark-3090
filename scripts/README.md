# Measure again

You need Linux, Docker with the NVIDIA runtime, a card with 24 GB, and roughly 140 GB of disk for all the search models.
Run everything from the root of the repository.

**1. Search**

```
pip install -r scripts/requirements.txt
export GPU=0 FABRIC_SRC=~/qvac-fabric GGUF_DIR=~/gguf HF_DIR=~/hf FABRIC_BIN=~/qvac-fabric/build-cuda/bin
scripts/search/build-fabric.sh "$FABRIC_SRC"          # 35 minutes with 2 cores
scripts/search/get-models.sh
docker build -t bench-sglang -f scripts/search/sglang.Dockerfile .
scripts/gpu-sampler.sh runs/gpu-samples.csv &         # VRAM and power
scripts/search/run.sh '^embed-fabric'                 # one group; without an argument, everything
```

**2. Speech** (also needs Node 22 or later)

```
export FABRIC_B9257=~/fabric-b9257
scripts/speech/get-models.sh
docker build -t bench-vllm-audio - < scripts/speech/vllm-audio.Dockerfile
docker build -t bench-whisper scripts/speech/whisper
(cd scripts/speech && npm install)
python3 scripts/speech/prepare_clips.py               # downloads FLEURS, 582 MB
scripts/speech/run.sh '^fabvox-q8-t0$'
```

`DRY=1` before either `run.sh` prints the plan without running it.

**3. Compare**

```
python3 scripts/reduce.py runs my-results
python3 scripts/compare.py --root my-results --out my-results
```

## Good to know

- These are cleaned-up versions of the scripts we ran. After the cleanup we repeated one embedding model, one reranker
  and 6 phrases in each of four speech configurations: same quality and texts, and almost the same speed. We have not
  rebuilt the images, downloaded the models again or repeated the rest with them.
- `sglang.Dockerfile` is new and untested. We measured SGLang on another base image, named in that file.
- For the 0.6B models and bge, we measured quality and single-request latency with both servers loaded.
  `search/run.sh` loads one at a time, so the VRAM of those rows will be lower.
- Our speech client and gateway ran on a second computer on the local network, through an SSH tunnel. Latencies
  include that network.
- We paused between measurements to let the CPU cool. These scripts do not.
- `results/` has the rank and the top 100 of each question instead of the embedding vectors, which take 778 MB.
