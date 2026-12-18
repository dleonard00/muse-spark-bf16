# `muse-spark-bf16` — Bare-Metal Unquantized BF16 Engine for Muse-Spark-Open-816B-A42B

A zero-dependency **Zig + Metal 4.1 (NAX) + 4-rail Thunderbolt 5 RDMA** inference server that runs the **unquantized 1.644 TB native BF16** `Muse-Spark-Open-816B-A42B` multimodal Mixture-of-Experts checkpoint (text + vision + audio + video) on **dual 512 GB Apple M5 Ultra Mac Studios (1 TB pooled unified memory)** — with **100% bitwise-exact BF16 numerical parity** (`7/7` exact greedy match across all modalities) and **zero weight quantization**.

---

## Headline Results (Dual 512 GB Apple M5 Ultra Mac Studios)

| Metric | Control Baseline (3-Tier BF16) | Optimized (`muse-spark-bf16` R2) | Speedup / Notes |
|---|---:|---:|---|
| **Decode (`c=1` median)** | 2.32 tok/s | **11.24 tok/s** | **4.84×** faster |
| **Decode (`c=1` peak)** | 2.32 tok/s | **14.46 tok/s** | **6.22×** faster |
| **Decode (`c=1` mean)** | 2.32 tok/s | **11.37 tok/s** | **4.90×** faster |
| **Prefill (median / peak)** | 46.69 tok/s | **91.93 / 98.76 tok/s** | **1.97×–2.12×** faster |
| **TTFT (median / best)** | ~19.5 s | **9.88 s / 9.19 s** | Sub-10 s TTFT |
| **Concurrent `c=4` aggregate** | — | **8.03 tok/s** (4/4 OK) | Full stability |
| **Tier-1 Expert Hit Rate** | ~71% | **97.09%** | Lossless Zip11 RAM + LFU + Lookahead |
| **DFlash2 Speculative Decoding** | Off | **3.42 tokens/step (63.5% accept)** | Adaptive-K (`k=7`, Q4_0 draft, exact BF16 verify) |
| **Peak Node Memory** | ≤440 GiB | **439.5 GiB RSS / 429.6 GiB wired** | Strictly within ≤440 GiB/node cap |
| **Quality & Modality Parity** | Reference BF16 | **7/7 exact greedy, 12/12 modalities PASS** | Text, reasoning, tools, image, audio, video, SSE |

---

## Target Hardware & Setup

- **Compute Nodes:** 2× Apple Mac Studio with **Apple M5 Ultra** (80-core Metal 4.1 + NAX GPU, **990.7 GB/s** unified memory bandwidth each, **512 GB unified memory** per node = 1 TB pooled).
- **Interconnect:** **4-rail Thunderbolt 5 RDMA** (`librdma`, up to ~37 GB/s aggregate RAM-to-RAM bandwidth, sub-15 µs AllReduce latency).
- **Storage:** Internal Apple NVMe SSDs (~6–7 GB/s sustained `F_NOCACHE` pread per node) for Tier-3 cold experts & Zip11 sidecar caches.
- **OS & Toolchain:** macOS 26.2+ / macOS 27+ with Xcode Command Line Tools (`xcrun metal -std=metal4.1`), Zig `0.14+` / `0.15+`, and `uv` (optional, for Python verification scripts).

---

## Intended Model Weights

This engine runs the official unquantized BF16 target model and DFlash2 speculative drafter:

| Role | Hugging Face Repository | Footprint |
|---|---|---|
| **Target Model (BF16)** | [`meta-models/Muse-Spark-open-816B-A42B`](https://huggingface.co/meta-models/Muse-Spark-open-816B-A42B) | 1.644 TB (65 shards, 2,000 tensors) |
| **Speculative Draft (DFlash2)** | [`meta-models/Muse-Spark-Open-DFlash2`](https://huggingface.co/meta-models/Muse-Spark-Open-DFlash2) | ~10.6 GB BF16 (quantized to Q4_0 on-the-fly at load for speed) |

Download both checkpoints onto **both** Mac Studios (or download once on Node 0 and transfer at 9+ GB/s over Thunderbolt RDMA with `tbcp`):

```bash
hf download meta-models/Muse-Spark-open-816B-A42B --local-dir "$HOME/models/Muse-Spark-Open-816B-A42B"
hf download meta-models/Muse-Spark-Open-DFlash2 --local-dir "$HOME/models/Muse-Spark-Open-DFlash2"
```

---

## What Changes Were Made & Metrics Optimized

Running a **1.644 TB unquantized BF16** model across **1.0 TB of pooled RAM** (with a strict `≤440 GiB/node` OS stability cap) is fundamentally a **memory-capacity + NVMe I/O + speculative verification** problem. Key architectural innovations:

1. **3-Tier GPU / RAM / NVMe Expert Banking (EP=2 + TP=2):**
   - Experts are partitioned across Rank 0 (`0..127`, 798.9 GiB) and Rank 1 (`128..255`, 798.9 GiB).
   - **Tier-1:** Wired Metal 4.1 `storageModeShared` 16 GiB slabs (`--tier1-gib 418`, `--safety-gib 11`) holding the hottest experts in unified RAM.
   - **Tier-2 Conveyor:** 14 zero-copy ring-buffer slots (`--conveyor-slots 14 --zero-copy-swap`) overlapped with GPU compute (`--overlap-moe`).
   - **Tier-3 NVMe:** 16 parallel `F_NOCACHE` pread threads (`--threads 16 --prio-io`) with LFU admission (`--lfu-admission`), KLD-calibrated warm startup profile (`--expert-profile`), and top-3 cross-layer router lookahead (`--lookahead-topk 3`).
2. **Lossless Bit-Exact BF16 Compression (`Zip11` & `Zip12`):**
   - **Zip11 Experts (`--zip11`):** Bit-exact exponent/mantissa compression exploiting BF16 exponent entropy (~31% RAM reduction with **zero bits lost**), lifting Tier-1 in-RAM expert hit rate from ~71% to **97.09%**.
   - **Zip11 Cold-Expert NVMe Sidecar (`--zip11-cache`):** Pre-compressed on-disk sidecar for the remaining ~2.9% cold experts, cutting SSD bytes read per miss by ~31%.
   - **Zip12 Dense (`--zip12-dense`) + Offload Embed (`--offload-embed`):** Frees additional unified RAM for Tier-1 expert residency.
3. **4-Rail Thunderbolt 5 RDMA:**
   - Auto-discovers all 4 active `rdma_en*` rails (`--dev0 auto --dev1 auto`) and stripes TP=2/EP=2 AllReduce collectives across all rails simultaneously.
4. **Lossless Adaptive-K DFlash2 Speculative Decoding (`--spec dflash2 --draft-q4`):**
   - Runs the 5-layer Qwen3 non-causal block-diffusion drafter in on-the-fly Q4_0 with adaptive verification width (`--draft-k 7 --adaptive-k --adaptive-slot-thresh 0.35 --adaptive-cum-thresh 0.25`) and grouped MoE verification (`--grouped-moe-verify`).
   - Target verification is 100% exact BF16 — guaranteeing **bitwise-identical greedy outputs** and exact Leviathan-Chen rejection sampling at `T > 0`.
5. **Double-Buffered Pipelined Prefill & Zero-Spill Metal 4.1 Kernels:**
   - Stream-through double-buffered prefill (`--chunk 512`) nearly doubled prefill throughput (`46.7 → 91.9–98.8 tok/s`) and cut TTFT below 10 s.
   - Zero-spill fused RMSNorm + residual add + parallel lookahead command buffers minimize per-token GPU latency.
6. **Full Native Multimodal Support:**
   - Native macOS `ImageIO` / `AVFoundation` / `AudioToolbox` / `CoreVideo` bridges (`native/media_macos.m`) + Metal 4.1 vision (50-layer ViT) & audio (4-stage ConvNet) encoders.

---

## How We Did It & Skills Used

This engine was built and hill-climbed systematically from first principles using disciplined roofline modeling, noise-controlled A/B benchmarking, and strict quality/memory gates:

- **[`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill):** Structured compute/bandwidth roofline analysis, controlled A/B experiment ledger (`ledger.jsonl`), memory-cap enforcement, and live E2E qualification.
- **[`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37)** ([Attention Heads](https://www.attentionheads.ai/move-37)): First-principles reframing that unlocked the non-obvious **bit-exact Zip11 BF16 expert compression + cold NVMe sidecar** breakthrough instead of accepting lossy quantization or 2.3 tok/s NVMe thrashing.
- **`tbcp`:** Native macOS Thunderbolt 5 RDMA transfer and link diagnostics (`tbcp doctor` / `tbcp bench`) for moving 1.6 TB checkpoints at 9+ GB/s and validating 4-rail RDMA health.

---

## Self-Contained Recreation Prompt

Want to verify everything from first principles or recreate this engine from scratch on your own dual Mac Studios? Paste this prompt into your coding agent:

```text
Build a bare-metal Zig + Metal 4.1 (NAX) + 4-rail macOS Thunderbolt 5 RDMA (`librdma`) inference server
for unquantized native BF16 `meta-models/Muse-Spark-open-816B-A42B` (1.644 TB across 65 safetensors shards,
62 layers, 256 experts top-8, hidden=8192, 128 Q heads / 16 KV heads, hybrid SWA-2048 + full NoPE attention,
plus 50-layer vision tower and 4-stage audio tower) on dual 512 GB Apple M5 Ultra Mac Studios (1 TB pooled RAM).

Hard constraints:
1. ZERO weight quantization on target weights — preserve exact BF16 numerical parity (7/7 exact greedy match vs reference).
2. Keep total wired GPU + RSS memory strictly <= 440 GiB per Mac Studio with 0 swap spikes.
3. Implement 3-tier GPU/RAM/NVMe expert banking (EP=2: 128 experts/node):
   - Tier-1: 16 GiB Metal 4.1 storageModeShared slabs with bit-exact lossless BF16 exponent/mantissa compression (Zip11 for experts, Zip12 for dense weights) to fit ~97% of hot expert accesses in RAM.
   - Tier-2: Zero-copy 14-slot NVMe conveyor overlapped with Metal compute + top-3 cross-layer router lookahead + LFU admission.
   - Tier-3: 16-thread F_NOCACHE pread streaming from a pre-built Zip11 cold-expert NVMe sidecar.
4. Implement lossless DFlash2 speculative decoding (`meta-models/Muse-Spark-Open-DFlash2`, Q4_0 draft weights,
   adaptive K<=7 verification width, grouped MoE verification, exact greedy + Leviathan-Chen T>0 rejection sampling).
5. Expose a zero-dependency OpenAI-compatible HTTP/1.1 + SSE server (`/v1/chat/completions`, `/v1/responses`, `/health`)
   with native macOS ImageIO/AVFoundation image/audio/video decoding.
6. Hill-climb systematically with roofline calculations, noise-controlled A/B experiments, and a full ledger until
   decode >= 11 tok/s median (>= 14 tok/s peak), prefill >= 90 tok/s, TTFT < 10 s, and 12/12 modality checks pass.
```

---

## Fresh-Start Thunderbolt 5 RDMA Setup

Before launching a dual-Mac cluster, both Mac Studios need native macOS RDMA enabled (`rdma_ctl enable` in Recovery), up to 4 certified TB5 cables connected point-to-point, a static Thunderbolt Bridge subnet (`192.168.0.1` / `192.168.0.2`), and passwordless SSH (`mac-rank1`).

See the complete step-by-step guide in **[`docs/TB5_RDMA_SETUP.md`](docs/TB5_RDMA_SETUP.md)**.

---

## Build, CLI Flags, Environment Variables & Usage

### 1. Build & Verify Cluster Topology

```bash
# Build ReleaseFast binary + Metal 4.1 shader library
./muse-spark-bf16-ctl build

# Inspect 4-rail TB5 RDMA devices, unified memory, and model shards
PEER_HOST=mac-rank1 ./muse-spark-bf16-ctl cluster --model "$HOME/models/Muse-Spark-Open-816B-A42B"
```

### 2. Optional: Build Zip11 Cold-Expert NVMe Sidecar (Recommended)

Pre-compressing the cold experts once onto each node's NVMe SSD cuts per-miss I/O by ~31%:

```bash
./zig-out/bin/muse-spark-bf16 build-zip11-cache \
  --rank 0 \
  --model "$HOME/models/Muse-Spark-Open-816B-A42B" \
  --expert-profile results/kld_expert_profile.bin \
  --tier1-gib 418 \
  --out cache/zip11_cold_rank0.bin
```

### 3. Launch the Dual-Mac Server

```bash
PEER_HOST=mac-rank1 \
PEER_ROOT='$HOME/muse-spark-bf16' \
./muse-spark-bf16-ctl start \
  --model "$HOME/models/Muse-Spark-Open-816B-A42B" \
  --draft-dir "$HOME/models/Muse-Spark-Open-DFlash2" \
  --port 8196 \
  --ctx 131072 \
  --chunk 512 \
  --threads 16 \
  --conveyor-slots 14 \
  --safety-gib 11 \
  --tier1-gib 418 \
  --zero-copy-swap \
  --lfu-admission \
  --prio-io \
  --overlap-moe \
  --grouped-moe-verify \
  --zip11 \
  --zip12-dense \
  --offload-embed \
  --spec dflash2 \
  --draft-q4 \
  --draft-k 7 \
  --adaptive-k \
  --adaptive-slot-thresh 0.35 \
  --adaptive-cum-thresh 0.25 \
  --lookahead-topk 3 \
  --zip11-cache cache/zip11_cold_rank0.bin
```

*(You can also use `./start.sh`, which forwards directly to `./muse-spark-bf16-ctl`.)*

### Environment Variables & Key CLI Flags

| Variable / Flag | Default | Description |
|---|---|---|
| `PEER_HOST` / `--peer-host` | `mac-rank1` | SSH host alias for Rank 1 Mac Studio |
| `PEER_ROOT` / `--peer-root` | `$HOME/muse-spark-bf16` | Remote install directory on Rank 1 |
| `MODEL_DIR` / `--model` | `models/Muse-Spark-Open-816B-A42B` | Target BF16 model directory on Rank 0 |
| `PEER_MODEL_DIR` / `--peer-model` | *(same as `--model`)* | Target BF16 model directory on Rank 1 |
| `DRAFT_DIR` / `--draft-dir` | `models/Muse-Spark-Open-DFlash2` | DFlash2 draft model directory on Rank 0 |
| `PEER_DRAFT_DIR` / `--peer-draft-dir` | *(same as `--draft-dir`)* | DFlash2 draft model directory on Rank 1 |
| `ZIP11_CACHE_R0` / `--zip11-cache` | *(unset)* | Zip11 cold-expert NVMe sidecar path on Rank 0 |
| `ZIP11_CACHE_R1` / `--zip11-cache-r1` | `$PEER_ROOT/cache/zip11_cold_rank1.bin` | Zip11 cold-expert NVMe sidecar path on Rank 1 |
| `PORT` / `--port` | `8196` | HTTP server port |
| `RDMA_PORT` / `--rdma-port` | `52670` | TCP bootstrap port for RDMA QP exchange |
| `RANK0_IP` | *(auto-detected)* | Override Rank 0 IPv4 for Rank 1 RDMA handshake |
| `RDMA_DEV0` / `RDMA_DEV1` | `auto` | Explicit RDMA devices (e.g. `rdma_en2,rdma_en3`) or `auto` |
| `SKIP_CONFLICT_CHECK` | `0` | Set to `1` when an external orchestrator manages GPU exclusivity |

### 4. API Usage Examples

**Health check:**
```bash
curl -s http://127.0.0.1:8196/health | jq .
```

**OpenAI `/v1/chat/completions` (streaming):**
```bash
curl -sN http://127.0.0.1:8196/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Muse-Spark-Open-816B-A42B",
    "messages": [{"role": "user", "content": "Explain how 4-rail TB5 RDMA scales MoE AllReduce."}],
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": true
  }'
```

**OpenAI `/v1/responses`:**
```bash
curl -s http://127.0.0.1:8196/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Muse-Spark-Open-816B-A42B",
    "input": "Compute 17 * 23 and show your work."
  }' | jq .
```

**Stop cleanly:**
```bash
PEER_HOST=mac-rank1 ./muse-spark-bf16-ctl stop
```

---

## License

MIT License — see [`LICENSE`](LICENSE). Model weights remain subject to their respective upstream licenses.
