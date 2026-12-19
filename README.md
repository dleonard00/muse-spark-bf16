# `muse-spark-bf16` — Bare-Metal Unquantized BF16 Engine for Muse-Spark-Open-816B-A42B

A zero-dependency **Zig + Metal 4.1 (NAX) + 4-rail Thunderbolt 5 RDMA** inference server that runs the **unquantized 1.644 TB native BF16** `Muse-Spark-Open-816B-A42B` multimodal Mixture-of-Experts checkpoint (text + vision + audio + video) on **dual 512 GB Apple M5 Ultra Mac Studios (1 TB pooled unified memory)** — with **100% bitwise-exact BF16 numerical parity** (`7/7` exact greedy match across all modalities) and **zero weight quantization**.

---

## Headline Results (Dual 512 GB Apple M5 Ultra Mac Studios)

| Metric | Control Baseline (3-Tier BF16) | R2 (`exp34`) | **R3 Winner (Current)** | Speedup / Notes |
|---|---:|---:|---:|---|
| **Decode (`c=1` median, `bench_ab`)** | 2.32 tok/s | 11.24 tok/s | **11.43 tok/s** | **4.92×** vs Control (`+1.6%` vs R2) |
| **Decode (`c=1` mean, `bench_ab`)** | 2.32 tok/s | 11.37 tok/s | **12.41 tok/s** | **5.34×** vs Control (`+9.2%` vs R2) |
| **Decode (`c=1` peak, `bench_ab`)** | 2.32 tok/s | 14.46 tok/s | **20.08 tok/s** | **8.64×** vs Control (`+38.9%` vs R2) |
| **Decode (`c=1, T=0.6` med / peak)** | — | — | **10.33 / 14.86 tok/s** | Exact SpecInfer multi-child LC tree |
| **Thinking (`reasoning_effort=high`)** | — | — | **11.45 tok/s** | TTFT 6.54 s |
| **File-Edit / Code-Repeat Decode** | — | 8.51 tok/s | **9.72–10.20 tok/s** | **`+14.2%–19.9%`** decode, **`-15%`** TTFT |
| **1K Cold Prefill (median / peak)** | 46.69 tok/s | 91.93 / 98.76 tok/s | **104.21 / 109.18 tok/s** | **2.23×–2.34×** vs Control (`+13.4%` vs R2) |
| **1K TTFT (median / best)** | ~19.5 s | 9.88 s / 9.19 s | **8.71 s / 8.32 s** | **`-1.17 s`** vs R2 |
| **4K Cold / Warm Prefill** | ~47 tok/s | 141.49 tok/s (`22.14 s`) | **183.18 tok/s (`17.10 s`)** / **444–489 ms** | **`+29.5%`** cold; **6.4–7.1K tok/s** warm |
| **16K Cold / Warm Prefill (`12K–17K`)** | ~47 tok/s | ~99 tok/s | **213.0–233.6 tok/s** / **530 ms** | **2.37×** vs R2 (**5.0×** Ctrl 0); **22.7K tok/s** warm |
| **Concurrent `c=4` Aggregate** | — | 8.03 tok/s (4/4 OK) | **8.74 tok/s (4/4 OK)** | **`+8.8%`** vs R2 (up to `14.74 tok/s` per stream) |
| **16K Needle-in-a-Haystack (`17.3K`)** | — | — | **3/3 PASS** (start/mid/end) | `232.2 / 233.6 / 233.2 tok/s` cold prefill |
| **Multimodal E2E (Image / Audio / Video)** | — | 68.1 s / 46.5 s / 92.0 s | **38.6 s (`1.76×`) / 43.4 s / 76.1 s (`1.21×`)** | All modalities + tools PASS |
| **Speculative Acceptance (`DFlash2` + Tree + Lookup)** | Off | 3.42 tok/step | **3.79–3.88 tok/step** | Dominance-guaranteed `B≤8` tree + 6/8-gram lookup |
| **Peak Node Memory & Stability** | ≤440 GiB | 439.5 GiB RSS / 429.6 GiB wired | **417.7 / 417.5 GiB RSS, 429.5 GiB wired** | **`0.00 MB`** swap growth & **`0`** IOGPU errors on both Macs |
| **Quality Parity** | Reference BF16 | 100% lossless BF16 | **100% lossless BF16 (4/4 exact greedy text + 60/60 unit tests)** | Zero target weight or KV quantization |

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
4. **Lossless DFlash2 + Dominance-Guaranteed Multi-Branch Tree + Prompt-Lookup Speculative Decoding (`--spec dflash2 --draft-q4 --spec-tree --tree-nodes 8 --tree-thresh 0.24 --prompt-lookup`):**
   - Runs the 5-layer Qwen3 non-causal block-diffusion drafter in on-the-fly Q4_0 with adaptive spine width (`--draft-k 7 --adaptive-k --adaptive-slot-thresh 0.35 --adaptive-cum-thresh 0.25`) and grouped MoE verification (`--grouped-moe-verify`).
   - **Move 37 Zero-Extra-GPU-Pass Multi-Branch Tree (`--spec-tree --tree-nodes 8 --tree-thresh 0.24`):** Uses spare slots inside the `B ≤ 8` verification batch to attach up to 2 high-probability side-branch alternatives without increasing MoE/NVMe miss fan-out, backed by custom tree-masked Metal 4.1 SWA+RoPE / Full+NoPE attention kernels and single-dispatch 2D multi-layer KV + tap compaction (`kv_compact_tree_path` / `tap_compact_tree_path`).
   - **High-Precision 6/8-Gram Prompt-Lookup Hybrid (`--prompt-lookup`):** Zero-overhead n-gram matcher (6-gram in prompt / 8-gram in history, up to 14 draft tokens) that fires ahead of DFlash2 on verbatim code/file edits (`+14–20%` on file edits, `20.08 tok/s` peak on code generation).
   - Target verification is 100% exact BF16 — guaranteeing bitwise-identical greedy outputs and exact SpecInfer multi-child Leviathan-Chen residual rejection sampling at `T > 0`.
5. **Super-Chunk Cold-Expert Amortization (`G_CAP = 8192`) + Coalesced `BM=64, BK=32` NAX Zip12 GEMM:**
   - Amortizes cold NVMe expert loads across up to 8,192 tokens per layer with LBA-sorted miss waves and double-buffered warm-GPU / cold-NVMe overlap, lifting 4K cold prefill by `+29.5%` (`141.5 → 183.2 tok/s`) and 16K cold prefill to **`213.0–233.6 tok/s`** (`2.37×` vs R2, `5.0×` vs Control 0) with **sub-0.55 s warm prefix resume**.
   - Coalesced `BM=64, BK=32` `gemm_zip12_nax` speeds up dense prefill projections by `+25%` (`1K` prefill `91.9 → 104.2–109.2 tok/s`, TTFT `9.88 s → 8.32–8.71 s`).
   - Stale priority-queue cancellation in `TierBank.prefetchLayer` + priority-ordered Top-1-first lookahead prevents mispredicted past-layer stripes from occupying NVMe threads.
6. **Full Native Multimodal Support:**
   - Native macOS `ImageIO` / `AVFoundation` / `AudioToolbox` / `CoreVideo` bridges (`native/media_macos.m`) + Metal 4.1 vision (50-layer ViT) & audio (4-stage ConvNet) encoders — accelerating 4K-token image understanding (`1.76×`) and 10K-token video understanding (`1.21×`) via Super-Chunk prefill.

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
  --tier1-gib 417 \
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
  --spec-tree \
  --tree-nodes 8 \
  --tree-thresh 0.24 \
  --prompt-lookup \
  --expert-profile results/kld_expert_profile.bin \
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

## Acknowledgements & Credits

This project builds on and was informed by outstanding open research and community engineering:

- **Meta AI — Muse-Spark-Open-816B-A42B & DFlash2:** Open-weight 816B-A42B multimodal MoE checkpoint and 5-layer block-diffusion speculative drafter ([`meta-models/Muse-Spark-open-816B-A42B`](https://huggingface.co/meta-models/Muse-Spark-open-816B-A42B), [`meta-models/Muse-Spark-Open-DFlash2`](https://huggingface.co/meta-models/Muse-Spark-Open-DFlash2)).
- **Speculative Decoding & Multi-Branch Tree Verification:**
  - Leviathan, Kalman & Matias (2023), *Fast Inference from Transformers via Speculative Decoding* ([arXiv:2211.17192](https://arxiv.org/abs/2211.17192)) — exact lossless rejection sampling.
  - Miao et al. (2023), *SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference and Verification* ([arXiv:2305.09781](https://arxiv.org/abs/2305.09781)) — exact multi-child residual tree verification at `T > 0`.
  - Chen et al. (2024), *Sequoia: Scalable, Robust, and Hardware-aware Speculative Decoding* ([arXiv:2402.12374](https://arxiv.org/abs/2402.12374)) — hardware-cost-aware speculative tree depth and branching under fixed verification budgets.
- **Prompt Lookup Decoding:** Apoorv Saxena ([`apoorvumang/prompt-lookup-decoding`](https://github.com/apoorvumang/prompt-lookup-decoding)) — zero-parameter n-gram prompt/history speculative drafting for verbatim code and document edits.
- **3-Tier NVMe MoE Streaming & Cache Policy Insights:** Community NVMe streaming & scan-resistant LFU admission studies including [`beamivalice/sushi`](https://github.com/beamivalice/sushi) (evaluated scan-resistant doorkeeper LFU and LBA-ordered `F_NOCACHE` pread waves; empirically validated that LBA-sorted Super-Chunk waves + baseline aged LFU admission beat both unguarded LRU and over-restrictive 2-hit doorkeepers on 816B-A42B).
- **Optimization Methodology & Tooling:**
  - [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) — roofline modeling, noise-controlled A/B ledger discipline, and strict quality/memory gates.
  - [`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)) — first-principles reframing behind lossless Zip11/Zip12 compression and Dominance-Guaranteed `B ≤ 8` tree verification.

---

## License

MIT License — see [`LICENSE`](LICENSE). Model weights remain subject to their respective upstream licenses.
