# `muse-spark-bf16` — Bare-Metal Unquantized BF16 Engine for Muse-Spark-Open-816B-A42B

A zero-dependency **Zig + Metal 4.1 (NAX) + 4-rail Thunderbolt 5 RDMA** inference server that runs the **unquantized 1.644 TB native BF16** `Muse-Spark-Open-816B-A42B` multimodal Mixture-of-Experts checkpoint (text + vision + audio + video) on **dual 512 GB Apple M5 Ultra Mac Studios (1 TB pooled unified memory)** — with **100% bitwise-exact BF16 numerical parity**, **zero weight quantization**, **Zero-Xcode runtime Metal 4.1 compilation**, and full **OpenAI + Anthropic `/v1/messages` API compatibility**.

---

## Headline Results (Dual 512 GB Apple M5 Ultra Mac Studios)

| Metric | Control Baseline (3-Tier BF16) | R2 (`exp34`) | R3 (`dc7e758`) | **R4 Winner (Current)** | Speedup / Notes |
|---|---:|---:|---:|---:|---|
| **16K Cold Prefill (`17.3K` tok)** | ~46.7 tok/s | ~98.8 tok/s | 233.6 tok/s | **386.4–401.4 tok/s (`43.1 s`)** | **`+71.8%`** vs R3 (**`4.06×`** R2, **`8.60×`** Ctrl 0!) |
| **16K Warm Prefill (`16.6K` tok)** | — | — | 530 ms | **776 ms (`21,433 tok/s`)** | Sub-second 16K prefix resume |
| **4K Cold Prefill (`4.3K` tok)** | ~46.7 tok/s | 141.5 tok/s | 190.3 tok/s (`22.5 s`) | **270.4 tok/s (`15.85 s`)** | **`+42.1%`** vs R3 (**`2.94×`** R2, **`5.79×`** Ctrl 0!) |
| **4K Warm Prefill** | — | — | 631 ms | **603.7 ms (`7,098 tok/s`)** | Sub-second 4K prefix resume |
| **1K Cold Prefill (med / peak)** | 46.69 tok/s | 91.9 / 98.8 tok/s | 104.2 / 114.9 tok/s | **106.8–117.8 / 119.8 tok/s** | **`2.56×`** vs Ctrl 0; `8.50 s` TTFT (`bench_ab`) |
| **Decode (`c=1` `bench_ab` med / mean / peak)** | 2.32 tok/s | 11.24 / 11.37 / 14.46 tok/s | 11.43 / 12.41 / 20.08 tok/s | **10.50 / 10.85 / 16.09 tok/s** | **4.52×–6.93×** vs Ctrl 0 (`3.89–3.93` acc_len) |
| **Decode (`c=1, T=0.6` med / peak)** | — | — | 10.33 / 14.86 tok/s | **10.12 / 11.76 tok/s** | Exact SpecInfer multi-child LC tree |
| **Thinking (`reasoning_effort=high`)** | — | — | 11.45 tok/s | **11.38 tok/s** | TTFT `6.85 s` |
| **File-Edit / Code-Repeat Decode** | — | 8.51 tok/s | 8.58–9.72 tok/s | **9.44 tok/s (`+10.0%` vs R3 ctrl)** | Tile-0 `cap_k=6` (`B≤7`) prompt-lookup (`83.3%` accept) |
| **Concurrent `c=4` Aggregate** | — | 8.03 tok/s | 8.74 tok/s | **8.27 tok/s (4/4 OK)** | `9.18–13.33 tok/s` per stream |
| **16K Needle-in-a-Haystack (`17.3K`)** | — | — | 3/3 PASS (`233 tok/s`) | **3/3 PASS (`394.6–401.4 tok/s`)** | Start / middle / end exact recall |
| **Multimodal E2E (Image / Audio / Video)** | — | 68.1 s / 46.5 s / 92.0 s | 38.6 s / 43.4 s / 76.1 s | **38.1 s / 55.1 s / 52.3 s (`1.76×` video!)** | 10K-tok video E2E cut **`-23.8 s`** vs R3! |
| **API Surface & Tool Calling** | Chat only | Chat + Responses | Chat + Responses | **15/15 PASS (+ `/v1/completions` + Anthropic `/v1/messages`)** | NS + SSE + `thinking` + `tool_use` + vision |
| **Zero-Xcode Runtime Metal 4.1 (`tops`)** | Requires Xcode | Requires Xcode | Requires Xcode | **PASS (7 shader libs compiled on-device)** | `931.6 GB/s` Zip12 on CommandLineTools-only Mac |
| **Peak Node Memory & Stability** | ≤440 GiB | 439.5 GiB RSS | 417.7 / 417.5 GiB RSS | **420.1 / 420.4 GiB RSS, 433.2 GiB wired** | **`0.00 MB`** swap growth & **`0`** IOGPU errors on both Macs |
| **Quality Parity** | Reference BF16 | 100% lossless BF16 | 100% lossless BF16 | **100% lossless BF16 (61/61 unit tests, 3/3 16K Needle, 15/15 API+multimodal, 4/4 greedy parity)** | Zero target weight or KV quantization |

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
5. **Move 37 R4 Prefill Engine (`401.4 tok/s` 16K / `270.4 tok/s` 4K True BF16!):**
   - **8-SG `BM=128` Parallel-Unpack Zip11 MoE Gate+Up & `BM=128, BK=64` 4-Lane Zip11 Down (`kernels_moe.metal`):** Splits Gate (threads `0..127`) and Up (`128..255`) decompression in parallel (`4×` weight reuse + `2×` unpack throughput), and doubles `BK` to `64` with 4-lane coalesced Zip11 unpack on Down.
   - **Direct-KV `BQ=64, BK=64` 8-SG `FlashPrefill v4` (`kernels_attention.metal`):** Reads K/V directly from device memory via Metal 4.1 NAX cooperative tensors with zero threadgroup `smKV` staging copies (`B ≥ 256`).
   - **12-KiB 8-SG `BM=128, BN=64, BK=32` Zip12 Dense GEMM (`kernels_bf16.metal`):** Doubles threadgroup occupancy vs 24-KiB `BK=64` tiles (`+18.6%` on `M=512` `qkvg_proj`, `+48.8%` vs R2), plus hoisted `base_sh` decoding (`931.6 GB/s` on M5 Ultra).
   - **Single-Pass Super-Chunk Cold-Expert Amortization (`G_CAP = 18432`):** Covers all prompts up to 18K tokens (including 17.3K Needle and 10K-token Video) in **one single NVMe expert streaming pass per layer**, propelling 4K cold prefill to **`270.4 tok/s` (`+42.1%` vs R3)**, 16K cold prefill to **`386.4–401.4 tok/s` (`+71.8%` vs R3, `4.06×` R2, `8.60×` Ctrl 0!)**, and 10K-token Video E2E from `76.1 s → 52.3 s`.
6. **Move 37 R4 Dual-Mac RDMA, DVFS Keepalive & Zero-Xcode Runtime Metal 4.1:**
   - **`3 MiB/rail` (`12 MiB` 1-WQE/rail) Zero-Copy Prefill RDMA + 8-Thread F32 Ping-Pong + Dual-Size Zero-Barrier Ping-Pong Streamed RDMA (`native/rdma_transport.c`):** Eliminates `124 → 1` target and `10 → 1` draft RDMA barriers per decode/verify cycle using dual offsets (`0` and `6 MiB`) inside the existing 12 MiB MR (`0` extra MRs, `0` extra RAM).
   - **`NSActivityLatencyCritical` + `QOS_CLASS_USER_INTERACTIVE` + Rank-1 `warm_gpu` Keepalive (`native/metal_bridge.mm`, `src/engine.zig`):** Prevents macOS SSH background-session AGX GPU DVFS downclocking on Rank 1 and pre-warms Layer-0 SLC at request arrival.
   - **Zero-Xcode Runtime Metal 4.1 Compiler (`MUSE_RUNTIME_METAL=1` or missing `.metallib`):** Compiles all 7 `.metal` shader files on-device directly via `newLibraryWithSource:` (Metal 4.1), verified on CommandLineTools-only macOS nodes with zero Xcode install required.
   - **Tile-0 Prompt-Lookup Cap (`cap_k = 6`, `B ≤ 7`) + Pointer-Out `DraftTree`:** Keeps prompt-lookup verification inside a single 8-row `gemv_zip12` tile (`1×` dense DRAM reads, `83.3%` lookup acceptance) and eliminates a Zig 0.17.1/LLVM21 `u3` range-mask wrap bug when `1 + 7 = 8`.
7. **Full OpenAI + Anthropic `/v1/messages` + Native Multimodal Support:**
   - Native macOS `ImageIO` / `AVFoundation` / `AudioToolbox` / `CoreVideo` bridges (`native/media_macos.m`) + Metal 4.1 vision (50-layer ViT) & audio (4-stage ConvNet) encoders.
   - Complete zero-dependency HTTP/1.1 + SSE API coverage: `/v1/chat/completions` (NS+SSE+tools+multimodal), **`/v1/completions` (NS+SSE)**, `/v1/responses` (NS+SSE), and **Anthropic `/v1/messages` (NS+SSE+`thinking`+`tool_use`+vision+`x-api-key`)**.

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
  --spec-tree \
  --tree-max-nodes 8 \
  --tree-cum-thresh 0.40 \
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
| `MUSE_RUNTIME_METAL` | `0` | Set to `1` to force Zero-Xcode runtime Metal 4.1 `.metal` compilation (also activates automatically if `.metallib` is absent) |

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

**Anthropic `/v1/messages` (streaming + thinking + tool_use):**
```bash
curl -sN http://127.0.0.1:8196/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: optional" \
  -d '{
    "model": "Muse-Spark-Open-816B-A42B",
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": true,
    "messages": [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}]
  }'
```

**OpenAI `/v1/completions` (legacy text completion):**
```bash
curl -s http://127.0.0.1:8196/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Muse-Spark-Open-816B-A42B","prompt":"The capital of France is","max_tokens":24,"temperature":0.0}' | jq .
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
- **Direct-KV NAX FlashPrefill, Dual-Mac Zero-Barrier Ping-Pong TB5 RDMA & Rank-1 AGX DVFS Keepalive:** Adapted from our sibling Apple Silicon Metal 4.1 engines (`muse-spark-metal-fp8`, `glm53-8bit-metal`, `mimo-pro-metal`, and `ergo-metal`) and Apple's Metal 4.1 `mpp::tensor_ops` NAX programming model, plus community FlashAttention-2/3 direct-tile insights (Tri Dao, [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)).
- **Optimization Methodology & Tooling:**
  - [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) — roofline modeling, noise-controlled A/B ledger discipline, and strict quality/memory gates.
  - [`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)) — first-principles reframing behind lossless Zip11/Zip12 compression, Dominance-Guaranteed `B ≤ 8` tree verification, and single-pass `G_CAP = 18432` Super-Chunk + `BM=128` parallel-unpack prefill.

---

## License

MIT License — see [`LICENSE`](LICENSE). Model weights remain subject to their respective upstream licenses.
