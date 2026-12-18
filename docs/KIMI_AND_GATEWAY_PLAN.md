# Phase 2 (`Kimi-K3.1-Pro`) & Phase 3 (`gateway`) Architectural Plan

**Prepared:** 2026-12-06  
**Scope:** Read-only readiness audit + concrete implementation plan for adding native `Kimi-K3.1-Pro` support to `muse_spark_bf16` (Phase 2) and integrating both `Muse-Spark-Open-816B-A42B` and `Kimi-K3.1-Pro` into `gateway` (Phase 3).

---

## 1. `Kimi-K3.1-Pro` Download & Cluster Sync Verification

**Verdict: 100% COMPLETE & BYTE-IDENTICAL ON BOTH MAC STUDIOS — READY FOR PHASE 2.**

| Check | `bottom` (Rank 0) | `mac-rank1` (Rank 1) |
|---|---|---|
| **Local Path** | `$HOME/models/Kimi-K3.1-Pro` (also `$HOME/models/Kimi-K3.1-Pro`) | `$HOME/models/Kimi-K3.1-Pro` (also `$HOME/models/Kimi-K3.1-Pro`) |
| **Safetensors Shards** | **96 / 96** (`model-00001-of-000096.safetensors` .. `model-00096-of-000096.safetensors`) | **96 / 96** (exact 1:1 match) |
| **Non-Shard Files** | **15 / 15** (`config.json`, `configuration_kimi_k3.py`, `encoding_k3.py`, `generation_config.json`, `kimi_k3_processor.py`, `kimi_k3_vision_processing.py`, `media_utils.py`, `model.safetensors.index.json`, `preprocessor_config.json`, `tiktoken.model`, `tokenization_kimi.py`, `tokenizer_config.json`, `README.md`, `LICENSE`, `.gitattributes`) | **15 / 15** (exact byte-size match across all 111 top-level files; `0` missing, `0` extra, `0` mismatched) |
| **Active Downloaders / Partials** | None (0 `.incomplete`/`.part`/`.lock`/`.tbpart` files; no active `hf`/`rsync`/`curl`/`aria2` processes) | None (0 partial/lock files; `rsync` finished cleanly) |
| **Safetensors Disk Bytes** | `1,561,293,160,568` B (`1,454.068 GiB` / `1,561.293 GB`) | `1,561,293,160,568` B (`1,454.068 GiB`) |
| **Exact Tensor Bytes (`metadata.total_size`)** | `1,561,217,377,280` B (`1,453.997 GiB`, `497,340` tensors; `+75,783,288` B JSON headers) | Identical |

### Exact Tensor & Dtype Reconciliation (`0`-Byte Residual)

Verified directly from `model.safetensors.index.json` and safetensors JSON headers:

| Component | Dtype | Tensor Count | Exact Bytes | GiB | Notes |
|---|---|---:|---:|---:|---|
| **Routed MoE Experts** (92L × 896 experts × 6 tensors) | `U8` (MXFP4 E2M1 packed + E8M0 scale) | 494,592 | `1,446,456,066,048` | `1,347.117` | `17,547,264` B (`16.734375 MiB`) per expert; **896/896 experts contiguous with 0-byte gaps** inside each layer shard! |
| **KDA Linear Attention** (69 layers) | `BF16` | 552 | `61,214,097,408` | `57.010` | `q,k,v,g,o_proj` (`12288×7168`), `b_proj` (`96×7168`), `f_a_proj` (`128×7168`), `f_b_proj` (`12288×128`) |
| **KDA Linear Attention** (69 layers) | `F32` | 414 | `44,160,000` | `0.041` | `A_log` (`128`), `dt_bias` (`12288`), `o_norm` (`128`), `{q,k,v}_conv1d` (`[12288,1,4]`) |
| **Gated DSA MLA Attention** (24 layers) | `BF16` | 312 | `11,502,465,024` | `10.713` | `q_a/q_b`, `kv_a/kv_b`, `g_proj`, `o_proj`, `indexer.{wk,k_norm,wq_b,weights_proj}` |
| **MoE Shared Experts** (92 layers, 2 shared) | `BF16` | 276 | `24,310,185,984` | `22.641` | `{gate,up,down}_proj` (`6144×7168`) |
| **Latent MoE Projections + Norm** (92 layers) | `BF16` | 276 | `9,454,620,672` | `8.805` | `routed_expert_down_proj` (`3584×7168`), `routed_expert_norm` (`3584`), `routed_expert_up_proj` (`7168×3584`) |
| **MoE Router Gate** (92 layers) | `BF16` + `F32` bias | 184 | `1,182,074,880` | `1.101` | `gate.weight` (`[896,7168]` BF16) + `e_score_correction_bias` (`[896]` F32) |
| **Layer 0 Dense MLP** (1 layer) | `BF16` | 3 | `1,453,326,336` | `1.354` | `{gate,up,down}_proj` (`33792×7168`) |
| **Layer Norms & AttnRes** (93 layers) | `BF16` | 558 | `7,999,488` | `0.007` | `input_ln`, `post_attn_ln`, `{self_attention,mlp}_res_{norm,proj}` |
| **Global LM (`embed_tokens`, `lm_head`, norms)** | `BF16` | 5 | `4,697,663,488` | `4.375` | `vocab=163,840`, untied `embed_tokens` + `lm_head` (`2.1875 GiB` each) + `output_attn_res_{norm,proj}` + `norm` |
| **Vision Tower (`MoonViT-V2`, 27 blocks)** | `BF16` | 165 | `802,428,928` | `0.747` | `patch_embed.{proj,pos_emb}`, 27 blocks (`wqkv,wo,norm0,norm1,fc0,fc1`), `final_layernorm` |
| **Multimodal Projector (`patchmergerv2`)** | `BF16` | 3 | `92,289,024` | `0.086` | `proj.0` (`4096×4096`), `proj.2` (`7168×4096`), `post_norm` (`7168`) |
| **TOTAL** | `BF16` + `F32` + `U8` | **497,340** | **`1,561,217,377,280`** | **`1,453.997`** | **Exact diff vs `metadata.total_size`: `0` bytes** |

**Shard Organization:** One layer per shard!
- Shard `00001`: Layer `0` (KDA + Dense MLP, `2.18 GiB`)
- Shards `00002..00093`: Layers `1..92` (`15.82 GiB` per KDA+MoE layer, `15.44 GiB` per DSA+MoE layer)
- Shard `00094`: `embed_tokens`, `lm_head`, `norm`, `output_attn_res_{norm,proj}` (`4.38 GiB`)
- Shard `00095`: `mm_projector` (`88.0 MiB`)
- Shard `00096`: `vision_tower` (`765.3 MiB`)

**Disk Constraint:** Both Macs are at ~98% disk (`~154 GiB` free on `bottom`, `~189 GiB` free on `tops`). Because all 896 experts per layer are **100% contiguous** in their safetensors shards, `muse_spark_bf16` MUST read raw shards in place via `F_NOCACHE` `pread` — **zero weight repacking or copying**.

---

## 2. `Kimi-K3.1-Pro` Architecture & Modalities Contract

### 2.1 Language Backbone (`KimiLinearForCausalLM`, 2.8T total / 104B active, 1M context)

- **Core dimensions:** `num_hidden_layers = 93`, `hidden_size = 7168`, `vocab_size = 163,840`, `max_position_embeddings = 1,048,576`, `rms_norm_eps = 1e-5`, `num_nextn_predict_layers = 0` (no MTP heads in checkpoint).
- **Hybrid Attention Schedule (69 KDA + 24 Gated DSA; `is_kda_layer(l)` checks `(l + 1) in kda_layers`):**
  - **69 KDA (Kimi Delta Attention) layers (0-indexed):** `0,1,2, 4,5,6, 8,9,10, ..., 88,89,90` (every 3 of 4 layers).
    - `num_heads = 96`, `head_dim = 128` (`12,288` total dim), `short_conv_kernel_size = 4`, `gate_lower_bound = -5.0`, `use_full_rank_gate = true`.
    - Projections: `q_proj`, `k_proj`, `v_proj`, `g_proj` (`[12288, 7168]`), `b_proj` (`[96, 7168]` per-head beta), low-rank decay `f_a_proj` (`[128, 7168]`) → `f_b_proj` (`[12288, 128]`), `A_log` (`[128]` F32), `dt_bias` (`[12288]` F32), causal depthwise `{q,k,v}_conv1d` (`[12288, 1, 4]` F32), `o_norm` (`[128]` F32), `o_proj` (`[7168, 12288]`).
    - **Constant-size recurrent state:** `S ∈ R^{96 × 128 × 128}` + 3 conv rings (`3 × 12288`). Does **not** grow with context length!
  - **24 Gated DSA (DeepSeek Sparse Attention over NoPE MLA) layers (0-indexed):** `3, 7, 11, 15, ..., 87, 91, 92`.
    - `num_attention_heads = 96`, `q_lora_rank = 1536`, `kv_lora_rank = 512`, `qk_nope_head_dim = 128`, `qk_rope_head_dim = 64`, `v_head_dim = 128`, `mla_use_nope = true`, `mla_use_output_gate = true`.
    - MLA tensors: `q_a_proj` (`[1536, 7168]`), `q_a_layernorm` (`[1536]`), `q_b_proj` (`[18432, 1536]` = `96 × 192`), `kv_a_proj_with_mqa` (`[576, 7168]` = `512 + 64`), `kv_a_layernorm` (`[512]`), `kv_b_proj` (`[24576, 512]` = `96 × (128+128)`), output gate `g_proj` (`[12288, 7168]`), `o_proj` (`[7168, 12288]`).
    - DSA Indexer: `index_num_heads = 32`, `index_head_dim = 128`, `index_topk = 2048`, `index_rope_dim = 0`, `index_k_norm_type = "layernorm"`. Tensors: `indexer.wk` (`[128, 7168]`), `indexer.k_norm.{weight,bias}` (`[128]`), `indexer.wq_b` (`[4096, 1536]` from `q_a_layernorm(q_a_proj(x))`), `indexer.weights_proj` (`[32, 7168]`). Scores history keys, selects top-2048 KV positions for sparse MLA attention (dense fallback when `seq_len <= 2048`).
- **Attention Residuals (`attn_res_block_size = 12`):**
  - Instead of plain `h = h + f(x)`, hidden states are grouped into blocks of 12 layers. Each sublayer (`self_attention`, `mlp`) and the final output (`output_attn_res`) computes softmax depth-attention weights over stored block checkpoints + current running partial block via `*_res_proj` (`[1, 7168]`) applied to `RMSNorm(*_res_norm)` of each candidate residual vector, mixing them before entering the sublayer / `lm_head`.
  - Exact block boundary / partial-block accumulation rule MUST be verified against upstream `vllm`/`sglang` `KimiLinearForCausalLM` reference before locking logits!
- **Activation (`SiTU-GLU`):** `hidden_act = "situ"`, `beta1 = activation_situ_beta = 4.0`, `beta2 = activation_situ_linear_beta = 25.0`:
  $$\text{SiTU-GLU}(g, u) = \left[\beta_1 \tanh\!\left(\frac{g}{\beta_1}\right) \odot \sigma(g)\right] \odot \left[\beta_2 \tanh\!\left(\frac{u}{\beta_2}\right)\right]$$
  Used in Layer 0 Dense MLP, all 92 Shared Experts, and all 92 × 896 Routed Experts.
- **Latent MoE + MXFP4 (Layers `1..92`):**
  - `num_experts = 896`, `top_k = 16`, `num_shared_experts = 2` (`intermediate = 2 × 3072 = 6144` BF16), `routed_expert_hidden_size = 3584`, `moe_intermediate_size = 3072`.
  - Router: `gate.weight` (`[896, 7168]` BF16) → `sigmoid` (`moe_router_activation_func="sigmoid"`) + `e_score_correction_bias` (`[896]` F32) for Top-16 selection (`topk_method="noaux_tc"`, `moe_renormalize=true`, `routed_scaling_factor=1.0`).
  - Latent bottleneck: `h_lat = RMSNorm(routed_expert_down_proj(x), routed_expert_norm)` (`7168 → 3584`, BF16).
  - Routed expert forward (MXFP4 E2M1 weights, `group_size = 32`, E8M0 `uint8` scales):
    - `w1` (gate): `[3072, 3584]` packed `[3072, 1792]` + scale `[3072, 112]` (`5,849,088` B)
    - `w3` (up): `[3072, 3584]` packed `[3072, 1792]` + scale `[3072, 112]` (`5,849,088` B)
    - `w2` (down): `[3584, 3072]` packed `[3584, 1536]` + scale `[3584, 96]` (`5,849,088` B)
    - Exact total per expert: **`17,547,264` B (`16.734375 MiB`)**, stored contiguously as `[w1_p, w1_s, w2_p, w2_s, w3_p, w3_s]`.
  - Latent expand: `routed_expert_up_proj(sum_k w_k * e_k)` (`3584 → 7168`, BF16), summed with `shared_experts(x)`.

### 2.2 Input Modalities, Vision Tower & Chat/Tokenizer Contract

- **Supported Modalities: `["text", "image"]` ONLY.**
  - Confirmed by `README.md` (`Modality: Text, Image`, `pipeline_tag: image-text-to-text`), `config.json` (no `audio_config`), `kimi_k3_processor.py` (`unsupported media type` for anything other than `image`), and `media_utils.py` (`MediaInput = ImageInput`).
  - No audio encoder weights exist; although `preprocessor_config.json` retains legacy MoonViT3d video fields (`sample_fps=8.0`, `temporal_merge_kernel_size=4`), `vision_tower.patch_embed.pos_emb.weight` is strictly 2D `[64, 64, 1024]` and the processor rejects video. Multi-image prompts work naturally via multiple `image_url` parts.
- **Vision Tower (`MoonViT-V2`, Rank 0 only, `853.3 MiB` BF16 total with projector):**
  - Preprocessing (`media_utils.py` + `kimi_k3_vision_processing.py`):
    - `patch_size = 14`, `merge_kernel_size = 2` (`factor = 28`), `in_patch_limit = 65536`, `patch_limit_on_one_side = 512`, bicubic resize, chessboard transparent-background compositing **after resize** (`square_size=8`, white `255`, gray `180`, top-left white), bottom-right zero-padding to multiple of `28`, normalize `(x/255 - 0.5) / 0.5`.
  - Encoder: `patch_embed.proj` (`[1024, 3, 14, 14]`, bias-free) + bilinear-interpolated 2D `pos_emb` (`[64, 64, 1024]`, `divided_fixed`) → 27 RMSNorm (`1e-5`) transformer blocks (`hidden=1024`, `qkv_hidden=1536` → `12` heads × `128` head_dim, `wqkv=[4608,1024]`, `wo=[1024,1536]`, `mlp` `fc0=[4096,1024]` → `gelu_pytorch_tanh` → `fc1=[1024,4096]`, all bias-free) → `final_layernorm`.
  - Projector (`patchmergerv2`): `2×2` spatial patch merge (`1024 → 4096`) → `proj.0` (`[4096, 4096]`) → `GELU` → `proj.2` (`[7168, 4096]`) → `post_norm` (`RMSNorm(7168, eps=1e-5)`).
  - Prompt insertion: Each image expands `<|kimi_image_placeholder|>` to `<|media_begin|>image {w}x{h}<|media_content|><|media_pad|>...<|media_end|>` where `media_placeholder_token_id = 163605` (`<|media_pad|>`) is repeated `num_tokens = (H_pad/28)*(W_pad/28)` times and overwritten with projected vision embeddings (broadcast Rank 0 → Rank 1 over RDMA before Layer 0).
- **Tokenizer & XTML Chat Template (`tiktoken.model` + `tokenization_kimi.py` + `encoding_k3.py`):**
  - Tiktoken BPE (`163,584` base ranks + `256` reserved special tokens = `163,840` vocab), custom `pat_str` (Han-aware).
  - Special IDs: `bos=163584 ([BOS])`, `eos=163586 (<|end_of_msg|>)`, `pad=163839 ([PAD])`, `open=163587 (<|open|>)`, `close=163588 (<|close|>)`, `sep=163589 (<|sep|>)`, `media_begin=163602`, `media_content=163603`, `media_end=163604`, `media_pad=163605`.
  - **XTML wire format:** Messages use `<|open|>message role="user"<|sep|>...<|close|>message<|sep|><|end_of_msg|>`, assistant turns have `<|open|>think<|sep|>...<|close|>think<|sep|><|open|>response<|sep|>...<|close|>response<|sep|>` + optional `<|open|>tools<|sep|>...`, tool results re-ordered by `tool_call_id` to assistant call order, and `reasoning_effort` (`thinking_effort`) in `{"low", "high", "max"}` (default `"max"`; non-thinking mode omits `<think>` channel). Preserved multi-turn `reasoning_content` is required.

---

## 3. Optimal TP=2 + EP=2 + 3-Tier RAM/NVMe Sharding Plan (`<= 440 GiB/Node`)

### 3.1 Sharding & Collective Optimization (Only 2 AllReduces/Layer!)

| Tensor Group | Policy | Rank 0 (`bottom`) | Rank 1 (`tops`) | Collective |
|---|---|---:|---:|---|
| `embed_tokens`, norms, AttnRes, KDA `A_log`/`o_norm`/`f_a_proj`, DSA `q_a`/`kv_a`/indexer, MoE routers, Latent `routed_expert_{down,up}_proj` + `norm` | **Replicated** | `13.229 GiB` | `13.229 GiB` | None |
| 69× KDA `{q,k,v,g,o,b,f_b}_proj`, `dt_bias`, `conv1d` (48/96 heads/rank) + 24× DSA `{q_b,kv_b,g,o}_proj` (48/96 heads/rank) + L0 Dense MLP (`16896/33792`) + 92× Shared Experts (`3072/6144`) + `lm_head` (`81920/163840`) | **TP=2 Sharded** | `46.409 GiB` | `46.409 GiB` | `AllReduceSum([B, 7168])` after attn & L0 MLP; `AllGather` logits |
| `vision_tower` + `mm_projector` | **Rank 0 Only** | `0.833 GiB` | `0.000 GiB` | RDMA Broadcast `[N_img, 7168]` before Layer 0 |
| **Tier-0 Total Dense Resident** | **Pinned GPU** | **`60.471 GiB`** | **`59.638 GiB`** | — |
| 92L × 896 Routed Experts (MXFP4) | **EP=2 Sharded** | Experts `0..447` (`673.559 GiB` total) | Experts `448..895` (`673.559 GiB` total) | **Fused Post-MoE `AllReduceSum([B, 7168])`** |

**Key Collective Optimization (Saves 92 AllReduces/Token!):**
Because `routed_expert_up_proj` (`[7168, 3584]`) is purely linear (no bias, no norm after it), each rank applies replicated `routed_expert_up_proj` locally to its EP=2 partial `[B, 3584]` output, **adds its local TP=2 `shared_experts` partial `[B, 7168]`**, and performs **one single RDMA `AllReduceSum([B, 7168])`** (`14 KiB/token` BF16). Total per-token collectives = `93 × 2 = 186` AllReduces (instead of 278), matching `Muse-Spark`'s 2-collective-per-layer rhythm while halving `shared_experts` RAM (`22.64 → 11.32 GiB/rank`).

### 3.2 Memory Ledger & 3-Tier Residency Breakdown (per Mac Studio, `440 GiB` Cap)

- **Tier-0 Pinned Dense Weights:** `60.47 GiB` (Rank 0) / `59.64 GiB` (Rank 1)
- **Hybrid State & KV Cache (dramatically smaller than pure attention!):**
  - 69× KDA recurrent states (48 heads/rank, FP32 `[128,128]` + conv rings): **`221.6 MiB` per sequence** (constant even at 1M context!).
  - 24× DSA MLA+Indexer KV cache (`512 + 64 + 128 = 704` BF16/token × 24L = `33 KiB/token`):
    - `128K ctx` = **`4.13 GiB/rank`** | `256K ctx` = **`8.25 GiB/rank`** | `1M ctx` = **`33.00 GiB/rank`**
- **Conveyor Staging Ring (`64 slots × 16.734 MiB`):** **`1.05 GiB/rank`** (sized for `top_k=16` → `~8` local experts/layer across 8 concurrent lookahead layers!)
- **Activation Scratch + Safety Margin:** `6.0 GiB` scratch + `16.0 GiB` safety margin inside `440 GiB` cap (`72 GiB` physical OS headroom below `512 GiB`).
- **Tier-1 Hot Expert Bank (`storageModeShared` `16 GiB` slabs, `<= 360 GiB` Metal limit):**
  - At `256K ctx` (`4` KDA seqs): fixed overhead = `92.63 GiB` → **`347.37 GiB/rank` available for Tier-1**!
  - Holds **`21,255 / 41,216` local experts per rank (`51.6%` of all `82,432` experts resident in pooled RAM = `694.7 GiB` RAM)**!
- **Tier-2 Cold NVMe Experts:** `326.21 GiB/rank` (`48.4%` cold on NVMe, single-syscall `16.73 MiB` `F_NOCACHE` `pread` per miss).
- **Decode Roofline:** Active weights/token/rank = `59.64 GiB` dense + `8 × 92 × 16.73 MiB = 12.03 GiB` routed experts = **`71.67 GiB/rank`**. At `990 GB/s/Mac` DRAM bandwidth, theoretical RAM-hit decode ceiling is **`12.87 tok/s`** (with NVMe-miss cost bounded by `16.73 MiB` per miss — `5.7×` smaller per expert than `Muse-Spark`'s `96 MiB` BF16 experts!).

---

## 4. Modularizing `muse_spark_bf16` to Share Substrate Cleanly

Keep 100% of the distributed runtime shared across models and isolate model-specific math behind a clean Zig model-family interface:

| Layer | Shared Substrate (Zero Duplication) | Model-Specific Modules |
|---|---|---|
| **Transport & Hardware** | `native/rdma_transport.{h,c}` (4-rail TB5), `native/metal_bridge.{h,mm}`, `native/media_macos.{h,m}`, `src/{cluster,rdma,metal,arena,safetensors}.zig` | None (shared verbatim) |
| **Tiered Expert Bank** | Parameterize `src/tier_bank.zig` on runtime `ExpertBankConfig { num_layers, num_experts, experts_per_rank, expert_bytes, conveyor_slots, expert_slice_resolver }` instead of hardcoded `constants.NUM_EXPERTS`/`EXPERT_TOTAL_BYTES` | `Muse-Spark`: 2 tensors (`96 MiB`); `Kimi-K3.1`: 1 contiguous span of 6 tensors (`16.73 MiB`) |
| **Model Config & Discovery** | `src/model_registry.zig`: reads `<model_dir>/config.json` (`model_type`: `"muse_spark"` vs `"kimi_k31"`), resolves `$HOME/models/...` automatically across Rank 0 and Rank 1, dispatches shard validation in `shard_locator.zig` | `src/models/muse_spark/{config,engine,multimodal,chat_template}.zig` (existing code moved/wrapped); `src/models/kimi_k3/{config,engine,kda,dsa,attn_res,vision,tokenizer_tiktoken,chat_xtml}.zig` |
| **Metal 4.1 Kernels** | `metal/common.metal`, `metal/kernels_bf16.metal` (NAX GEMV/GEMM, RMSNorm) | New `metal/kernels_mxfp4.metal` (MXFP4 E2M1 + E8M0 fused dequant-GEMV/GEMM + SiTU-GLU), `metal/kernels_kda.metal` (causal depthwise conv1d + chunkwise/recurrent KDA delta rule), `metal/kernels_dsa.metal` (MLA + Top-2048 indexer + gated output + AttnRes mix), `metal/kernels_moonvit.metal` (MoonViT-V2 + PatchMergerV2) |
| **HTTP Server & CLI** | `src/server.zig`, `src/main.zig`, `./mr` (auto-detects `model_type`, populates `/health`, `/v1/models`, `/v1/cluster/telemetry` dynamically, forwards `reasoning_effort` & `input_modalities` per loaded model) | Model-specific chat template & tool-call parser (`atem` vs `XTML`), tokenizer (`tokenizer.json` vs `tiktoken.model`) |

### Phase 2 Implementation Milestones & Quality Gate
1. **P2-1 (Refactor & Config Dispatch):** Parameterize `tier_bank.zig`, `shard_locator.zig`, `server.zig`, and `./mr` (`--model <path|name>`, auto-resolve `$HOME/models/<name>` on Rank 1). Verify `Muse-Spark` zero regression (`zig build test` + existing benchmarks).
2. **P2-2 (Kimi K3.1 Tokenizer, XTML & Reference Parity):** Implement `tiktoken.model` BPE + `encoding_k3.py` XTML segment encoder; validate bit-identical token IDs against `KimiK3Processor` / `TikTokenTokenizer` on text, tool-call, reasoning, and image prompts.
3. **P2-3 (Kimi K3.1 Text Engine — MXFP4 + KDA + Gated DSA + AttnRes):** Implement Metal kernels (`mxfp4`, `kda`, `dsa`, `situ_glu`, `attn_res`) + TP=2/EP=2 forward pass with fused post-MoE AllReduce. Verify exact numerical parity against reference logits (e.g. small-layer or full-model greedy / KLD check) and lock `results/kimi_baseline_bench.json` & `results/kimi_baseline_outputs.json`.
4. **P2-4 (MoonViT-V2 Image Pipeline):** Implement chessboard alpha compositing, NaViT resize/patchify, 27L MoonViT-V2 + PatchMergerV2 on Rank 0, RDMA broadcast to Rank 1; verify end-to-end multimodal image QA on `tests/fixtures/face.jpeg` + chart/document images.
5. **P2-5 (Kimi Optimization Pass):** Apply M3 optimization framework (4-rail RDMA, Zipfian expert pinning, cross-layer prefetching, NAX MXFP4 GEMV/GEMM tuning) with strict quality preservation and `<= 440 GiB/node` wired cap.

---

## 5. Phase 3: `gateway` Integration Plan

### 5.1 Observed Gateway Contract (`gateway.py`, `models.toml`, `model_availability.py`, `gw`)

1. **Lifecycle (`[backends.*]`):**
   - Gateway executes `start` / `stop` from `dir` with **`SKIP_CONFLICT_CHECK=1`** in the environment (`gateway.py:595`).
   - Gateway runs `running` (shell exit `0` = running) at startup adoption and unload verification; probes `GET {url}/v1/models` (`_wait_ready`, 120s grace after `start` exits) for HTTP `200`.
   - **Action needed in `./mr`:**
     - Honor `SKIP_CONFLICT_CHECK=1` in `./mr start`: skip standalone conflict-abortion against CPU-only/pinned helpers (e.g. `openwakeword`, `sherpa-wakeword`) while still checking no other GPU server holds the target port.
     - Accept `--model <dir>` and translate `$HOME/models/<X>` → `$HOME/models/<X>` automatically for Rank 1 (both Macs already expose `$HOME/models/{Muse-Spark-Open-816B-A42B,Kimi-K3.1-Pro}`!).
     - Ensure `./mr stop` exits `0` cleanly (idempotent if already stopped) and drains Rank 0 + Rank 1 within `< 60s`.
     - Ensure `GET /v1/models` returns HTTP `200` ONLY once weights are loaded and `/health` is `ready: true` (or let `./mr start` block until `/health` returns `ready:true`, which it already does!).
2. **Weight Availability Scanning (`model_availability.py`):**
   - Maps `model_path = "~/apps/ai/models/<Name>"` to `$HOME/models/<Name>` on `bottom` and `$HOME/models/<Name>` on `tops` via a single batched SSH probe.
   - **Verified on both Studios:** Both `$HOME/models/Muse-Spark-Open-816B-A42B` and `$HOME/models/Kimi-K3.1-Pro` exist and are non-empty on BOTH `bottom` and `tops` — so `model_availability.py` will immediately detect both as available on `["bottom", "tops"]` with zero changes to `model_availability.py`!
3. **Exclusive Dual-Mac Scheduling & Memory Budgeting:**
   - Per-host gateway ceiling is `460.0 GB` / `1.0 GPU` (`[hosts.bottom]`, `[hosts.tops]`).
   - Both `muse_spark_bf16` models declare `hosts = ["bottom", "tops"]`, `multi_mac = true`, `exclusive = true`, `memory_gb = 440.0`, `gpu_share = 1.0`.
   - Because both use `exclusive = true` on `["bottom", "tops"]`, the gateway automatically drains & evicts any non-pinned/non-CPU-only GPU models on both Studios before calling `./mr start`, enforces a FIFO reservation barrier so single-Mac traffic cannot starve a queued dual-Mac launch, and keeps CPU-only `pinned = true` helpers (`openwakeword`) alive unless memory is tight.
   - **Port & `running` Disambiguation:** Both models share port `8196` (outside all existing `port_range` pools `8001..8195` & `11234`) cleanly because they are mutually exclusive on both Studios — exactly like `muse-metal` and `muse-metal-nvfp4` share port `8085`! Differentiate their `running` probes by matching the `--model` argument in `pgrep -fl` (just like `muse-metal` vs `muse-metal-nvfp4` in `models.toml:317,332`).
4. **Proxying, Modality Guard & Reasoning Normalization:**
   - Gateway proxies `/v1/chat/completions`, `/v1/responses`, streaming SSE (with 10s `: loading ...` keepalives during cold dual-Mac startup!), and rewrites `"model"` between public `id` and backend `upstream`.
   - Gateway enforces `inputs` pre-load: `muse-spark-bf16` declares `inputs = ["text", "image", "audio", "video"]`; `kimi-k3.1-pro` declares `inputs = ["text", "image"]` (rejecting unsupported audio/video with HTTP `400` before evicting anything).
   - Gateway normalizes `reasoning_effort` automatically against `reasoning.effort_levels`:
     - `muse-spark-bf16`: `["low", "medium", "high", "xhigh"]`, `default_effort = "xhigh"`, `always_on = true`.
     - `kimi-k3.1-pro`: `["low", "high", "max"]`, `default_effort = "max"`, `always_on = false`, `toggle_param = { chat_template_kwargs = { thinking = false } }` (gateway maps `xhigh → max`, `medium → high`, `none/off → toggle_param`).

### 5.2 Proposed `cluster.toml` Entries (Phase 3)

```toml
# Native Zig + Metal 4.1 + 4-rail TB5 RDMA 3-tier RAM/NVMe engine (muse_spark_bf16/)
[backends.magnitude-muse-bf16]
dir = "~/apps/ai/muse_spark_bf16"
start = "./mr start --model $HOME/models/Muse-Spark-Open-816B-A42B --port 8196"
stop = "./mr stop"
running = "pgrep -fl '[m]agnitude-rdma serve.*Muse-Spark-Open-816B-A42B' || ssh -o ConnectTimeout=5 mac-rank1 \"pgrep -fl '[m]agnitude-rdma serve.*Muse-Spark-Open-816B-A42B'\""
url = "http://127.0.0.1:8196"
hosts = ["bottom", "tops"]
start_timeout = 600
apis = ["/v1/chat/completions", "/v1/responses"]
prompt_caching = true
multi_mac = true
supported_parameters = ["temperature", "top_p", "top_k", "max_tokens", "max_completion_tokens", "stop", "stream", "tools", "tool_choice", "reasoning_effort", "seed"]

[backends.magnitude-kimi-k31]
dir = "~/apps/ai/muse_spark_bf16"
start = "./mr start --model $HOME/models/Kimi-K3.1-Pro --port 8196"
stop = "./mr stop"
running = "pgrep -fl '[m]agnitude-rdma serve.*Kimi-K3\\.1-Pro' || ssh -o ConnectTimeout=5 mac-rank1 \"pgrep -fl '[m]agnitude-rdma serve.*Kimi-K3\\.1-Pro'\""
url = "http://127.0.0.1:8196"
hosts = ["bottom", "tops"]
start_timeout = 600
apis = ["/v1/chat/completions", "/v1/responses"]
prompt_caching = true
multi_mac = true
supported_parameters = ["temperature", "top_p", "top_k", "max_tokens", "max_completion_tokens", "stop", "stream", "tools", "tool_choice", "response_format", "reasoning_effort", "chat_template_kwargs", "seed"]

[[models]]
id = "muse-spark-bf16"
name = "Muse Spark Open 816B (True BF16 Magnitude RDMA)"
backend = "magnitude-muse-bf16"
upstream = "Muse-Spark-Open-816B-A42B"
model_path = "~/apps/ai/models/meta/Muse-Spark-Open-816B-A42B"
aliases = ["muse-spark-magnitude", "muse-spark-true-bf16"]
memory_gb = 440.0
gpu_share = 1.0
exclusive = true
max_concurrency = 4
inputs = ["text", "image", "audio", "video"]
context_length = 262144
native_context_length = 1048576
max_output_tokens = 32768
recommended_min_max_tokens = 2048
quantization = "Native BF16 (unquantized, 1.644 TB 3-tier RAM/NVMe)"
default_parameters = { temperature = 1.0, top_p = 1.0, top_k = 64 }
tool_calling = true
structured_outputs = false
reasoning = { supported = true, default_enabled = true, always_on = true, output_fields = ["reasoning_content", "reasoning"], effort_levels = ["low", "medium", "high", "xhigh"], default_effort = "xhigh" }
tags = ["flagship", "high-precision", "multimodal", "vision", "audio", "video", "coding", "agentic", "reasoning"]
description = "Unquantized native BF16 Muse-Spark-Open-816B-A42B over 4-rail TB5 RDMA with 3-tier GPU/RAM/NVMe expert banking (muse_spark_bf16)."

[[models]]
id = "kimi-k3.1-pro"
name = "Kimi K3.1 Pro 2.8T (Native MXFP4/BF16 Magnitude RDMA)"
backend = "magnitude-kimi-k31"
upstream = "Kimi-K3.1-Pro"
model_path = "~/apps/ai/models/Kimi-K3.1-Pro"
aliases = ["kimi-k3.1", "kimi-k31-pro", "moonshotai/Kimi-K3.1-Pro"]
memory_gb = 440.0
gpu_share = 1.0
exclusive = true
max_concurrency = 4
inputs = ["text", "image"]
context_length = 262144
native_context_length = 1048576
max_output_tokens = 65536
recommended_min_max_tokens = 2048
quantization = "Native MXFP4 MoE + BF16 KDA/DSA/Vision (official QAT, 1.56 TB 3-tier RAM/NVMe)"
default_parameters = { temperature = 1.0, top_p = 0.95 }
tool_calling = true
structured_outputs = true
reasoning = { supported = true, default_enabled = true, always_on = false, output_fields = ["reasoning_content", "reasoning"], effort_levels = ["low", "high", "max"], default_effort = "max", toggle_param = { chat_template_kwargs = { thinking = false } } }
tags = ["flagship", "coding", "agentic", "vision", "reasoning", "long-context"]
description = "Moonshot AI Kimi-K3.1-Pro (2.8T / 104B active, 69 KDA + 24 Gated DSA + MoonViT-V2) over 4-rail TB5 RDMA with 3-tier GPU/RAM/NVMe expert banking (muse_spark_bf16)."
```

### 5.3 Phase 3 Integration Verification Checklist
1. Add `SKIP_CONFLICT_CHECK=1` support + `--model` path handling in `./mr`.
2. Add the two `[backends.*]` and `[[models]]` blocks to `cluster.toml`.
3. Run `cd gateway && uv run pytest` (ensure gateway unit tests pass cleanly with the new entries).
4. `./gw restart && ./gw rescan` → verify both `muse-spark-bf16` and `kimi-k3.1-pro` appear in `GET /v1/models` and `GET /gateway/discover` with `available: true`, `available_hosts: ["bottom", "tops"]`.
5. Live switch test via gateway (`http://127.0.0.1:8090/v1/chat/completions` & `/v1/responses`):
   - Call `muse-spark-bf16` (text + image + audio + video, SSE stream) → verify gateway evicts prior GPU models, launches `magnitude-muse-bf16`, streams response with `X-Gateway-Backend: magnitude-muse-bf16`.
   - Call `kimi-k3.1-pro` (text + image, SSE stream + tool call) → verify gateway cleanly drains/stops `magnitude-muse-bf16`, launches `magnitude-kimi-k31`, rejects audio with HTTP `400` pre-load guard, and streams response with `X-Gateway-Backend: magnitude-kimi-k31`.
   - Call `./gw unload` → confirm zero leaked `muse-spark-bf16` processes on both `bottom` and `mac-rank1`.
