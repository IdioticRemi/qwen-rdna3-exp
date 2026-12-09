# Qwen4Exp forward pass

This specification covers the 40-layer text trunk of the local `Qwen4-35B-A3B-UD-IQ4_XS` split GGUF, the layer-1 Engram with the `Q8_0` override, and the optional NextN block. It follows the graph at fork revision `e1fd0b0` with loop sidecars and adapters absent. The observed tensors are from `short` step 1 (position 32, one token) and `needle` in `bench_results/engine/oracle/`, recorded at `901320e+dirty`. `seq` below is the callback ordinal within the step. The scheduler can interleave independent operations and prepare subsequent layers' caches early. The ordinal and op disambiguate reused names, including names with generated view suffixes. See `decode-layer-tensors.md`, `phase1-commands.md`, and `ggml-backend.cpp:2327–2364`.

## Dimensions and conventions

`ne` is in ggml order, with dimension 0 fastest. `W x` means `ggml_mul_mat(W,x)`, so a weight stored `[input,output]` takes a dot product against each output row. `T` is the number of tokens in the physical microbatch, `S` is its sequence count, and `L` is the token count per sequence in a recurrent batch (`T = L*S`). Decode here uses `T = L = S = 1`. Unqualified activations and residuals are f32. `RMS(x,eps) = x / sqrt(mean(x²) + eps)` reduces the first dimension. `σ(x) = 1/(1+exp(-x))` and `SiLU(x) = x*σ(x)`. Learned RMS weights multiply the normalized result elementwise. See `llama-graph.cpp:1924–1935`, `2042–2067`, `qwen4exp.cpp:1745–1756`, and `ggml-cpu/ops.cpp:4231–4338`.

| Parameter | Value in the local GGUF |
| --- | --- |
| Architecture, vocabulary, native context | `qwen4exp`, 248320 token rows, 1048576 tokens |
| Physical blocks | 41, with 40 trunk blocks `0..39` and one NextN block `40` |
| Trunk mixer assignment | QSA at `3,7,11,15,19,23,27,31,35,39`, GDN at the other 30. Block 40 is also QSA. The `recurrent_layers` array encodes this directly. |
| Embedding and HC | 2048 features, 4 streams, 8192 flattened features, low rank 256 |
| RMS epsilon | `1e-6` |
| Attention and RoPE | 16 query heads, 2 KV heads, K/V width 256, IMRoPE width 64, sections `[11,11,10,0]`, base `1e7` |
| Indexer | One key head, 4 query heads, width 128, cell budget 2048, pool size 4 on each QSA block (`compress_ratios=4`, zero on GDN blocks) |
| GDN | 16 Q/K heads, 32 V heads, width 128, value inner size 4096, depthwise conv kernel 4 |
| FFN | 256 routed experts, 8 chosen, routed and shared widths 512 |
| PLE | Zero-based layer `[1]`, n-grams of lengths 2 and 3, 8 heads per length, width 128 per head, conv kernel 4, EOS 248044, image placeholder 248056 |

The dimensions come from `qx-lab gguf-info` and a header-only `qx_gguf::Model` tensor-table read of both shards. Architecture and field names come from `llama-arch.cpp:50,681–810` and `qwen4exp.cpp:50–190`, with generic RoPE defaults in `llama-model.cpp:1707–1740` and the IMRoPE mode in `llama-model.cpp:4011–4019`. Model paths and cache arguments for the observed dumps are in `bench_results/engine/oracle/phase1-commands.md`.

## GGUF weights

Shapes and types below are the literal local tensor headers. `blk.i.` prefixes each block suffix in the tables. A shape such as `[8192]` can have a different view at inference time. The loader's `TENSOR_ALLOW_RESHAPE` turns HC and PLE gammas into `[2048,4]` and the PLE convolution into `[4,1,8192]`. `nextn.hnorm.weight` stays `[8192]`. See `qwen4exp.cpp:366–525` and `llama-arch.cpp:681–810`.

| Global tensor | GGUF `ne` | Type |
| --- | --- | --- |
| `token_embd.weight` | `[2048,248320]` | `q5_K` |
| `output_hc_norm.weight` | `[8192]` | `f32` |
| `output_hc_down.weight` | `[8192,256]` | `q8_0` |
| `output_hc_up.weight` | `[256,8192]` | `q8_0` |
| `output.weight` | `[2048,248320]` | `q6_K` |
| `per_layer_token_embd.weight` | `[128,160003584]` | `iq4_nl` in shard 2, `q8_0` in the Engram override |

The table row range used by the hash ends before the padding. The sidecar replaces the tensor of the same name when passed through `--ple`. The loader accepts an optional `per_layer_token_embd.scale` for an FP8 table. This model and sidecar contain no scale tensor. The GGUF has no separate `output_norm.weight`. See `qwen4exp.cpp:377–414,2099–2105` and `llama-model-loader.cpp:647–713`.

| Block suffix | GGUF `ne` | Type in blocks 0 and 3 | Type in block 40 |
| --- | --- | --- | --- |
| `hc_attn_norm.weight` | `[8192]` | `f32` | `f32` |
| `hc_attn_down_inject.weight` | `[8192,260]` | `q8_0` | `q5_K` |
| `hc_attn_up.weight` | `[256,8192]` | `q6_K` | `q5_K` |
| `hc_ffn_norm.weight` | `[8192]` | `f32` | `f32` |
| `hc_ffn_down_inject.weight` | `[8192,260]` | `q8_0` | `q5_K` |
| `hc_ffn_up.weight` | `[256,8192]` | `q6_K` | `q5_K` |
| `ffn_gate_inp.weight` | `[2048,256]` | `f32` | `f32` |
| `ffn_gate_exps.weight` | `[2048,512,256]` | `iq4_xs` | `q5_K` |
| `ffn_up_exps.weight` | `[2048,512,256]` | `iq4_xs` | `q5_K` |
| `ffn_down_exps.weight` | `[512,2048,256]` | `q4_K` | `q5_K` |
| `ffn_gate_inp_shexp.weight` | `[2048]` | `f32` | `f32` |
| `ffn_gate_shexp.weight` | `[2048,512]` | `q8_0` | `q5_K` |
| `ffn_up_shexp.weight` | `[2048,512]` | `q8_0` | `q5_K` |
| `ffn_down_shexp.weight` | `[512,2048]` | `q8_0` | `q5_K` |

| GDN tensor | GGUF `ne` | Type |
| --- | --- | --- |
| `blk.0.attn_qkv_gate.weight` | `[2048,12288]` | `q5_K` |
| `blk.0.ssm_beta_alpha.weight` | `[2048,64]` | `q8_0` |
| `blk.0.ssm_conv1d.weight` | `[4,8192]` | `f32` |
| `blk.0.ssm_dt.bias` | `[32]` | `f32` |
| `blk.0.ssm_a` | `[32]` | `f32` |
| `blk.0.ssm_norm.weight` | `[128]` | `f32` |
| `blk.0.ssm_out.weight` | `[4096,2048]` | `q8_0` |

| QSA block suffix | GGUF `ne` | Type in block 3 | Type in block 40 |
| --- | --- | --- | --- |
| `attn_q.weight` | `[2048,8192]` | `q8_0` | `q5_K` |
| `attn_k.weight` | `[2048,512]` | `q8_0` | `q5_K` |
| `attn_v.weight` | `[2048,512]` | `q8_0` | `q5_K` |
| `attn_output.weight` | `[4096,2048]` | `q8_0` | `q5_K` |
| `attn_q_norm.weight` | `[256]` | `f32` | `f32` |
| `attn_k_norm.weight` | `[256]` | `f32` | `f32` |
| `indexer.q_proj.weight` | `[2048,512]` | `bf16` | `bf16` |
| `indexer.k_proj.weight` | `[2048,128]` | `bf16` | `bf16` |
| `indexer.q_norm.weight` | `[128]` | `f32` | `f32` |
| `indexer.k_norm.weight` | `[128]` | `f32` | `f32` |

| PLE tensor | GGUF `ne` | Type |
| --- | --- | --- |
| `blk.1.ple_key.weight` | `[2048,8192]` | `bf16` |
| `blk.1.ple_value.weight` | `[2048,2048]` | `bf16` |
| `blk.1.ple_norm_key.weight` | `[8192]` | `f32` |
| `blk.1.ple_norm_query.weight` | `[8192]` | `f32` |
| `blk.1.ple_norm_conv.weight` | `[8192]` | `f32` |
| `blk.1.ple_conv1d.weight` | `[4,8192]` | `f16` |

| Additional NextN tensor | GGUF `ne` | Type |
| --- | --- | --- |
| `blk.40.nextn.eh_proj.weight` | `[4096,2048]` | `q5_K` |
| `blk.40.nextn.enorm.weight` | `[2048]` | `f32` |
| `blk.40.nextn.hnorm.weight` | `[8192]` | `f32` |
| `blk.40.nextn.hc_head_norm.weight` | `[8192]` | `f32` |
| `blk.40.nextn.hc_head_down.weight` | `[8192,256]` | `q5_K` |
| `blk.40.nextn.hc_head_up.weight` | `[256,8192]` | `q5_K` |

## Trunk order and hyper-connections

1. Gather each token row from `token_embd.weight` (`model.input_embed`, `[2048,T]`). `hc_init` repeats it on all four streams to `[2048,4,T]`. The text input path uses the token lookup and the PLE table is gathered independently (`node_0` `GET_ROWS` then `ple_embd` in `short` step 1). See `llama-graph.cpp:2845–2897,2939–2974` and `qwen4exp.cpp:675–709,2087–2107`.
2. At layer 1 apply PLE to this wide residual before attention HC. Each block then performs HC mix → GDN or QSA → HC combine → second HC mix → routed + shared FFN → second HC combine. The two mixes use the corresponding `hc_attn_*` and `hc_ffn_*` weights. The first combine is `hc_combine-i` and the second is renamed `l_last-i`. See `qwen4exp.cpp:714–772`.
3. After block 39, `h_nextn` views the wide residual as `[8192,T]` (subject to output-row selection). Run the head HC mix with `output_hc_*` and omit injection. Its result is `result_norm` `[2048,n_outputs]`, then `result_output = output.weight * result_norm` `[248320,n_outputs]`. See `qwen4exp.cpp:859–890`.

For a mix input `X[d,s,t]`, compute the following in order. All matrices act per token and the flattening uses `d + 2048*s`.

1. `U[:,s,t] = RMS(X[:,s,t],1e-6) * gamma[:,s]`. The stored HC gamma already includes the converter's `1+w`. Flatten to `[8192,T]` (`hc_norm-i`).
2. `P = (W_down_inject * flat(U))/4` is `[260,T]`. Rows `0:256` go through SiLU (`lo`). Rows `256:260` are `I = hc_inject-i` `[4,T]`. For the output and NextN head, `P = (W_down * flat(U))/4` gives only the 256 low-rank rows.
3. `G = W_up * SiLU(P[0:256])` (`hc_gate-i`, `[8192,T]`). Reshape the logits and normalized input to `[2048,4,T]`. `DSV4_HC_PRE` in gated mode returns `M[d,t] = sum_s(U[d,s,t]*σ(G[d,s,t]))/4` (`hc_mixed-i`, `[2048,T]`). The reduction is over four streams and has per-feature gates.
4. Given the block output `B[d,t]`, set `J[s,t] = 2*σ(I[s,t])`. `DSV4_HC_POST` receives `B`, the original residual `X`, `J` and a null combination matrix. It returns `X'[d,s,t] = X[d,s,t] + J[s,t]*B[d,t]`. Each stream gets one scalar scatter weight, and zero injection logits give unit scatter. The generic op can multiply residuals by a combination matrix when supplied. Qwen4 always uses identity here. See `qwen4exp.cpp:558–654` and `ggml-cpu/ops.cpp:11704–11762,11784–11857`.

The four mixes below share the same logical sequence. Named tensors can repeat within each layer. The `node_*` labels are specific to `short` step 1.

| Operation | Block 0 attention | Block 0 FFN | Block 3 attention | Block 3 FFN |
| --- | --- | --- | --- | --- |
| RMS → gamma multiply → flatten | `node_8`, `node_9`, `hc_norm-0` (14) | `node_85`, `node_86`, `hc_norm-0` (87) | `node_456`, `node_457`, `hc_norm-3` (459) | `node_551`, `node_552`, `hc_norm-3` (553) |
| Down/inject projection → `1/4` → low-rank view + SiLU | `node_12`, `node_13`, ` (view)` (19), `node_15` | `node_89`, `node_90`, ` (view)` (91), `node_92` | `node_460`, `node_461`, ` (view)` (464), `node_463` | `node_555`, `node_556`, ` (view)` (557), `node_558` |
| Gate, then gated mean | `hc_gate-0` (27), `hc_mixed-0` (31) | `hc_gate-0` (93), `hc_mixed-0` (95) | `hc_gate-3` (466), `hc_mixed-3` (468) | `hc_gate-3` (559), `hc_mixed-3` (561) |
| Injection logits, sigmoid, scale, combine | `hc_inject-0` (70), `node_82`, `node_83`, `hc_combine-0` | `hc_inject-0` (152), `node_156`, `node_157`, `l_last-0` | `hc_inject-3` (535), `node_548`, `node_549`, `hc_combine-3` | `hc_inject-3` (599), `node_603`, `node_604`, `l_last-3` |

The `hc_norm-i (reshaped)` and `hc_gate-i (reshaped)` views restore `[2048,4,T]` for HC pre. The extra `hc_mixed-i (reshaped)` before the FFN is a view of the same mixed stream. The head shows the same sequence with `node_5472`, `node_5473`, `hc_norm`, `node_5476`, `node_5477`, `node_5478`, `hc_gate`, `result_norm`, and `result_output` in `short` step 1. See `qwen4exp.cpp:570–617,859–890` and `short/manifest.json`, step 1, seq 5471–5482.

## GDN mixer, block 0

1. Project the attention HC mixed stream `M` through `attn_qkv_gate.weight`. The 12288 contiguous features are `[qkv | z]`, with offsets `0` and `8192`. View `qkv` as `[8192,L,S]` and the unconvolved `z` as `[128,32,L,S]` for output gating. Independently project `ssm_beta_alpha.weight * M`. Its first 32 features are beta logits and the next 32 are alpha. Compute `b[h,t] = σ(beta[h,t])` and `g[h,t] = ssm_a[h] * softplus(alpha[h,t] + ssm_dt.bias[h])`. `ssm_a` is used directly as the stored negative exponential of the training A parameter. `g` is a log decay. Both inputs to GDN are `[1,32,L,S]`. See `qwen4exp.cpp:1274–1294,1758–1793`.
2. Maintain f32 convolution history `[3,8192,S]`, oldest first, for each layer and sequence. Its flat cache row is 24576 floats. Concatenate history and the current `qkv` along time after transposing `qkv`, yielding `[3+L,8192,S]`. `SSM_CONV` slides one window per token, with `conv[c,t] = sum_{j=0..3}(input[t+j,c]*ssm_conv1d.weight[j,c])`. This is causal and depthwise, with the current token on tap 3. Persist the last 3 inputs from the concatenation. Apply `SiLU` to the output `[8192,L,S]`. See `qwen4exp.cpp:1795–1815,2052–2084`, `llama-graph.cpp:4354–4380`, and `ggml-cpu/ops.cpp:10088–10139`.
3. Split the result on channels into Q `[128,16,L,S]` at 0, K of the same shape at 2048, and V `[128,32,L,S]` at 4096. Normalize Q and K over their individual 128-component heads via `RMS(x,1e-6/128) * (1/sqrt(128))`. The equivalent real-number formula is `x / sqrt(sum(x²) + 1e-6)`. V goes directly to GDN. See `qwen4exp.cpp:1819–1854` and `models.h:14–18`.
4. Read the f32 recurrent matrix `[128,128,32,S]` (524288 floats/sequence). Write it with key coordinate `i` fastest and value coordinate `j` next, so `state[j*128+i] = S[i,j]` within a head. For value head `h` select Q/K head `h % 16`. For each token, use this order with `A[j,i]` denoting that stored matrix and `k,q,v,b,g` for this head/token.

   ```text
   D[j,i] = exp(g) * A[j,i]
   delta[j] = b * (v[j] - sum_i(D[j,i] * k[i]))
   A_new[j,i] = D[j,i] + delta[j] * k[i]
   out[j] = sum_i(A_new[j,i] * q[i]) / sqrt(128)
   ```

   The matrix persists with `A_new` as the next state. Use the updated matrix for the readout of the current token. The standard op packs the f32 attention outputs first, then the state (`[4096,129,1,1]` at `L=S=1`). The state view starts at float 4096 for one-token decode. See `delta-net-base.cpp:15–50,287–318` and `ggml-cpu/ops.cpp:11341–11400,11444–11498`.
5. Apply RMS with `eps=1e-6` over each output head's 128 values, multiply by `ssm_norm.weight`, then multiply by `σ(z)` elementwise. Flatten to `[4096,T]` and project through `ssm_out.weight` to `[2048,T]` for HC combine. There is no RoPE in GDN. See `qwen4exp.cpp:1307–1316,1854–1866`.

New recurrent rows start at zero. The same allocation machinery can gather/move existing states when sequence slots move. With the single sequence already in place, the zero-sized `FILL`, `GET_ROWS` and copy nodes in the dump describe allocator bookkeeping. See `llama-graph.cpp:4211–4265` and `llama-memory-recurrent.cpp:739–762`.

| Step | Exact names in the block 0 table |
| --- | --- |
| Read conv state and project QKVZ | `cache_r_l0 (reshaped)`, `conv_state_at-0`, `linear_attn_qkvz-0`, `linear_attn_qkv_mixed-0`, `linear_attn_qkv_mixed-0 (transposed)`, `z-0`, `z-0 (view)` |
| Append history and run convolution | `node_35` (38, `CONCAT`), ` (view)` (40, last 3 inputs), `cache_r_l0 (view) (copy of  (view))` (42, actual history write), `conv_output_raw-0`, `conv_output_silu-0` |
| View and normalize Q/K/V | `q_conv-0`, `k_conv-0`, `v_conv_predelta-0`, `node_53` (Q RMS with divided epsilon), `node_56` (K RMS with divided epsilon), `q_conv_predelta-0` and `k_conv_predelta-0` (scale both by `1/sqrt(128)`) |
| Gate and step size | `beta_alpha-0`, `alpha-0`, `node_61` (alpha + bias), `a_softplus-0`, `gate-0`, `gate-0 (reshaped)`, `beta-0`, `beta_sigmoid-0` |
| Read, update and persist GDN state | `cache_s_l0 (reshaped)`, `state_predelta-0`, `node_68` (73, packed `GATED_DELTA_NET`), `new_state-0`, `attn_output-0`, `cache_s_l0 (view) (copy of new_state-0)` (76) |
| Normalize and gate the output | `norm-0` (77, RMS), `node_74` (78, multiply by `ssm_norm.weight`), `node_77` (72, `σ(z)`), `node_78` (79, multiply normalized output by `σ(z)`), `final_output-0`, `linear_attn_out-0` |
| Other unnamed nodes in the interval | `node_23` and `node_42` are zero-row conv/GDN cache gathers. Seq 10 `SET_ROWS` is the input builder's mixed-embedding branch. Seq 111–112, 115, 131–137, 141–148 and 151 include preparation for block 1 PLE. The `CPY` shapes distinguish zero-row allocator copies from the actual writes at 42 and 76. |

`v_conv_predelta-0` is the V slice. The `v_conv` callback assigned earlier in graph construction is overwritten on the same tensor object. HC and FFN nodes in the interval are mapped in their corresponding sections. See `qwen4exp.cpp:1840–1852`, `llama-graph.cpp:2952–2963` and `decode-layer-tensors.md`, seq 7–158.

## PLE, before the block 1 attention HC mix

The host computes 16 row indices per token. Read `ctx = [token at p, predecessor 1, predecessor 2]` from the ubatch and sequence's attention KV metadata (`ext.tok`). KV metadata already includes the current ubatch when inputs are set. For text, look up the nearest cell at or before `p-j` within this sequence. A missing predecessor or EOS changes that predecessor and all earlier ones to EOS 248044. The current token is hashed as given, including when it is EOS. Embedding rows use image id 248056, and their predecessor selection accounts for ubatch order. Each token must belong to exactly one sequence. See `qwen4exp.cpp:1955–2013`, `llama-kv-cache.cpp:1231–1248,2200–2255`.

```text
m = [23703573157769, 20109073645365, 8052911324071]
offset = [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
          80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747]
size = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
        10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]

for n in [2,3]:
  mixed = xor_{j=0..n-1}(u64(ctx[j]) * m[j])  # products wrap modulo 2^64
  for j in 0..7:
    h = (n-2)*8+j
    row[h] = offset[h] + (mixed % size[h])
```

1. Read the `[128,16*T]` rows from `per_layer_token_embd.weight`, converting to f32 on gather. Flatten to `E[2048,T]` (`ple_embd`) with `feature + 128*head` within each token. The constants above are the exact GGUF arrays. See `qwen4exp.cpp:130–172,2002–2013,2087–2107`.
2. Form `K = ple_key.weight * E` as `[2048,4,T]` and `V = ple_value.weight * E` as `[2048,T]`. Normalize `K` and the incoming `X` over each 2048-feature stream with their own `ple_norm_key.weight` and `ple_norm_query.weight`. For each stream let `u = dot(K_norm,X_norm)/sqrt(2048)`. `ple_gate-1 = σ(sign(u)*sqrt(max(abs(u),1e-6)))` with `sign(0)=0`. Broadcast `V` to the four streams and multiply by the gate (`ple_gated_value-1`). See `qwen4exp.cpp:2118–2143` and `ggml-cpu/unary-ops.cpp:7–9`.
3. Normalize that gated value per stream with `ple_norm_conv.weight`. Flatten it to 8192 channels for the PLE convolution. Keep a separate f32 history of 9 tokens (`(4−1)*3`), 73728 floats per sequence. Prepend it and use the four taps at offsets `−9,−6,−3,0` with `ple_conv1d.weight`. The graph gathers them with f32 `IM2COL`, multiplies by the f16 filter, and applies `SiLU` to get `ple_conv_out-1` `[2048,4,T]`. Save the last 9 normalized inputs to `cache_ple_r_l1`. Return `X + (ple_gated_value-1 + ple_conv_out-1)` to block 1. See `qwen4exp.cpp:2145–2181` and `llama-graph.cpp:4354–4380`.

In the block 0 callback interval, `node_131` is the zero-row PLE state gather, `node_140` projects `V`, `node_143` projects `K`, `node_142` repeats `V`, and `node_145` and `node_146` are key RMS and gamma. `conv_state_at-1` at seq 151 is the PLE time history. Later in the same step, `node_160` and `node_161` apply query RMS and gamma. `node_162` through `node_169` form the signed-root input to `ple_gate-1`. The PLE convolution uses RMS/gamma `node_174`/`node_175`, `node_179` (history plus input), `node_184` (tap gather), `node_186` (depthwise dot), `node_190` (SiLU), and adds `node_192`/`node_193`. See `short/manifest.json`, step 1, seq 131–196, and `qwen4exp.cpp:2118–2181`.

## QSA mixer, block 3

QSA has two branches reading the same attention HC output `M[2048,T]`. The indexer selects causal **cells** and the main attention evaluates the selected main-cache K/V. A layer builds the indexer whenever an indexer cache exists and its compression ratio is positive. Both selectors below use the indexer, even during the first tokens. A QSA-shaped block without that cache or ratio uses the regular attention helper. See `qwen4exp.cpp:1662–1725`.

### IMRoPE for main Q/K and indexer Q/pooled K

The model uses `GGML_ROPE_TYPE_IMROPE` with `[11,11,10,0]` sections, split-half pairing and the first 64 features of each 256- or 128-wide head. With the local model defaults there is no frequency-factor tensor or YaRN extension, frequency scale and attention multiplier are 1, and the base is `1e7`. For `j=0..31` pair `x[j]` with `x[j+32]`. Choose `p_axis` as `y` if `j%3==1` and `j<33`, `x` if `j%3==2` and `j<30`, `t` if `j%3==0` and `j<33`, otherwise the extra position. These sections therefore choose `t,y,x` for pairs 0–29 and `t,y` for pairs 30–31. The frequency is `base^(-2*j/64)`, advanced globally across pairs. With `θ = p_axis * frequency` the pair becomes `(a*cos(θ) − b*sin(θ), a*sin(θ) + b*cos(θ))`. Copy features 64 onward. Text positions are `[p,p,p,0]` in the input, so all active axes use `p`. The pooled-key position comes from the **first** member's temporal and extended coordinates. See `llama-batch.cpp:204–217`, `llama-graph.cpp:270–300,1875–1895`, `llama-model.cpp:1707–1740,2941–2956,4011–4019`, `llama-context.cpp:311–323`, `llama-memory-hybrid-idx.cpp:1086–1094`, and `ggml-cpu/ops.cpp:6319–6336,6354–6418,6504,6545–6593`.

### Indexer and cell selection

1. Compute `k_raw = indexer.k_proj.weight * M` `[128,T]` and write one raw key per current token to the indexer cache. Use the same cell assignment as main K/V. The raw write precedes pool reads, and raw keys go in before RMS or RoPE. The indexer cache has no V. By default the indexer inherits `type_k`, overridden by `--idx-type`. In the regular layout a row is `[raw 128 | pooled 128]` and raw writes initially zero the pooled half. With offloaded QSA K/V host placement and compact pool enabled (default in that configuration), the buffer holds `[128,cell_capacity,n_stream]` raws in GPU-accessible SysMem. Each layer's device-local pooled table is `[128,cell_capacity_total/4 + (n_ubatch/4 + 2*n_seq_max + 64)]`, using integer division. Both parts use the selected indexer type. See `qwen4exp.cpp:104–107,671–672,1440–1453`, `llama-model.cpp:3449–3472,3495–3529`, and `llama-memory-hybrid-idx.cpp:17–20,63–129,765–804`.
2. For each sequence, order the live cells by `(position, cell_id)`, then form disjoint groups of four starting from its first live cell. Average the stored, dequantized raw keys for each complete group, then apply RMS (`eps=1e-6`), multiply by `indexer.k_norm.weight`, and rotate to the first member's IMRoPE position. Write the result in the pooled half of the fourth member's row, or its assigned compact slot. Future steps gather these cached results and recompute touched/new pools and pools invalidated by a sequence edit. A padded work item can write a dummy slot even when a decode token completes no pool. See `qwen4exp.cpp:1455–1482` and `llama-memory-hybrid-idx.cpp:537–545,558–623,807–933,1065–1150`.
3. Project `indexer.q_proj.weight * M` and view `[128,4,T]`. Apply RMS per 128-wide head with the shared `indexer.q_norm.weight`, then IMRoPE at the query position. For a query of zero-based rank `r` within its sequence, mark the first `floor((r+1)/4)` complete pools of that sequence visible. Mask all other pools (including padding) with `−∞`. `LIGHTNING_INDEXER` computes one f32 score per pool and query, `score[p,t] = sum_{h=0..3}(max(dot(q[h,t],pool_key[p]),0)/sqrt(128)) + pool_mask[p,t]`. The four weights are a constant fill of `1/sqrt(128)`. See `qwen4exp.cpp:1384–1392,1484–1491`, `llama-memory-hybrid-idx.cpp:1013–1023,1152–1184`, and `ggml-cpu/ops.cpp:12810–12887`.
4. Let `n_pool = max(64, round_up(real_pool_count_for_ubatch_sequences+1, 64))`. Choose `k_pool = min(n_pool,512)` with `TOP_K` on the pool scores. The result `[k_pool,T]` is an unordered set of pool indices per token. Expand each selected pool with `score > −∞` to its four cells, then append the query's incomplete tail of `(r+1)%4` cells, most recent first in `tail_idxs`. Tail cells are always eligible. The fixed tail shape is `[3,T]` with absent entries holding sentinel `n_kv`. The full candidate width is `n_sel=4*k_pool+3`, at most 2051. Apply `TOP_K_MASK` or `TOP_K_CELLS` as described below. See `qwen4exp.cpp:1404–1407,1493–1528`, `llama-memory-hybrid-idx.cpp:537–539,893–897,942–944,1186–1212`, and `ggml-cpu/ops.cpp:8907–8950,11878–12041`.

| Selector | Result and dispatch condition |
| --- | --- |
| `TOP_K_MASK` | `indexer_sel-i` is `[n_kv,T]`, f16 with flash attention or f32 without it. Start every position at `−∞`, then copy `0` from the keep row for each in-range selected cell. Duplicate writes have the same value. When fused selection is unavailable, the graph expresses the equivalent mask with gathers, liveness clamps and scatter. It sends invalid slots to individual scratch rows before slicing to `n_kv`. |
| `TOP_K_CELLS` | `indexer_cells-i` is `[n_sel,T]`, i32. Sort selected in-range cell IDs ascending, remove duplicates, and fill unused slots with `−1`. Use this path with fused selection and resolved flash attention when `LLAMA_QSA_CELLS_DISABLE` is absent and `n_kv >= min_kv`. The default threshold is `max(4096, ratio*n_sel)` with ratio 4 for `T <= 8`, ratio 3 for `T > 8`. With `--qsa-kv-host`, the threshold becomes `n_sel+1`. The backend probe can disable fused selection if the selected attention op is unsupported. |

In both cases `n_kv` is the active padded view extent (usually the maximum used physical cell index plus one, rounded up to 256 and bounded by capacity). At position 32 the one sequence has 8 complete pools and 1 tail cell. The oracle shows `n_kv=256`, `n_pool=k_pool=64` and a dense mask. The filtered 53K case has `indexer_top_k-3` `[512,1,1,1]` and `indexer_cells-3` `[2051,1,1,1]` for its first decode step. See `qwen4exp.cpp:1497–1583`, `llama-context.cpp:209–216,795–803`, `llama-kv-cache.cpp:1357–1371`, and `needle/manifest.json`, step 1, seq 5–12.

### Main attention

1. `Qcur_full = attn_q.weight * M` `[8192,T]`. Within each 512-feature head record the first 256 values are Q and the next 256 are the gate. View Q as `[256,16,T]`, apply RMS (`eps=1e-6`) and `attn_q_norm.weight` per head. The K and V projections have `[512,T]` outputs and are reshaped to `[256,2,T]`. Apply RMS and `attn_k_norm.weight` to K. Rotate Q and K with IMRoPE. Flatten the separate gate to `[4096,T]` by head and take its sigmoid. See `qwen4exp.cpp:1677–1716,1725–1734`.
2. For quantized caches with the default rotation enabled, apply a normalized Sylvester Hadamard matrix of width 256 to each Q and K head and width 64 to each contiguous group of V features. Transform Q in the same basis as K. Quantize and `SET_ROWS` the current K and V in their assigned cells. For f16 caches the quantized-cache rotation is absent. The matrix entries are `(-1)^popcount(i & j)/sqrt(width)`. The later V inverse applies the same width-64 matrix to the attention result. See `qwen4exp.cpp:1596–1627,1654–1657`, `llama-kv-cache.cpp:23–51,343–381`, and `llama-impl.h:57–74`.
3. Each main cache has backing shape `[512,cell_capacity,n_stream]` in the flash-attention case. A row is `[K_or_V_head0[256] | K_or_V_head1[256]]`. For reads, view `[256,2,n_kv,n_stream]`, then permute to `[256,n_kv,2,n_stream]` for `FLASH_ATTN_EXT`. The query is permuted to `[256,T/n_stream,16,n_stream]`, and the selector becomes `[n_sel_or_n_kv,T/n_stream,1,n_stream]` (`kq_mask_qsa-i`). The generic unfused layout can store V transposed when flash attention is disabled. `short` and `needle` use q8_0 for both caches and the indexer. The generic KV defaults are f16, and the cache arguments can also select q4_0 independently. See `qwen4exp.cpp:1631–1652`, `llama-graph.cpp:3228–3279`, `llama-kv-cache.cpp:1466–1515,1538–1608`, `common.h:367–368,548`, and `phase1-commands.md`.
4. For each query head `h`, read KV head `floor(h/8)`. Compute `a[c]=dot(Q[h,t],K[c,floor(h/8)])/16` for selected cells. Return the weighted sum of V using `exp(a[c]-max(a))/sum_c exp(a[c]-max(a))`. The dense mask excludes `−∞` entries. The cell-list path skips negative entries and uses zero mask bias for each listed row. `FLASH_ATTN_EXT` accepts other biases and a logit softcap, which are inactive here. Its generic sink input adds a per-head logit to the softmax denominator with zero value contribution. QSA passes a null sink, null bias, and a selector that already enforces sequence and causality. With an empty selection the CPU reference writes zero. See `qwen4exp.cpp:1635–1643,1716–1723`, `llama-graph.cpp:3244–3279`, and `ggml-cpu/ops.cpp:9022–9194`.
5. The attention output is `[256,16,T/n_stream,n_stream]` then `[4096,T]` at `kqv_out-i`. Undo the V-side rotation when used and take the result as `attn_pregate-i`. Multiply by the sigmoid from step 1 and project through `attn_output.weight` to `[2048,T]` for HC combine. See `qwen4exp.cpp:1652–1659,1725–1736` and `llama-graph.cpp:3298–3299`.

### Oracle mapping for the QSA branches

The names and ordinals below come from `decode-layer-tensors.md`, seq 461–547. See the builder locations above for the data dependencies.

| Math or state action | Exact block 3 nodes in `short` |
| --- | --- |
| Raw indexer key and cache write | `indexer_k_raw-3` (469), `node_469` (470, concatenate raw with zero pooled half), ` (reshaped)` (471), ` (reshaped) (view)` (472), `cache_idx_k_l3 (view)` (473, `SET_ROWS`, q8_0). The raw and pooled views share that base name at 474–475. |
| Gather and pool four raw keys | ` (reshaped)` (461, flattened gather indices), `node_475` (476, raw `GET_ROWS`), four slice views (479–482), first `CONT` (484), then `node_480`, `node_482`, `node_484` (three adds), `node_485` (multiply by 1/4) |
| Normalize, rotate, store and gather pooled keys | `norm-3` (499, pooled K RMS), `node_487` (gamma), ` (reshaped)` (501), `node_489` (pool-position RoPE), `indexer_pool_k_new-3`, `cache_idx_k_l3 (view) (view)` (507, pooled `SET_ROWS`), `node_530` (515, gather visible-layout and padded pool slots), `indexer_k-3` (522) |
| Indexer query and score | `node_525` (514, query projection), ` (reshaped)` (521), `norm-3` (525, indexer Q RMS), `node_528` (526, gamma), `indexer_q-3`, `node_532` (528, fill `1/sqrt(128)`), `indexer_score-3` |
| Select cells | `indexer_top_k-3` (536), `node_524` (513, f16 zero keep row), `indexer_sel-3` (`TOP_K_MASK`), `kq_mask_qsa-3` (540). Long-context dumps have `indexer_cells-3` instead of `indexer_sel-3`. |
| Main query | `Qcur_full-3`, `Qcur_reshaped-3`, `norm-3` (485, main Q RMS), `Qcur_normed-3`, `Qcur-3` |
| Main gate | `Qcur_full-3 (view)` (534, gate slice), `gate_reshaped-3`, `gate_sigmoid-3` |
| Main K/V projections | `Kcur-3` (504, `MUL_MAT`), `norm-3` (508, main K RMS), `Kcur_normed-3`, `Kcur-3` (510, `ROPE`). `Vcur-3` is `MUL_MAT` at 490 and `RESHAPE` at 495. |
| Hadamard and main cache read/write | `node_499` (493, Q width 256), `node_504` (498, V width 64), `node_512` (512, K width 256). Seq 494, 496, 511 and 516–520 are their reshape/write/attention views. `cache_k_l3 (view)` and `cache_v_l3 (view)` at 523–524 are `SET_ROWS`, and at 529 and 531 are read views. Their ` (permuted)` forms at 530 and 532 feed attention. |
| Attend, undo V rotation, gate and project | `node_537` (541, `FLASH_ATTN_EXT`), `kqv_out-3`, `kqv_out-3 (reshaped)` (`[64,64,1,1]`), `node_540` (544, V inverse), `attn_pregate-3`, `attn_gated-3`, `attn_output-3` |

## Routed and shared FFN on both layer types

1. Use the **FFN** HC-mixed vector as input `F[2048,T]`. Project `ffn_gate_inp.weight * F` to 256 logits. Apply a stable softmax over all 256, then take the first eight expert IDs from `ggml_argsort_top_k` (descending by probability). That graph operation uses a full `ARGSORT` and a view of its first eight results. Gather their probabilities into `[1,8,T]`. This is independent of the indexer's unordered `TOP_K`. The model uses softmax routing with neither selection bias nor expert groups. See `qwen4exp.cpp:1883–1894`, `llama-graph.cpp:2452–2497,2510–2553`, and `ggml.c:5489–5507`.
2. Sum the eight probabilities per token and clamp the denominator to `[6.103515625e-5,+∞)`. Normalize the eight probabilities by that value. There is no post-normalization scaling for this file. The floor is the minimum positive *normal* f16 value. The generic helper can instead use a model-supplied additive epsilon or expert scale. See `llama-graph.cpp:2563–2588`, `llama-hparams.h:139–141`.
3. For each selected ID `e`, compute `up_e = ffn_up_exps[e] * F`, `gate_e = ffn_gate_exps[e] * F`, `a_e = SiLU(gate_e) * up_e` (512 features), and `d_e = ffn_down_exps[e] * a_e` (2048 features). The graph uses `MUL_MAT_ID` to read each expert slice. Multiply `d_e` by its normalized scalar weight, then add all eight in selected-slot order, starting at slot 0. See `llama-graph.cpp:2614–2666,2692–2698,2765–2788,2803–2839`.
4. Compute the shared branch in parallel as `u = ffn_up_shexp.weight * F`, `g = ffn_gate_shexp.weight * F`, `shared = ffn_down_shexp.weight * (SiLU(g)*u)`. Its tokenwise scalar gate is `σ(dot(ffn_gate_inp_shexp.weight,F))`. Add the gated shared output to the routed sum (`ffn_out-i`). Feed the result to FFN HC combine. See `qwen4exp.cpp:1897–1924` and `llama-graph.cpp:2236–2277,2363–2379`.

Apply the suffix `-0` or `-3` to each callback stem in the table. The two columns of sequence numbers resolve the actual positions in `decode-layer-tensors.md`. Shapes are for one token and omit trailing dimensions of 1.

| Math | Callback stems or exact unnamed nodes | Block 0 seq | Block 3 seq |
| --- | --- | --- | --- |
| 256 logits and probabilities, then descending IDs and top-eight view | `ffn_moe_logits`, `ffn_moe_probs`, `ffn_moe_argsort`, `ffn_moe_topk` | 97, 98, 100, 101 | 563, 564, 566, 567 |
| Gather `[1,8]`, sum, clamp, normalize, view `[1,8]` | `ffn_moe_weights`, `ffn_moe_weights_sum`, `ffn_moe_weights_sum_clamped`, `ffn_moe_weights_norm`, normalized ` (reshaped)` view | 102, 104–107 | 568, 570–573 |
| Gate, up and SwiGLU `[512,8]` | `ffn_moe_gate`, `ffn_moe_up`, `ffn_moe_swiglu` | 108–110 | 574–576 |
| Down and weight `[2048,8]`, eight `ffn_moe_weighted-i (view)` slices | `ffn_moe_down`, `ffn_moe_weighted`, then slot views | 113–114, 116–123 | 579–580, 582–589 |
| Accumulate experts | Block 0 `node_121`, `node_122`, `node_123`, `node_124`, `node_125`, `node_126`. Block 3 `node_587`, `node_588`, `node_589`, `node_590`, `node_591`, `node_592`. Final add `ffn_moe_out` in both layers. | 124–130 | 590–596 |
| Shared gate/up vectors, SwiGLU, down, scalar and sigmoid, then gated output and total | `ffn_gate`, `ffn_up`, `ffn_swiglu`, `ffn_shexp`, `shared_expert_gate`, `shared_expert_gate_sigmoid`, `ffn_shexp_gated`, `ffn_out` | 138, 139, 149, 153, 140, 150, 154, 155 | 577, 578, 581, 597, 598, 600, 601, 604 |

## Multi-token prefill and verification

- The graph operates on physical ubatches. HC and expert routing consume independent columns. PLE's projections and gate also operate per column, with temporal inputs supplied by the hash and convolution. GDN and PLE convolution each have a sequence axis. The conv windows are causal and GDN scans in token order with one state matrix per head/sequence. The normal forward path saves the final matrix and the two final conv histories for the next ubatch. Block-0 Q/K views become `[128,16,L,S]`, V/Z `[128,32,L,S]`, and the regular packed GDN result has logical shape `[4096,L*S+128*S]`. The state payload starts after `4096*L*S` floats. See `qwen4exp.cpp:1745–1857,2150–2178`, `delta-net-base.cpp:15–50`, `ggml.c:6609–6636,6665–6679`, and `ggml-cpu/ops.cpp:11341–11367,11444–11498`.
- The main K/V and raw indexer writes cover the ubatch before the corresponding reads. Pool groups can include later tokens in the ubatch, so each query's causal pool mask and incomplete tail must use that query's rank. The PLE hashes also read causal predecessors already present in the ubatch's KV metadata. QSA changes the dispatch crossover at `T=9`. See `qwen4exp.cpp:1440–1457,1510–1516,1618–1643,1985–2013` and `llama-memory-hybrid-idx.cpp:1152–1212`.
- In trunk graphs that need only requested logits, the final block first performs attention and its cache writes on every token. It then selects output rows of the attention output, injection logits, and wide residual before the last attention combine and FFN. `h_nextn` carries those rows. When `nextn_all_rows()` is true (fused MTP or unmasked NextN extraction), the trunk keeps all rows through `h_nextn` and gathers output rows just before the head. `pN` in the oracle requests only the last token's logits, while `bN` requests every row as in verification. A physical prefill ubatch with no requested rows can still emit a zero-row `result_output`. See `qwen4exp.cpp:745–772,859–890`, `llama-graph.h:1202–1214`, and `examples/dump-tensors/dump-tensors.cpp` (`run`).
- The teacher-forced `bN` case advances through all tokens and exercises batch shapes without speculative rejection. In a context configured for partial recurrent rollback (`n_rs_seq > 0`), Qwen4Exp enables replay. A verification window with `2 <= L <= n_rs_seq+1` keeps the checkpoint after replay of previously accepted pending tokens and records the new K/V, gate and beta as pending inputs. The conv buffers also retain the committed window plus new inputs. On a subsequent step, replay only the kept prefix before processing new tokens. A step outside the keep range commits the final state and window. For QSA, remove rejected suffix cells from main K/V and the cell-aligned indexer, regrouping/invalidation as needed. This is equivalent to accepting the prefix at the level of graph semantics. See `llama-context.cpp:238–251`, `llama-memory-recurrent.cpp:107–144,202–269`, `delta-net-base.cpp:130–195,217–281`, `ggml-cpu/ops.cpp:11347–11442`, and `llama-memory-hybrid-idx.cpp:558–623,807–867`.

## Optional MTP (NextN), block 40

Block 40 runs only in the MTP graph or fused tail. It reads a trunk hidden vector `h_p[8192]` **before the trunk head mix** and the embedding of the following token `e_{p+1}[2048]`. In the fused graph the memory cell and position belong to the trunk row `p`. Use the host-supplied next token where available, or choose from trunk logits for an output row that requires a predicted token (greedy or compatible GPU stochastic sampling). For cache-only rows with no known next token the filler is the row's own valid token or 0. See `qwen4exp.cpp:860–863,1031–1098,1148–1196`.

1. Normalize `h_p` with a **single** RMS over all 8192 features with `eps=1e-6`, multiply by `nextn.hnorm.weight`, then view `[2048,4,T]` (`mtp_hnorm-40`). Normalize the token embedding separately over 2048 features with `nextn.enorm.weight`, repeat it across the four streams (`mtp_enorm-40`), and concatenate `concat(e_norm, h_norm_s)` along features. This makes `[4096,4,T]`. `nextn.eh_proj.weight` is one shared `[4096,2048]` matrix, applied over `4*T` vectors. Restore `[2048,4,T]` (`mtp_eh_proj-40`). See `qwen4exp.cpp:513–524,943–982,1194–1210`.
2. Apply the block's own attention HC, QSA, attention combine, FFN HC, MoE/shared FFN, and FFN combine. These are the QSA and FFN equations above with the block-40 weights. For cache-only fused rows, perform attention/cache writes and skip per-row draft work after attention. The separate greedy MTP catch-up path can also return after the QSA cache writes. The fused graph keeps its K/V and indexer in the trunk's memory at layer 40, while the separate draft context has only block 40 in its attention/indexer memory. See `qwen4exp.cpp:984–1001,1212–1238` and `llama-model.cpp:3450–3472`.
3. Keep the wide residual for a further draft step before the NextN head mix. Use `nextn.hc_head_{norm,down,up}.weight` in the HC head equation, then apply the same global `output.weight`. The separate logits path calls these `result_norm` and `result_output`. The fused/draft-token path calls its logits `mtp_result_output-40`, takes argmax (`mtp_draft-40`), and if a shortlist was used maps the local argmax back to the full vocabulary ID. Full or shortlisted output is a draft and the trunk is responsible for verification. The QSA, HC, and FFN callbacks reuse their layer stems with suffix `-40` where the graph names them. See `qwen4exp.cpp:998–1028,1237–1271`.

## Numerics and limits of the reference

- Match cache stores as well as dequantized values. `SET_ROWS` converts f32 into the destination type. In the CPU reference `q8_0` uses blocks of 32 with `d=amax/127`, fp16 storage for `d`, signed rounded 8-bit codes computed using the original f32 scale, and dequantization with the stored scale. The indexer thus averages raw keys that have already crossed a quantization boundary and scores pooled keys that have crossed another. With f16 K/V, cross the f16 boundary at the cache write. PLE's Engram rows are likewise dequantized from their stored blocks. See `ggml-cpu/ops.cpp:5389–5420,5632–5706`, `ggml-quants.c:273–301,556–572`, and `qwen4exp.cpp:1440–1482,2099–2105`.
- `FLASH_ATTN_EXT` requests f32 accumulation. The CPU one-chunk kernel uses the K type's vector-dot input conversion for Q (f16 for f16 K, q8_0 for q8_0 K), dequantizes V as needed, and accumulates the unnormalized V-weighted sum in f32. Its online softmax tracks `(max,sum)` and rescales old contributions whenever the max rises. The tiled path and Vulkan paths have their own reduction orders and intermediate conversions. Vulkan CM1 uses a finite negative sentinel for masked tiles and bounds the accumulator on writeout. Preserve the mask's `−∞` meaning and the zero output for empty selections. See `llama-graph.cpp:3257–3279`, `ggml-cpu/ggml-cpu.c:225–236,275–280`, `ggml-cpu/ops.cpp:9050–9194,9207–9514`, and `ggml-vulkan/vulkan-shaders/flash_attn_cm1.comp:189,344–354,804`.
- CPU RMS squares inputs in f32, sums in `ggml_float`, then computes the mean, square root and scale in f32. Use the graph's separate epsilon, RMS, scale and gamma steps when reproducing intermediate values. The GDN convolution explicitly accumulates four products in f32. The CPU GDN softplus uses `x` directly above 20 and `log1p(exp(x))` otherwise. GDN decay and projection stay separate operations in the oracle. See `ggml-cpu/ops.cpp:4264–4289,10124–10135,11455–11487` and `ggml-cpu/unary-ops.cpp:81,305–308`.
- Keep `ffn_moe_weights_sum_clamped` after the softmax over all experts and the top-eight gather. Stable softmax uses a max subtraction. Layer references can differ around routing scores that tie after rounding. For QSA, CPU `TOP_K` uses a strict-score comparator and an unstable partial sort. The Vulkan radix implementation chooses cutoff ties in invocation order and can emit the chosen set in varying orders. The exact winner at a QSA cutoff tie can vary by backend. `TOP_K_CELLS` canonicalizes the final cell list. See `ggml-cpu/ops.cpp:6024–6040,8907–8950,12033–12040`, `llama-graph.cpp:2563–2583`, and `ggml-vulkan/vulkan-shaders/topk_radix_select.comp:189–249`.
- The older oracle files show names, ops, values and callback order without producer pointers or original view byte offsets. The source determines the math, while some repeated generated views can only be associated with an operation by shape and construction order in those files. In particular, the two identical indexer-cache view names at seq 474–475 need their edges to distinguish the raw and pooled aliases by identity. The optional fields in `engine/crates/qx-oracle/FORMAT.md` describe how new dumps expose those links. Exact kernel selection and numerical differences for alternative cache types and layouts remain runtime verification targets.
