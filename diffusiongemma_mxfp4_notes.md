# DiffusionGemma → MXFP4 (weight-only) in vLLM: failures, root causes, fixes

Checkpoint: `/app/models/diffusiongemma-26B-A4B-it-mxfp4-v3`
Served as `diffgemma-mxfp4` on port 8000 (HIP 4), `--moe-backend emulation --attention-backend TRITON_ATTN`.

## Quantization (AMD Quark, file-to-file)

| # | Failure | Root cause | Fix |
|---|---------|-----------|-----|
| 1 | transformers can't load `diffusion_gemma` | New arch not in installed HF transformers (no auto_map, no .py in checkpoint) | Use Quark file-to-file quantization — it streams safetensors shards and never instantiates the model, so the architecture is irrelevant |
| 2 | Fused 3-D MoE experts left unquantized | f2f auto-selector `_is_linear_weight_tensor` only matches params literally named `weight` (skips `experts.gate_up_proj` / `experts.down_proj`) | Register `SplitFusedExperts` `WeightConverter`s (copied from the qwen3_5_moe template, identical fused layout) to unfuse `[num_experts,...]` into per-expert tensors before quantizing |
| 3 | `ImportError: cannot import name 'revert_model_patching'` | Repo example script is release/0.11; installed lib is 0.12 nightly which removed the symbol | Add a try/except no-op shim for `revert_model_patching` |
| 4 | `ValueError: Model type 'diffusion_gemma' is not supported` | No `LLMTemplate` registered for the arch | Register a `diffusion_gemma` `LLMTemplate` (layer-name map + f2f weight converters) |

## vLLM serving (the fork)

| # | Failure | Root cause | Fix |
|---|---------|-----------|-----|
| 5 | `NotImplementedError: No MXFP4 MoE backend supports the deployment configuration` | No native MXFP4 MoE kernel on this device | Launch with `--moe-backend emulation` |
| 6 | `ValueError: Found a different quantization schemes for ['q_proj','k_proj','v_proj']` | full_attention layers (5,11,17,23,29) have NO `v_proj` by design; exclude list named q/k/o but not the nonexistent v_proj, so `should_ignore_layer` saw a "mixed" scheme | Patch `config.json` `quantization_config.exclude` to add phantom `model.decoder.layers.{5,11,17,23,29}.self_attn.v_proj` entries |
| 7 | `AssertionError: Tried to load weights of size [128,1408] to a parameter of size [128,2816]` | The MoE router (`router.proj`, `[num_experts,hidden]`) got quantized (packed FP4 halved last dim), but vLLM keeps the gate full precision. `--exclude_layers "*mlp.gate"` missed it because this arch names the gate `router.proj` | Re-quantize with `"*router*"` added to the exclude list |
| 8 | `RuntimeError: The size of tensor a (2112) must match tensor b (1056)` in `diffusion_gemma.py:_remap_weights` | self_conditioning MLP (and vision_tower) are loaded by the fork via a plain `sc_params[...].data.copy_(weight)` that can't unpack FP4; they got quantized | Re-quantize excluding `*self_conditioning*`, `*vision_tower*`, `*embed_vision*` (all hand-loaded modules must stay BF16) |
| 9 | `AttributeError: 'OCP_MXQuantizationEmulationTritonExperts' object has no attribute '_quant_dtype'` | Weight-only MXFP4 resolves to scheme `w_mxfp4` (input=None, weight=mxfp4), but the emulation experts' `__init__` only set `_quant_dtype` for the weight+activation variants (e.g. `w_mxfp4_a_mxfp4`); weight-only schemes fell through every branch | Code fix in `vllm/model_executor/layers/fused_moe/experts/ocp_mx_emulation_moe.py`: add `OCP_MX_Scheme.w_mxfp4` to the mxfp4 branch and `w_mxfp6_e3m2` / `w_mxfp6_e2m3` to the mxfp6 branch. (`_dequantize_weights` and the activation no-op path already handle weight-only correctly.) |

## Final exclude set used for the working checkpoint (v3)

`*self_attn*`, `*router*`, `*mlp.gate`, `*lm_head`, `*vision_tower*`, `*embed_vision*`, `*self_conditioning*`
plus phantom-`v_proj` config patch for layers 5,11,17,23,29.

## Open issue (not a startup failure)

Output is incoherent. Most likely cause: DiffusionGemma is a **block-diffusion** model, but `/v1/completions` runs a left-to-right autoregressive decode — probably the wrong inference mode. Secondary suspects: chat-template mismatch (it's an `-it` model), or MXFP4 accuracy. Needs investigation separately.
