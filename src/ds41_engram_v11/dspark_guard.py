"""Shared, import-light gate used before worker initialization and again at load."""
import os
from pathlib import Path

ROOT = Path("/workspace/DeepSeek-V4.1-Flash-1214-w4a8")


def supported_k(k):
    return type(k) is int and k in (3, 4, 5)


def profile(cfg):
    """Only 'base' and 'dspark' may enter the *target* fast path."""
    try:
        spec = cfg.speculative_config
        if spec is None:
            return "base"
        if os.getenv("DS41_V9_COMPAT", "1") != "1":
            return "disabled"
        if (spec.method != "dspark" or not supported_k(spec.num_speculative_tokens)
                or getattr(spec, "num_speculative_tokens_per_batch_size", None) is not None):
            return "method_or_k"
        target, draft = cfg.model_config, spec.draft_model_config
        if (target is draft or target.hf_text_config is draft.hf_text_config
                or target.model_arch_config is draft.model_arch_config
                or Path(target.model) != ROOT or Path(draft.model) != ROOT
                or target.quantization != "ascend" or draft.quantization != "ascend"):
            return "models"
        p = cfg.parallel_config
        if ((p.data_parallel_size, p.data_parallel_size_local, p.tensor_parallel_size,
             p.pipeline_parallel_size, p.prefill_context_parallel_size,
             p.decode_context_parallel_size) != (2, 1, 8, 1, 1, 1)
                or not p.enable_expert_parallel or not p.enable_ep_weight_filter
                or p.enable_eplb or p.expert_placement_strategy != "linear"
                or spec.draft_tensor_parallel_size != 8
                or spec.draft_parallel_config.tensor_parallel_size != 8):
            return "parallel"
        main, head = target.hf_text_config, draft.hf_text_config
        if (main.model_type not in ("deepseek_v41", "deepseek_v41_text")
                or (target.model_arch_config.num_experts, main.n_routed_experts,
                    main.num_experts_per_tok, main.num_hidden_layers) != (384, 384, 6, 40)
                or tuple(main.engram_layer_ids) != (1, 14)):
            return "target_layout"
        if (list(draft.model_arch_config.architectures) != ["DeepseekV41DSparkModel"]
                or (draft.model_arch_config.num_experts, head.n_routed_experts,
                    head.num_experts_per_tok, head.num_hidden_layers, head.n_mtp_layers,
                    head.dspark_block_size) != (128, 128, 3, 40, 3, 5)
                or tuple(head.dspark_target_layer_ids) != (37, 38, 39)):
            return "draft_layout"
        if (spec.draft_load_config is cfg.load_config or
                getattr(spec.draft_load_config, "safetensors_load_strategy", None) != "lazy"
                or cfg.load_config.safetensors_load_strategy != "prefetch"):
            return "strategy"
        return "dspark"
    except (AttributeError, TypeError, ValueError, KeyError, RuntimeError):
        return "unknown"
