"""Small offline config doubles. No imports from the server runtime."""
from types import SimpleNamespace as NS


def configure(worker, text=None):
    target = worker.model_config
    target.hf_text_config = NS(model_type="deepseek_v41_text", num_hidden_layers=40,
                               n_routed_experts=384, num_experts_per_tok=6, engram_layer_ids=[1, 14])
    target.model_arch_config = NS(num_experts=384)
    target.is_moe = True
    target.get_num_experts = lambda: target.model_arch_config.num_experts
    draft = NS(model=target.model, quantization="ascend", is_moe=True,
               model_arch_config=NS(num_experts=128, architectures=["DeepseekV41DSparkModel"]),
               hf_text_config=text or NS(n_routed_experts=128, num_experts_per_tok=3,
                                         num_hidden_layers=40, n_mtp_layers=3, dspark_block_size=5,
                                         dspark_target_layer_ids=[37, 38, 39]))
    draft.get_num_experts = lambda: draft.model_arch_config.num_experts
    spec = NS(method="dspark", num_speculative_tokens=5, draft_model_config=draft,
              draft_tensor_parallel_size=8, draft_parallel_config=NS(tensor_parallel_size=8),
              draft_load_config=NS(safetensors_load_strategy="lazy"))
    worker.vllm_config = NS(model_config=target, speculative_config=spec,
                            parallel_config=worker.parallel_config,
                            load_config=NS(safetensors_prefetch_num_threads=1,
                                           safetensors_load_strategy="prefetch"))
    return worker


def fixture(rank=0, role="kv_producer", text=None):
    from ds41_engram_v11.dspark_guard import ROOT
    worker = NS(model_config=NS(model=str(ROOT), quantization="ascend"),
                parallel_config=NS(data_parallel_rank=rank // 8, data_parallel_size=2,
                                   data_parallel_size_local=1, tensor_parallel_size=8,
                                   pipeline_parallel_size=1, prefill_context_parallel_size=1,
                                   decode_context_parallel_size=1, enable_expert_parallel=True,
                                   enable_ep_weight_filter=True, enable_eplb=False,
                                   expert_placement_strategy="linear"),
                local_rank=rank % 8, use_v2_model_runner=False, kv_transfer_config=NS(kv_role=role))
    return configure(worker, text)
