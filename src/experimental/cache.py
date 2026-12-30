# Installed in the D EngineCore before creating any worker processes.
def _v12_isolate(config):
    _v12_check_width(config)
    role = getattr(config.kv_transfer_config, "kv_role", None)
    cls = config.parallel_config.worker_cls
    if role == "kv_producer" and cls == "ds41_engram_v12.load_worker.LoadWorker":
        return
    if role != "kv_consumer" or cls != "ds41_engram_v12.experimental.ExperimentalDWorker":
        raise RuntimeError("Use the paired v12 Prefill and Decode worker classes")
    from vllm import envs

    features = _v12_options()
    key = _v12_cache_id(features)
    root = Path(envs.VLLM_CACHE_ROOT) / key
    if not root.is_absolute():
        raise RuntimeError("Expected an absolute vLLM cache directory")
    # Spawned workers read these at import time. A compilation_config.cache_dir
    # alone does not cover the AOT lookup in vllm/compilation/decorators.py.
    os.environ.update(VLLM_CACHE_ROOT=str(root), TRITON_CACHE_DIR=str(root / "triton"),
                      TORCHINDUCTOR_CACHE_DIR=str(root / "inductor"), DS41_V12_CACHE_ID=key)
    logger.info("[ds41-v12] decode_cache=%s", key)
