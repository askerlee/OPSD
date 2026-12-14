import os
from importlib.util import find_spec


def enable_vllm_gpu_uuid_support():
    """Resolve PBS GPU UUIDs for vLLM's NVML backend without changing CUDA visibility."""
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    first_uuid_index = next(
        (index for index, device in enumerate(visible_devices) if device.startswith("GPU-")), None
    )
    if first_uuid_index is None or find_spec("vllm") is None:
        return

    from vllm.platforms.cuda import NvmlCudaPlatform, pynvml

    original_lookup = NvmlCudaPlatform.device_id_to_physical_device_id
    try:
        original_lookup(first_uuid_index)
    except ValueError:
        pass
    else:
        return

    @classmethod
    def lookup_physical_device(platform_class, device_id):
        visible_devices = os.environ.get(platform_class.device_control_env_var, "")
        if visible_devices:
            device = visible_devices.split(",")[device_id]
            if device.startswith("GPU-"):
                pynvml.nvmlInit()
                try:
                    handle = pynvml.nvmlDeviceGetHandleByUUID(device)
                    return pynvml.nvmlDeviceGetIndex(handle)
                finally:
                    pynvml.nvmlShutdown()
        return original_lookup(device_id)

    NvmlCudaPlatform.device_id_to_physical_device_id = lookup_physical_device