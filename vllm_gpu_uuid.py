import os
import runpy
import sys
from importlib.util import find_spec


def _visible_devices_include_uuid():
    return any(device.startswith("GPU-") for device in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(","))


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


def enable_vllm_registry_gpu_uuid_support():
    """Apply the UUID workaround in both the training rank and its vLLM inspector."""
    if not _visible_devices_include_uuid():
        return

    enable_vllm_gpu_uuid_support()
    from vllm.model_executor.models import registry

    default_command = [sys.executable, "-m", "vllm.model_executor.models.registry"]
    if getattr(registry, "_SUBPROCESS_COMMAND", None) == default_command:
        registry._SUBPROCESS_COMMAND = [sys.executable, os.path.abspath(__file__)]


if __name__ == "__main__":
    enable_vllm_gpu_uuid_support()
    runpy.run_module("vllm.model_executor.models.registry", run_name="__main__", alter_sys=True)