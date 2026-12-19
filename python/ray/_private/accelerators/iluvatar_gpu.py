import ctypes
import logging
import os
import threading
from typing import Dict, List, Optional, Tuple

from ray._private.accelerators.accelerator import AcceleratorManager
from ray._private.ray_constants import env_bool

logger = logging.getLogger(__name__)

CUDA_VISIBLE_DEVICES_ENV_VAR = "CUDA_VISIBLE_DEVICES"
NOSET_CUDA_VISIBLE_DEVICES_ENV_VAR = "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES"

# Iluvatar CoreX ships IX-ML (libixml.so), an NVML-compatible management
# library. Prefer the soname so the dynamic loader can find it, then fall
# back to the default CoreX install locations.
_IXML_LIBRARY_CANDIDATES = (
    "libixml.so",
    "/usr/local/corex/lib64/libixml.so",
    "/usr/local/corex/lib/libixml.so",
)

# IXML_SUCCESS and IXML_DEVICE_NAME_BUFFER_SIZE from IX/ixml/ixml.h.
_IXML_SUCCESS = 0
_IXML_DEVICE_NAME_BUFFER_SIZE = 64

# IX-ML prefixes the device name with the vendor name, for example
# "Iluvatar MR-V100". Strip only that prefix and keep the model name.
_ILUVATAR_GPU_NAME_PREFIX = "Iluvatar "

_ixml = None
_ixml_load_lock = threading.Lock()


def _configure_ixml(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.ixmlInit.argtypes = []
    lib.ixmlInit.restype = ctypes.c_int
    lib.ixmlShutdown.argtypes = []
    lib.ixmlShutdown.restype = ctypes.c_int
    lib.ixmlDeviceGetCount_v2.argtypes = [ctypes.POINTER(ctypes.c_uint)]
    lib.ixmlDeviceGetCount_v2.restype = ctypes.c_int
    lib.ixmlDeviceGetHandleByIndex.argtypes = [
        ctypes.c_uint,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.ixmlDeviceGetHandleByIndex.restype = ctypes.c_int
    lib.ixmlDeviceGetName.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    lib.ixmlDeviceGetName.restype = ctypes.c_int
    return lib


def _load_ixml() -> Optional[ctypes.CDLL]:
    """Load libixml.so once per process.

    Returns None when the library is unavailable so callers can treat the
    node as having no Iluvatar GPUs.
    """
    global _ixml

    with _ixml_load_lock:
        if _ixml is not None:
            return _ixml
        for candidate in _IXML_LIBRARY_CANDIDATES:
            try:
                _ixml = _configure_ixml(ctypes.CDLL(candidate))
                return _ixml
            except OSError:
                continue
        return None


class IluvatarGPUAcceleratorManager(AcceleratorManager):
    """Iluvatar CoreX GPU accelerators."""

    @staticmethod
    def get_resource_name() -> str:
        return "GPU"

    @staticmethod
    def get_visible_accelerator_ids_env_var() -> str:
        return CUDA_VISIBLE_DEVICES_ENV_VAR

    @staticmethod
    def get_current_process_visible_accelerator_ids() -> Optional[List[str]]:
        cuda_visible_devices = os.environ.get(
            IluvatarGPUAcceleratorManager.get_visible_accelerator_ids_env_var(), None
        )
        if cuda_visible_devices is None:
            return None

        if cuda_visible_devices == "" or cuda_visible_devices == "NoDevFiles":
            return []

        return list(cuda_visible_devices.split(","))

    @staticmethod
    def get_current_node_num_accelerators() -> int:
        ixml = _load_ixml()
        if ixml is None:
            logger.debug("Could not load libixml.so for Iluvatar GPU detection.")
            return 0
        try:
            if ixml.ixmlInit() != _IXML_SUCCESS:
                return 0
            try:
                device_count = ctypes.c_uint(0)
                if (
                    ixml.ixmlDeviceGetCount_v2(ctypes.byref(device_count))
                    != _IXML_SUCCESS
                ):
                    return 0
                return device_count.value
            finally:
                ixml.ixmlShutdown()
        except Exception as e:
            logger.debug("Failed to detect Iluvatar GPUs: %s", e)
        return 0

    @staticmethod
    def get_current_node_accelerator_type() -> Optional[str]:
        ixml = _load_ixml()
        if ixml is None:
            return None
        try:
            if ixml.ixmlInit() != _IXML_SUCCESS:
                return None
            try:
                device_count = ctypes.c_uint(0)
                if (
                    ixml.ixmlDeviceGetCount_v2(ctypes.byref(device_count))
                    != _IXML_SUCCESS
                    or device_count.value <= 0
                ):
                    return None
                handle = ctypes.c_void_p()
                if (
                    ixml.ixmlDeviceGetHandleByIndex(0, ctypes.byref(handle))
                    != _IXML_SUCCESS
                ):
                    return None
                name_buf = ctypes.create_string_buffer(_IXML_DEVICE_NAME_BUFFER_SIZE)
                if (
                    ixml.ixmlDeviceGetName(
                        handle, name_buf, _IXML_DEVICE_NAME_BUFFER_SIZE
                    )
                    != _IXML_SUCCESS
                ):
                    return None
                return IluvatarGPUAcceleratorManager._gpu_name_to_accelerator_type(
                    name_buf.value.decode("utf-8")
                )
            finally:
                ixml.ixmlShutdown()
        except Exception:
            logger.debug("Failed to detect Iluvatar GPU type.", exc_info=True)
        return None

    @staticmethod
    def _gpu_name_to_accelerator_type(name: Optional[str]) -> Optional[str]:
        if not name:
            return None
        cleaned = name.strip()
        if cleaned.startswith(_ILUVATAR_GPU_NAME_PREFIX):
            cleaned = cleaned[len(_ILUVATAR_GPU_NAME_PREFIX) :].strip()
        return cleaned or None

    @staticmethod
    def get_current_node_additional_resources() -> Optional[Dict[str, float]]:
        return None

    @staticmethod
    def validate_resource_request_quantity(
        quantity: float,
    ) -> Tuple[bool, Optional[str]]:
        return (True, None)

    @staticmethod
    def set_current_process_visible_accelerator_ids(
        visible_cuda_devices: List[str],
    ) -> None:
        if env_bool(NOSET_CUDA_VISIBLE_DEVICES_ENV_VAR, False):
            return

        os.environ[
            IluvatarGPUAcceleratorManager.get_visible_accelerator_ids_env_var()
        ] = ",".join([str(i) for i in visible_cuda_devices])
