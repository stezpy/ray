import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

import ray
from ray._private.accelerators import (
    IluvatarGPUAcceleratorManager as Accelerator,
    iluvatar_gpu,
)
from ray._private.test_utils import mock_accelerator_detection


def _fake_ixml(device_count=4, device_name=b"Iluvatar MR-V100", init_rc=0):
    def get_count(count):
        count._obj.value = device_count
        return 0

    def get_handle(index, handle):
        handle._obj.value = 1
        return 0

    def get_name(handle, buf, length):
        buf.value = device_name
        return 0

    return SimpleNamespace(
        ixmlInit=Mock(return_value=init_rc),
        ixmlShutdown=Mock(return_value=0),
        ixmlDeviceGetCount_v2=Mock(side_effect=get_count),
        ixmlDeviceGetHandleByIndex=Mock(side_effect=get_handle),
        ixmlDeviceGetName=Mock(side_effect=get_name),
    )


@pytest.fixture
def reset_ixml_cache(monkeypatch):
    monkeypatch.setattr(iluvatar_gpu, "_ixml", None)


def test_visible_iluvatar_gpu_ids(monkeypatch, shutdown_only):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2")
    with (
        mock_accelerator_detection(Accelerator, num_accelerators=4),
        patch.object(
            Accelerator,
            "get_current_node_accelerator_type",
            return_value=None,
        ),
    ):
        ray.init()
        assert ray.available_resources()["GPU"] == 3


def test_get_current_process_visible_accelerator_ids(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert Accelerator.get_current_process_visible_accelerator_ids() == ["0"]

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,4,7")
    assert Accelerator.get_current_process_visible_accelerator_ids() == [
        "0",
        "4",
        "7",
    ]

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert Accelerator.get_current_process_visible_accelerator_ids() == []

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "NoDevFiles")
    assert Accelerator.get_current_process_visible_accelerator_ids() == []

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert Accelerator.get_current_process_visible_accelerator_ids() is None


def test_set_current_process_visible_accelerator_ids(monkeypatch):
    monkeypatch.delenv("RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES", raising=False)
    Accelerator.set_current_process_visible_accelerator_ids(["0"])
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"

    Accelerator.set_current_process_visible_accelerator_ids(["0", "1"])
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,1"

    Accelerator.set_current_process_visible_accelerator_ids(["0", "1", "7"])
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,1,7"

    monkeypatch.setenv("RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES", "1")
    Accelerator.set_current_process_visible_accelerator_ids(["2"])
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,1,7"

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


def test_missing_library(reset_ixml_cache):
    with patch.object(iluvatar_gpu, "_load_ixml", return_value=None):
        assert Accelerator.get_current_node_num_accelerators() == 0
        assert Accelerator.get_current_node_accelerator_type() is None


def test_num_accelerators_and_type(reset_ixml_cache):
    fake = _fake_ixml()
    with patch.object(iluvatar_gpu, "_load_ixml", return_value=fake):
        assert Accelerator.get_current_node_num_accelerators() == 4
        assert Accelerator.get_current_node_accelerator_type() == "MR-V100"
    assert fake.ixmlInit.call_count == 2
    assert fake.ixmlShutdown.call_count == 2


def test_init_failure(reset_ixml_cache):
    fake = _fake_ixml(init_rc=1)
    with patch.object(iluvatar_gpu, "_load_ixml", return_value=fake):
        assert Accelerator.get_current_node_num_accelerators() == 0
        assert Accelerator.get_current_node_accelerator_type() is None
    fake.ixmlShutdown.assert_not_called()


@pytest.mark.parametrize(
    "name,expected",
    [
        ("Iluvatar MR-V100", "MR-V100"),
        ("Iluvatar BI-V150", "BI-V150"),
        ("BI-V150", "BI-V150"),
        (None, None),
        ("", None),
    ],
)
def test_gpu_name_to_accelerator_type(name, expected):
    assert Accelerator._gpu_name_to_accelerator_type(name) == expected


if __name__ == "__main__":
    if os.environ.get("PARALLEL_CI"):
        sys.exit(pytest.main(["-n", "auto", "--boxed", "-vs", __file__]))
    else:
        sys.exit(pytest.main(["-sv", __file__]))
