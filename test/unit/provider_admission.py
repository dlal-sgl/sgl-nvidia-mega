# SPDX-License-Identifier: Apache-2.0
"""Run SGLang's API v5 launch checks with a simulated CUDA target."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch


@contextmanager
def admission(host, target):
    with (
        patch.object(host, "plugin_reasons", return_value=[]),
        patch.object(host, "current_platform", SimpleNamespace(is_cuda=lambda: True)),
        patch.object(host, "get_device_target", return_value=target),
    ):
        yield host.handle_nvidia_megakernel
