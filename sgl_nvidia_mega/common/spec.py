# SPDX-License-Identifier: Apache-2.0
"""The NVIDIA provider uses SGLang's shared API v5 types."""

from sglang.kernels.plugin_kernels.megakernel.spec import (
    MegakernelSpec,
    Requirements,
)

SGLANG_READS = {
    "kernels/plugin_kernels/megakernel/spec.py": (
        "MegakernelSpec",
        "Requirements",
    ),
}

API_VERSION = 5
NvidiaRequirements = Requirements
NvidiaMegakernelSpec = MegakernelSpec
