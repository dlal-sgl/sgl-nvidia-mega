# SPDX-License-Identifier: Apache-2.0
"""Resolve the SGLang v5 host lazily so registration stays independent of model execution."""

from importlib import import_module

BINDING_MODULE = "sglang.srt.kernel_plugins.nvidia.binding"
RESOLUTION_STEP = "handle_nvidia_megakernel"


def host_module(name="binding"):
    """API v5 exposes runtime views and the binding in the same module."""
    return import_module(BINDING_MODULE)


def megakernel_agree(value, *, what, group=None):
    """Resolve agreement lazily so importing a spec never loads model execution."""
    agree = host_module().megakernel_agree
    if group is None:
        return agree(value, what=what)
    return agree(value, what=what, group=group)
