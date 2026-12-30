# SPDX-License-Identifier: MIT
"""OpenAMRobot embodied AI tooling."""

import sys

# On Windows initialize PyTorch before PyArrow to avoid a C++ DLL collision.
if sys.platform == "win32":
    try:
        import torch
    except ImportError:
        pass
