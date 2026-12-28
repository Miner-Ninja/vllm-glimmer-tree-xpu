# SPDX-License-Identifier: Apache-2.0
"""Probability-tree verification for vLLM DFlash-2 speculator (XPU port)."""
import logging
import os

_done = False


def register() -> None:
    global _done
    if _done:
        return
    _done = True
    if os.environ.get("GLIMMER_Q4_TREE", "1") == "1":
        try:
            from . import tree
            tree.install()
        except Exception as e:
            logging.getLogger("vllm.glimmer_tree").warning(
                "tree verification off: %r", e
            )
