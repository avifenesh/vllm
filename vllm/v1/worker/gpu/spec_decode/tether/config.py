# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from pathlib import Path
from typing import TYPE_CHECKING

from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig


# The registry resolves the class by its qualified name to avoid early imports.
class TetherSpeculatorConfig(SpeculatorConfig):  # unref: ignore[unused-class]
    base_method = "tether"
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.tether.speculator.Qwen4TetherSpeculator"
    )
    parallel_drafting = True
    adaptive_verification_uses_draft_logits = False

    @classmethod
    def configure(cls, spec: "SpeculativeConfig") -> None:
        if not spec.model or not all(
            (Path(spec.model) / name).is_file()
            for name in ("config.json", "model.safetensors")
        ):
            raise ValueError("Tether requires a local draft checkpoint directory")
        if spec.target_model_config.hf_config.model_type not in (
            "qwen4_moe",
            "qwen4_exp",
        ):
            raise ValueError("Tether requires a Qwen4-35B-A3B target")
        parallel = spec.target_parallel_config
        if parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1:
            raise ValueError("Tether requires TP1 and PP1")
        if spec.num_speculative_tokens is None:
            spec.num_speculative_tokens = 4
        if not 1 <= spec.num_speculative_tokens <= 7:
            raise ValueError("Tether supports one to seven speculative tokens")
        spec.enable_adaptive_verification = False
        super().configure(spec)
