# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dynamic logits processor supporting static biases and dynamic rules."""

from typing import TYPE_CHECKING, Any

import torch

from vllm import SamplingParams
from vllm.logger import init_logger
from vllm.v1.sample.logits_processor.builtin import process_dict_updates
from vllm.v1.sample.logits_processor.interface import (
    BatchUpdate,
    LogitsProcessor,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.transformers_utils.tokenizer import AnyTokenizer

logger = init_logger(__name__)


class DynamicRuleState:
    """Per-request state for dynamic logits processing."""

    def __init__(
        self,
        config: dict[str, Any],
        output_tok_ids: list[int],
        vocab_size: int,
    ):
        # Store reference to output tokens (updated in-place by engine)
        self.output_tok_ids = output_tok_ids
        self.vocab_size = vocab_size

        # Parse static_bias (convert string keys to int, validate token IDs)
        self.static_bias: dict[int, float] | None = None
        if config.get("static_bias"):
            self.static_bias = {}
            for k, v in config["static_bias"].items():
                token_id = int(k)
                if 0 <= token_id < vocab_size:
                    self.static_bias[token_id] = float(v)
                else:
                    logger.warning(
                        "Invalid token_id %d in static_bias (vocab_size=%d), "
                        "skipping",
                        token_id,
                        vocab_size,
                    )

        # Parse dynamic rules and validate token IDs
        self.dynamic_rules: list[dict[str, Any]] | None = None
        if config.get("dynamic_rules"):
            self.dynamic_rules = []
            for rule in config["dynamic_rules"]:
                validated_rule = dict(rule)
                # Validate boost_tokens
                if "boost_tokens" in rule:
                    valid_tokens = []
                    for tid in rule["boost_tokens"]:
                        if 0 <= tid < vocab_size:
                            valid_tokens.append(tid)
                        else:
                            logger.warning(
                                "Invalid token_id %d in %s rule boost_tokens "
                                "(vocab_size=%d), skipping",
                                tid,
                                rule.get("type", "unknown"),
                                vocab_size,
                            )
                    validated_rule["boost_tokens"] = valid_tokens
                if validated_rule.get("boost_tokens"):
                    self.dynamic_rules.append(validated_rule)


class DynamicLogitsProcessor(LogitsProcessor):
    """Logits processor supporting static biases and dynamic rules.

    Supports:
    - static_bias: Applied at every token generation
    - context_trigger: Boosts tokens when trigger found in recent output
    - periodic_boost: Boosts tokens every N generated tokens
    """

    def __init__(
        self,
        vllm_config: "VllmConfig",
        device: torch.device,
        is_pin_memory: bool,
    ):
        self.device = device
        self.pin_memory = is_pin_memory
        self.vocab_size = vllm_config.model_config.get_vocab_size()

        # Store model_config for lazy tokenizer loading
        self._model_config = vllm_config.model_config

        # Per-request state: index -> DynamicRuleState
        self.req_states: dict[int, DynamicRuleState] = {}

        # Pre-allocated tensors for static biases
        self.bias_tensor: torch.Tensor = torch.tensor(())
        self.logits_slice: tuple[torch.Tensor, torch.Tensor] = (
            self._device_tensor([], torch.int32),
            self._device_tensor([], torch.int32),
        )

        # Tokenizer reference for context_trigger (lazy loaded)
        self._tokenizer: "AnyTokenizer | None" = None
        self._tokenizer_loaded: bool = False

    def _get_tokenizer(self) -> "AnyTokenizer | None":
        """Lazy load tokenizer for context_trigger decoding."""
        if not self._tokenizer_loaded:
            self._tokenizer_loaded = True
            try:
                from vllm.transformers_utils.tokenizer import get_tokenizer

                self._tokenizer = get_tokenizer(
                    self._model_config.tokenizer,
                    tokenizer_mode=self._model_config.tokenizer_mode,
                    trust_remote_code=self._model_config.trust_remote_code,
                )
            except Exception as e:
                logger.warning(
                    "Failed to load tokenizer for context_trigger: %s. "
                    "context_trigger rules will not work.",
                    e,
                )
        return self._tokenizer

    def set_tokenizer(self, tokenizer: "AnyTokenizer") -> None:
        """Set tokenizer for context_trigger decoding."""
        self._tokenizer = tokenizer
        self._tokenizer_loaded = True

    def is_argmax_invariant(self) -> bool:
        """Dynamic biases can change argmax results."""
        return False

    def _device_tensor(self, data: list, dtype: torch.dtype) -> torch.Tensor:
        return torch.tensor(
            data, device="cpu", dtype=dtype, pin_memory=self.pin_memory
        ).to(device=self.device, non_blocking=True)

    @staticmethod
    def _extract_config(
        params: SamplingParams,
        prompt_tok_ids: list[int] | None,
        output_tok_ids: list[int],
    ) -> tuple[dict[str, Any], list[int]] | None:
        """Extract logits_config from sampling params extra_args."""
        if params.extra_args is None:
            return None
        logits_config = params.extra_args.get("logits_config")
        if logits_config is None:
            return None
        return (logits_config, output_tok_ids)

    def update_state(self, batch_update: BatchUpdate | None) -> None:
        """Update per-request state based on batch changes."""
        if not batch_update:
            return

        needs_update = False

        # Process added requests
        for index, params, prompt_tok_ids, output_tok_ids in batch_update.added:
            extracted = self._extract_config(params, prompt_tok_ids, output_tok_ids)
            if extracted is not None:
                config, out_toks = extracted
                self.req_states[index] = DynamicRuleState(
                    config, out_toks, self.vocab_size
                )
                needs_update = True
            elif self.req_states.pop(index, None) is not None:
                needs_update = True

        # Process removed requests
        for index in batch_update.removed:
            if self.req_states.pop(index, None) is not None:
                needs_update = True

        # Process moved requests
        for old_idx, new_idx, directionality in batch_update.moved:
            old_state = self.req_states.pop(old_idx, None)
            new_state = self.req_states.pop(new_idx, None)

            from vllm.v1.sample.logits_processor.interface import MoveDirectionality

            if directionality == MoveDirectionality.SWAP:
                if old_state is not None:
                    self.req_states[new_idx] = old_state
                    needs_update = True
                if new_state is not None:
                    self.req_states[old_idx] = new_state
                    needs_update = True
            else:  # UNIDIRECTIONAL
                if old_state is not None:
                    self.req_states[new_idx] = old_state
                    needs_update = True

        if needs_update:
            self._rebuild_tensors()

    def _rebuild_tensors(self) -> None:
        """Rebuild static bias tensors from current request states."""
        if not self.req_states:
            self.bias_tensor = torch.tensor(())
            self.logits_slice = (
                self._device_tensor([], torch.int32),
                self._device_tensor([], torch.int32),
            )
            return

        # Collect all static biases across requests
        reqs: list[int] = []
        tok_ids: list[int] = []
        biases: list[float] = []

        for req_idx, state in self.req_states.items():
            if state.static_bias:
                for tok_id, bias in state.static_bias.items():
                    reqs.append(req_idx)
                    tok_ids.append(tok_id)
                    biases.append(bias)

        self.bias_tensor = self._device_tensor(biases, torch.float32)
        self.logits_slice = (
            self._device_tensor(reqs, torch.int32),
            self._device_tensor(tok_ids, torch.int32),
        )

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply static biases and dynamic rules to logits."""
        if not self.req_states:
            return logits

        # 1. Apply static biases (batched, efficient)
        if self.bias_tensor.numel() > 0:
            logits[self.logits_slice] += self.bias_tensor

        # 2. Apply dynamic rules (per-request)
        for req_idx, state in self.req_states.items():
            if not state.dynamic_rules:
                continue

            output_len = len(state.output_tok_ids)

            for rule in state.dynamic_rules:
                boost_needed = False

                if rule["type"] == "context_trigger":
                    boost_needed = self._check_context_trigger(
                        state.output_tok_ids,
                        rule["trigger"],
                        rule.get("window_size", 50),
                    )
                elif rule["type"] == "periodic_boost":
                    every_n = rule["every_n_tokens"]
                    # Boost if we just hit an interval (not at position 0)
                    boost_needed = output_len > 0 and output_len % every_n == 0

                if boost_needed:
                    strength = rule.get("strength", 1.0)
                    for tok_id in rule["boost_tokens"]:
                        logits[req_idx, tok_id] += strength

        return logits

    def _check_context_trigger(
        self,
        output_tok_ids: list[int],
        trigger: str,
        window_size: int,
    ) -> bool:
        """Check if trigger string appears in recent output tokens."""
        tokenizer = self._get_tokenizer()
        if tokenizer is None or not output_tok_ids:
            return False

        # Only check recent tokens within window
        recent_ids = (
            output_tok_ids[-window_size:]
            if len(output_tok_ids) > window_size
            else output_tok_ids
        )

        try:
            decoded = tokenizer.decode(recent_ids, skip_special_tokens=True)
            return trigger.lower() in decoded.lower()
        except Exception:
            return False
