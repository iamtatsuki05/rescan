"""Small saved causal language models for the generation tests."""

from pathlib import Path
from typing import Any

import torch

from staticlm import StaticLMConfig, StaticLMForCausalLM
from tests.text_configs import SMALL_GPT2

V, D, D_OUT, H, S = 60, 8, 6, 16, 4
MAX_POSITIONS = 160
BODIES: dict[str, dict[str, Any]] = {
    'gpt2': SMALL_GPT2 | {'n_embd': H, 'n_layer': 2, 'n_head': 2, 'n_positions': MAX_POSITIONS},
    'llama': {
        'model_type': 'llama',
        'hidden_size': H,
        'num_hidden_layers': 2,
        'num_attention_heads': 4,
        # Fewer key and value heads than query heads, so the cache shape differs from the attention's.
        'num_key_value_heads': 2,
        'intermediate_size': 2 * H,
        'max_position_embeddings': MAX_POSITIONS,
        'vocab_size': 1,
        'pad_token_id': None,
        'bos_token_id': None,
        'eos_token_id': None,
    },
    'lfm2': {
        'model_type': 'lfm2',
        'hidden_size': H,
        'num_hidden_layers': 3,
        'num_attention_heads': 4,
        'num_key_value_heads': 2,
        'intermediate_size': 2 * H,
        'block_auto_adjust_ff_dim': False,
        # Short convolutions before and after the attention, so that a convolution reads the attention's output.
        'layer_types': ['conv', 'full_attention', 'conv'],
        'max_position_embeddings': MAX_POSITIONS,
        'vocab_size': 1,
        'pad_token_id': None,
        'bos_token_id': None,
        'eos_token_id': None,
    },
}
OUTPUTS: dict[str, dict[str, Any]] = {
    'learned': {'output_embedding': 'learned'},
    'small_only': {'output_embedding': 'small_only', 'output_small_size': S},
    'static': {'output_embedding': 'static'},
    'static_unit': {'output_embedding': 'static', 'output_static_unit': True},
    'static_small': {'output_embedding': 'static_small', 'output_small_size': S},
    'static_init': {'output_embedding': 'static_init'},
    'static_2nd_table': {'output_embedding': 'static', 'output_embedding_size': D_OUT},
}
"""The output layers by test id, with their config fields; `static_2nd_table` scores against a separate table."""


def save_model(directory: Path, body: str = 'gpt2', output: str = 'learned', **config: Any) -> StaticLMForCausalLM:
    """Save a model under `directory` and return it, in evaluation mode: a `static_small` input unless `config` names
    another `input_embedding`."""
    torch.manual_seed(0)
    fields = {key: value for key, value in OUTPUTS[output].items() if key not in config}
    model_config = StaticLMConfig(
        vocab_size=V,
        embedding_size=D,
        text_config=BODIES[body],
        **fields,
        **({'input_embedding': 'static_small'} | config),
    )
    tables = {'output_static_table': torch.randn(V, D_OUT)} if 'output_embedding_size' in fields else {}
    model = StaticLMForCausalLM(model_config, torch.randn(V, D), **tables).eval()
    # As staticlm train records it for texts that began with [CLS] (id 2 of tests.text_data's tokenizer).
    model.config.text_start_token_id = 2
    model.save_pretrained(directory)
    return model


def prompt(batch: int = 2, length: int = 5, seed: int = 1) -> torch.Tensor:
    return torch.randint(0, V, (batch, length), generator=torch.Generator().manual_seed(seed))
