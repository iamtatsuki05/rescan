import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file
from transformers import GenerationConfig

from staticlm import StaticLMForCausalLM
from staticlm.cli.train import train
from tests import tokenizer_families
from tests.cli.conftest import D, Parse


def _static_model(config: dict[str, Any], family: str) -> None:
    """Give the static model of `config` the tokenizer of `family` and a table of as many rows."""
    static_model = Path(config['static_model_name_or_path'])
    tokenizer = tokenizer_families.save(family, static_model)
    table = np.random.default_rng(0).standard_normal((len(tokenizer), D)).astype(np.float32)
    save_file({'embeddings': table}, static_model / 'model.safetensors')


@pytest.mark.parametrize(
    ('family', 'append_eos_token', 'eos_token_id'),
    [('bert', False, 3), ('llama_eos', False, [2]), ('t5', False, [2]), ('gpt2', True, [0]), ('llama', True, [2])],
)
def test_generation_stops_at_the_token_every_text_ends_in(
    train_config: dict[str, Any], parse: Parse, family: str, append_eos_token: bool, eos_token_id: Any
) -> None:
    _static_model(train_config, family)

    saved = train(parse(train_config | {'append_eos_token': append_eos_token, 'max_steps': 1}))

    assert GenerationConfig.from_pretrained(saved).eos_token_id == eos_token_id


def test_a_model_trained_with_the_appended_eos_stops_there(train_config: dict[str, Any], parse: Parse) -> None:
    _static_model(train_config, 'gpt2')
    train_config['text_config_overrides'] = train_config['text_config_overrides'].replace(
        'n_positions=8', 'n_positions=64'
    )

    saved = train(parse(train_config | {'append_eos_token': True, 'block_size': 32, 'max_steps': 150}))

    model = StaticLMForCausalLM.from_pretrained(saved).eval()
    tokenizer = tokenizer_families.build('gpt2')
    prompt = torch.tensor([tokenizer_families.word_ids(tokenizer, [30, 31, 32])])
    new = model.generate(prompt, max_new_tokens=20, do_sample=False)[0, 3:].tolist()
    assert new == [*tokenizer_families.word_ids(tokenizer, [33, 34]), tokenizer.eos_token_id]


FIXES = ('append_eos_token true', 'tokenizer.add_eos_token = True', 'name one of its tokens as its EOS')


@pytest.mark.parametrize(
    ('family', 'offered'),
    [
        ('gpt2', {'append_eos_token true', 'tokenizer.add_eos_token = True'}),
        # Read from tokenizer.json, as every saved Llama tokenizer is, its add_bos_token is false, so add_eos_token
        # would rebuild the template without the BOS: not offered.
        ('llama', {'append_eos_token true'}),
        ('none', {'append_eos_token true', 'name one of its tokens as its EOS'}),
    ],
)
def test_a_causal_model_whose_texts_would_end_in_no_token_is_refused(
    train_config: dict[str, Any], parse: Parse, family: str, offered: set[str]
) -> None:
    _static_model(train_config, family)

    with pytest.raises(ValueError, match='after a text') as refused:
        train(parse(train_config | {'max_steps': 1}))

    assert {fix for fix in FIXES if fix in str(refused.value)} == offered
    assert 'set add_special_tokens false' in str(refused.value)
    assert not Path(train_config['output_dir']).exists()


@pytest.mark.parametrize('family', ['gpt2', 'llama', 'none'])
def test_without_special_tokens_a_causal_model_trains_on_any_tokenizer(
    train_config: dict[str, Any], parse: Parse, family: str
) -> None:
    _static_model(train_config, family)

    train(parse(train_config | {'add_special_tokens': False, 'max_steps': 1}))


@pytest.mark.parametrize(
    ('family', 'add_special_tokens', 'append_eos_token', 'start'),
    [
        ('bert', True, False, 2),
        ('bert', False, False, None),
        ('llama', True, True, 1),
        ('t5', True, False, None),
        ('gpt2', False, True, None),
    ],
)
def test_training_records_what_every_text_began_with(
    train_config: dict[str, Any],
    parse: Parse,
    family: str,
    add_special_tokens: bool,
    append_eos_token: bool,
    start: int | None,
) -> None:
    _static_model(train_config, family)
    settings = {'add_special_tokens': add_special_tokens, 'append_eos_token': append_eos_token, 'max_steps': 1}

    saved = train(parse(train_config | settings))

    assert json.loads((saved / 'config.json').read_text())['text_start_token_id'] == start
