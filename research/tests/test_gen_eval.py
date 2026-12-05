"""The generation scores and the commands of `staticlm_research.gen_eval`."""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from datasets import Dataset
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

from staticlm_research.gen_eval import (
    distinct_n,
    document_windows,
    judge_nll,
    main,
    seq_rep_n,
    texts,
    unigram_entropy,
)
from tests import tokenizer_families
from tests.backend.models import save_model
from tests.text_data import save_tokenizer
from tests.text_processors import tag

CLS, SEP, MASK = 2, 3, 4


def test_entropy_and_repetition_against_hand_computed_values() -> None:
    tokens = np.array([[5, 5, 6, 7], [5, 6, 5, 6]])
    # Row 0: frequencies 1/2, 1/4, 1/4; row 1: 1/2, 1/2.
    np.testing.assert_allclose(unigram_entropy(tokens), [1.5 * math.log(2), math.log(2)])
    repeated = np.array([[1, 2, 3, 4, 1, 2, 3, 4, 1]])
    # Six 4-grams, of which four are distinct: (1,2,3,4), (2,3,4,1), (3,4,1,2), (4,1,2,3).
    np.testing.assert_allclose(seq_rep_n(repeated, 4), [1 - 4 / 6])
    np.testing.assert_allclose(distinct_n(repeated, 1), [4 / 9])
    np.testing.assert_allclose(distinct_n(tokens, 2), [1.0, 2 / 3])


def test_a_window_starts_at_a_document_and_holds_no_boundary() -> None:
    blocks = np.array(
        [
            [CLS, 5, 6, SEP, CLS, 7, 8, 9, 10, 11],  # the first document is too short; the second fits
            [5, 6, 7, 8, 9, 10, 11, 12, 13, 14],  # no document start
            [9, CLS, 5, 6, SEP, 8, 9, 7, 1, 1],  # the boundary is inside
        ]
    )

    windows = document_windows(blocks, CLS, {SEP}, 5)

    np.testing.assert_array_equal(windows, [[CLS, 7, 8, 9, 10]])


def test_the_judge_nll_is_the_forward_over_prompt_and_continuation(tmp_path: Path) -> None:
    tokenizer = save_tokenizer(tmp_path, 40)
    torch.manual_seed(0)
    judge = GPT2LMHeadModel(GPT2Config(vocab_size=40, n_embd=16, n_layer=1, n_head=2)).eval()

    nll = judge_nll(judge, tokenizer, ['w1 w2'], ['w3 w4 w5'])

    # The judge's tokenizer adds [CLS] ... [SEP] around each text: prompt [CLS] w1 w2 [SEP], continuation the same.
    ids = torch.tensor([[2, 6, 7, 3, 2, 8, 9, 10, 3]])
    with torch.no_grad():
        logits = judge(ids).logits[0]
    expected = torch.nn.functional.cross_entropy(logits[3:-1], ids[0, 4:]).item()
    assert nll[0] == pytest.approx(expected, rel=1e-6)


def test_the_continuation_text_is_what_the_row_adds_after_its_prompt(tmp_path: Path) -> None:
    tokenizer = save_tokenizer(tmp_path, 40)
    prompts, continuations = texts(tokenizer, np.array([[CLS, 6, 7, 8, 9]]), 3)
    assert prompts == ['w1 w2'] and continuations == [' w3 w4']


def test_a_postprocess_gives_the_judge_the_prompt_processed_alone_and_the_continuation_after_it(
    tmp_path: Path,
) -> None:
    tokenizer = save_tokenizer(tmp_path, 40)

    prompts, continuations = texts(tokenizer, np.array([[CLS, 6, 7, 8, 9]]), 3, tag)

    # tag(prompt, completion) = f'[{prompt}]' + completion.upper(): the prompt as decoded goes with the continuation.
    assert prompts == ['[]W1 W2'] and continuations == ['[w1 w2] W3 W4']


@pytest.mark.parametrize('block', [None, 4])
def test_sampling_and_scoring_end_to_end(
    tmp_path: Path, block: int | None, capsys: pytest.CaptureFixture[str]
) -> None:
    model = save_model(tmp_path / 'model', 'lfm2')
    if block is not None:
        model.config.block_diffusion_size, model.config.mask_token_id = block, MASK
        model.save_pretrained(tmp_path / 'model')
    save_tokenizer(tmp_path / 'model', 60)
    references = np.random.default_rng(0).integers(5, 60, (6, 16))
    references[:, 0] = CLS
    np.savez(tmp_path / 'prompts.npz', prompts=references[:, :8], references=references, prompt=8, new=8)

    flags = ['--calls', '2', '--by', 'max'] if block else []
    main(
        [
            'sample',
            str(tmp_path / 'model'),
            '--prompts',
            str(tmp_path / 'prompts.npz'),
            '--out',
            str(tmp_path / 's.npz'),
            '--batch',
            '4',
            *flags,
        ]
    )
    main(['score', str(tmp_path / 's.npz'), str(tmp_path / 'model'), '--family_judge', str(tmp_path / 'model')])

    out = json.loads(capsys.readouterr().out)
    samples = np.load(tmp_path / 's.npz')['tokens']
    assert samples.shape == (6, 16) and (samples[:, :8] == references[:, :8]).all()
    assert out['setting']['block_diffusion_size'] == block
    # The rows of a batch draw from one stream in turn, so the draws of a row depend on the batch.
    assert out['setting']['batch'] == 4
    # Per sample: one call per token next-token; 2 blocks x 2 calls for 8 tokens with block diffusion.
    assert out['setting']['calls_per_token'] == (0.5 if block else 1.0)
    assert out['reference']['entropy']['mean'] == pytest.approx(unigram_entropy(references[:, 8:]).mean())
    assert len(out['sample']['family_nll']['values']) == 6


def test_sampling_refuses_a_length_other_than_the_references(tmp_path: Path) -> None:
    save_model(tmp_path / 'model', 'lfm2')
    references = np.random.default_rng(0).integers(5, 60, (2, 16))
    np.savez(tmp_path / 'prompts.npz', prompts=references[:, :8], references=references, prompt=8, new=8)

    with pytest.raises(SystemExit, match='--new_tokens 4, but the references of prompts.npz continue for 8'):
        main(
            [
                'sample',
                str(tmp_path / 'model'),
                '--prompts',
                str(tmp_path / 'prompts.npz'),
                '--out',
                str(tmp_path / 's.npz'),
                '--new_tokens',
                '4',
            ]
        )
    assert not (tmp_path / 's.npz').exists()


@pytest.fixture
def scored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> Any:
    """`score` on six samples and their references with a saved GPT-2 as the judge and a `mauve` that records the
    texts it is given; returns a function of the extra flags giving the JSON and those texts."""
    save_model(tmp_path / 'model', 'lfm2')
    save_tokenizer(tmp_path / 'model', 60)
    torch.manual_seed(0)
    GPT2LMHeadModel(GPT2Config(vocab_size=60, n_embd=16, n_layer=1, n_head=2)).save_pretrained(tmp_path / 'judge')
    save_tokenizer(tmp_path / 'judge', 60)
    references = np.random.default_rng(0).integers(5, 60, (6, 16))
    references[:, 0] = CLS
    np.savez(tmp_path / 'prompts.npz', prompts=references[:, :8], references=references, prompt=8, new=8)
    main(
        [
            'sample',
            str(tmp_path / 'model'),
            '--prompts',
            str(tmp_path / 'prompts.npz'),
            '--out',
            str(tmp_path / 's.npz'),
        ]
    )
    read: dict[str, list[str]] = {}

    def compute_mauve(p_text: list[str], q_text: list[str], **kwargs: Any) -> SimpleNamespace:
        read.update(p_text=p_text, q_text=q_text)
        return SimpleNamespace(mauve=0.5)

    monkeypatch.setitem(sys.modules, 'mauve', SimpleNamespace(compute_mauve=compute_mauve))

    def run(*flags: str) -> tuple[dict[str, Any], dict[str, list[str]]]:
        capsys.readouterr()
        model = str(tmp_path / 'model')
        main(
            [
                'score',
                str(tmp_path / 's.npz'),
                model,
                '--judge',
                str(tmp_path / 'judge'),
                '--family_judge',
                model,
                *flags,
            ]
        )
        return json.loads(capsys.readouterr().out), dict(read)

    return run


TOKEN_SCORES = ('entropy', 'seq_rep_4', 'distinct_1', 'distinct_2', 'distinct_3', 'family_nll')


def test_a_postprocess_changes_the_text_the_judge_and_mauve_read_and_no_score_on_tokens(scored: Any) -> None:
    plain, plain_read = scored()
    tagged, tagged_read = scored('--postprocess', 'tests.text_processors:tag')

    assert 'postprocess' not in plain
    assert tagged['postprocess'] == {
        'function': 'tests.text_processors:tag',
        'judge_prompt': "postprocess('', prompt)",
    }
    for system in ('sample', 'reference'):
        for name in TOKEN_SCORES:
            assert tagged[system][name] == plain[system][name], (system, name)
        assert tagged[system]['judge_nll']['values'] != plain[system]['judge_nll']['values']
    # MAUVE reads the processed continuations of samples and references alike: tag(prompt, c) = f'[{prompt}]' + C.
    for side in ('p_text', 'q_text'):
        for before, after in zip(plain_read[side], tagged_read[side], strict=True):
            assert after.endswith(']' + before.upper()) and after.startswith('[')


def test_without_postprocess_there_is_no_new_key_and_the_judge_reads_the_decoded_text(
    scored: Any, tmp_path: Path
) -> None:
    plain, read = scored()

    assert list(plain) == ['setting', 'samples', 'sample', 'reference', 'mauve']
    tokenizer = AutoTokenizer.from_pretrained(tmp_path / 'model')
    judge_tokenizer = AutoTokenizer.from_pretrained(tmp_path / 'judge')
    judge = GPT2LMHeadModel.from_pretrained(tmp_path / 'judge').eval()
    samples = np.load(tmp_path / 's.npz')['tokens']
    expected = judge_nll(judge, judge_tokenizer, *texts(tokenizer, samples, 8))
    assert plain['sample']['judge_nll']['values'] == expected.tolist()
    assert read['p_text'] == texts(tokenizer, samples, 8)[1]


def test_a_postprocess_that_does_not_import_or_returns_no_text_is_an_error(scored: Any) -> None:
    with pytest.raises(SystemExit, match='--postprocess must be module:function'):
        scored('--postprocess', 'tag')
    with pytest.raises(SystemExit, match="--postprocess: no module named 'no_such_module'; put the directory"):
        scored('--postprocess', 'no_such_module:tag')
    with pytest.raises(TypeError, match='postprocess a_length returned int; it must return the text as a str'):
        scored('--postprocess', 'tests.text_processors:a_length')


@pytest.mark.parametrize(('family', 'start', 'end'), [('bert', 2, 3), ('llama_eos', 1, 2)])
def test_prompts_are_cut_at_the_tokens_the_tokenizer_puts_around_a_text(
    tmp_path: Path, family: str, start: int, end: int
) -> None:
    tokenizer_families.save(family, tmp_path / 'tokenizer')
    # Block 0: a document start, then a boundary within the window; block 1: a whole window after the start.
    blocks = [[start, 9, end, start, 9, 9, 9, 9], [9, start, 10, 11, 12, 13, 14, end]]
    Dataset.from_dict({'input_ids': blocks}).save_to_disk(tmp_path / 'blocks')

    main(
        ['prompts', str(tmp_path / 'blocks'), str(tmp_path / 'tokenizer'), '--start', '0', '--count', '2']
        + ['--prompt', '2', '--new', '3', '--out', str(tmp_path / 'prompts.npz')]
    )

    cut = np.load(tmp_path / 'prompts.npz')
    assert cut['references'].tolist() == [[start, 9, 9, 9, 9], [start, 10, 11, 12, 13]]


def test_prompts_need_a_token_before_every_text(tmp_path: Path) -> None:
    tokenizer_families.save('gpt2', tmp_path / 'tokenizer')
    Dataset.from_dict({'input_ids': [[1, 2, 3, 4]]}).save_to_disk(tmp_path / 'blocks')

    with pytest.raises(SystemExit, match='puts no token before a text'):
        main(['prompts', str(tmp_path / 'blocks'), str(tmp_path / 'tokenizer'), '--start', '0', '--out', 'x.npz'])
