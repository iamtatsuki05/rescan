"""The tokens a tokenizer puts around a text, read from what it adds to one: where a text starts and ends for training,
generation and evaluation."""

from typing import NamedTuple

from transformers import PreTrainedConfig, PreTrainedTokenizerBase

TEXT_START_TOKEN_ID = 'text_start_token_id'
"""The field of a causal model's config (`config.json`) in which `staticlm train` records the id every training text
began with, or null where the texts began with no special token. A prompt is given the same start (`prompt_start_ids`).
Not in the generation config, whose unknown fields transformers drops on loading one made from the model's config."""


class TextBoundaryTokens(NamedTuple):
    """The ids that a tokenizer's template puts around every text with `add_special_tokens=True`."""

    start: int | None
    """The id before the text: `[CLS]` for a BERT tokenizer, the BOS of a Llama one, none for GPT-2's."""
    end: int | None
    """The id after the text: `[SEP]` for a BERT tokenizer, the EOS where the template appends it, else none."""


def text_boundary_tokens(tokenizer: PreTrainedTokenizerBase) -> TextBoundaryTokens:
    """The ids `tokenizer` puts before and after a text, read from what it adds to one rather than from the names of
    its special tokens, which need not agree: a BERT tokenizer has no EOS and ends a text with `[SEP]`, GPT-2's has an
    EOS and adds nothing, a Llama one adds its EOS only with `add_eos_token=True`.

    Raises:
        ValueError: The template adds more than one id on a side, or changes the text's own ids.
    """
    probe = 'a'
    plain: list[int] = tokenizer(probe, add_special_tokens=False)['input_ids']
    wrapped: list[int] = tokenizer(probe)['input_ids']
    starts = [i for i in range(len(wrapped) - len(plain) + 1) if wrapped[i : i + len(plain)] == plain]
    if not plain or not starts:
        raise ValueError(
            f'the tokenizer {type(tokenizer).__name__} tokenizes {probe!r} as {plain} alone and as {wrapped} with its '
            'special tokens: its template changes the text, so the tokens it puts around a text cannot be told apart'
        )
    before, after = wrapped[: starts[0]], wrapped[starts[0] + len(plain) :]
    if len(before) > 1 or len(after) > 1:
        raise ValueError(
            f'the tokenizer {type(tokenizer).__name__} puts {before} before and {after} after a text; one token on '
            'each side at most is supported'
        )
    return TextBoundaryTokens(before[0] if before else None, after[0] if after else None)


def appended_eos_token(tokenizer: PreTrainedTokenizerBase, add_special_tokens: bool) -> int:
    """The id that `append_eos_token` puts after every text: the tokenizer's EOS.

    Raises:
        ValueError: The tokenizer has no EOS token, or with `add_special_tokens` its template already puts a token
            after every text.
    """
    name = type(tokenizer).__name__
    if tokenizer.eos_token_id is None:
        raise ValueError(f'append_eos_token appends the EOS token, which the tokenizer {name} lacks')
    end = text_boundary_tokens(tokenizer).end if add_special_tokens else None
    if end is not None:
        raise ValueError(
            f'append_eos_token appends the EOS token (id {tokenizer.eos_token_id}), but with add_special_tokens the '
            f'tokenizer {name} already ends every text with id {end}: leave append_eos_token false'
        )
    return int(tokenizer.eos_token_id)


def prompt_start_ids(
    config: PreTrainedConfig | None, tokenizer: PreTrainedTokenizerBase, add_start_token: bool | None
) -> list[int]:
    """The ids to put before a prompt, so that the model reads it as its training texts began: with `add_start_token`
    unset, what the model's config records (`TEXT_START_TOKEN_ID`); `True`, the token the tokenizer puts before a
    text; `False`, none.

    Raises:
        ValueError: `add_start_token` is unset and the config records nothing (a model trained before the record, or
            by another trainer), or it is `True` and the tokenizer puts no token before a text.
    """
    if add_start_token is None:
        if config is None or not hasattr(config, TEXT_START_TOKEN_ID):
            raise ValueError(
                f"the model's config records no {TEXT_START_TOKEN_ID}, so it is unknown whether the training texts "
                'began with a start token: pass add_start_token true if the model was trained with add_special_tokens '
                'true, false if with false'
            )
        recorded = getattr(config, TEXT_START_TOKEN_ID)
        return [] if recorded is None else [int(recorded)]
    if not add_start_token:
        return []
    start = text_boundary_tokens(tokenizer).start
    if start is None:
        raise ValueError(f'add_start_token: the tokenizer {type(tokenizer).__name__} puts no token before a text')
    return [start]
