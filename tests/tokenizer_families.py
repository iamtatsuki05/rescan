"""Word-level tokenizers of the common families, built without the network: word `w<i>` is a token of each, after
the family's special tokens, so the text files of `tests.text_data` read the same words in every family."""

from collections.abc import Iterable
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import AutoTokenizer, PreTrainedTokenizerBase, PreTrainedTokenizerFast

from tests.text_data import save_tokenizer

WORDS = 35
FAMILIES = ('bert', 'gpt2', 'llama', 'llama_eos', 't5', 'none')
"""`bert`: `[CLS] text [SEP]`, no BOS or EOS (the potion tokenizers). `gpt2`: an EOS (also its BOS) that it puts
nowhere. `llama`: BOS before a text, EOS not appended. `llama_eos`: Llama's with `add_eos_token=True`. `t5`: EOS after
a text, no BOS. `none`: no special token around a text, no BOS or EOS."""


def _words(specials: list[str]) -> Tokenizer:
    vocab = {token: i for i, token in enumerate([*specials, *(f'w{i}' for i in range(WORDS))])}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token=specials[0]))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return tokenizer


def build(family: str) -> PreTrainedTokenizerBase:
    """A tokenizer of `family` (`FAMILIES`)."""
    if family == 'gpt2':
        return PreTrainedTokenizerFast(
            tokenizer_object=_words(['<|endoftext|>']),
            unk_token='<|endoftext|>',
            bos_token='<|endoftext|>',
            eos_token='<|endoftext|>',
        )
    if family in ('llama', 'llama_eos', 't5'):
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=_words(['<unk>', '<s>', '</s>', '<pad>']),
            unk_token='<unk>',
            bos_token='<s>',
            eos_token='</s>',
            add_bos_token=family != 't5',
            add_eos_token=family != 'llama',
        )
        if family == 't5':
            tokenizer.pad_token = '<pad>'
        return tokenizer
    if family == 'none':
        return PreTrainedTokenizerFast(
            tokenizer_object=_words(['<unk>', '<pad>']), unk_token='<unk>', pad_token='<pad>'
        )
    raise ValueError(family)


def two_token_prefix() -> PreTrainedTokenizerBase:
    """A tokenizer that puts two tokens before a text."""
    words = _words(['<unk>', '<s>', '<x>'])
    words.post_processor = processors.TemplateProcessing(single='<s> <x> $A', special_tokens=[('<s>', 1), ('<x>', 2)])
    return PreTrainedTokenizerFast(tokenizer_object=words, unk_token='<unk>')


def save(family: str, directory: Path) -> PreTrainedTokenizerBase:
    """Save the tokenizer of `family` to `directory` and read it back as `AutoTokenizer` reads it."""
    if family == 'bert':
        save_tokenizer(directory, WORDS + 5)
    else:
        build(family).save_pretrained(directory)
    return AutoTokenizer.from_pretrained(directory)


def word_ids(tokenizer: PreTrainedTokenizerBase, words: Iterable[int]) -> list[int]:
    """The ids of the words `w<i>` for each `i` of `words`."""
    return [tokenizer.get_vocab()[f'w{i}'] for i in words]
