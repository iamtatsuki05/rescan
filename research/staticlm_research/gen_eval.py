"""Generation quality for P3 (p3-design.md section 5.2, code step 6): prompts from held-out text, sampling for every
family, and the scores that define "equal quality".

    python -m staticlm_research.gen_eval prompts BLOCKS_DIR TOKENIZER --start -40000 --count 5000 --out prompts.npz
    python -m staticlm_research.gen_eval sample MODEL --prompts prompts.npz --out samples.npz [--tau 0.9 | --calls 2]
    python -m staticlm_research.gen_eval score samples.npz TOKENIZER --judge gpt2-large --family_judge P1_S7 > s.json

Prompts: in each token block from `--start` on (negative: from the end), the first document start (the token the
tokenizer puts before a text, `[CLS]` for the static models') followed by `prompt + new` tokens with no other document
boundary; its first `prompt` tokens are the prompt, the rest the
reference. Sampling: a model whose config records `block_diffusion_size` (`ResearchTrainer`) decodes by
`block_sampler.block_generate` with its commit rule; any other causal StaticLM by `block_sampler.ar_generate`; both
from the softmax in float64 at `--temperature`, nucleus `--top_p`, the same draws for the same `--seed`. Scores
per sample, of the continuation: the judge's mean NLL per judge token on the detokenized text (GPT-2 Large reads the
lower-cased text our tokenizer gives, references included), the in-family judge's (a StaticLM of the same
tokenizer) mean NLL per token, the unigram entropy in nats, seq-rep-4 (1 - distinct 4-grams / 4-grams, Welleck et
al., 2020) and distinct-1/2/3; MAUVE against the references when the `mauve` package is installed. The references
are scored the same way. Means with 95% bootstrap intervals over prompts, and the per-sample values, as JSON.

`score --postprocess module:function` names a function `f(prompt, continuation) -> str`, of your own or
`staticlm.truecasing:restore_case`, imported as `staticlm serve --postprocess` imports it. The judge then reads
`f('', prompt)` followed by `f(prompt, continuation)`, and MAUVE the processed continuations, of samples and references
alike; the scores on tokens do not change. The JSON records the function and what the judge read under `postprocess`;
without the option it has no such key. Scores with a function are not comparable with scores without one, nor with
another function's.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from staticlm.cli.arguments import import_function
from staticlm.evaluation import bootstrap_interval
from staticlm.generator import Postprocess, TorchBackend
from staticlm.models.static_lm.modeling_static_lm import StaticLMForCausalLM
from staticlm.special_tokens import text_boundary_tokens
from staticlm_research.block_sampler import Commit, TorchDenoiser, ar_generate, block_generate


def document_windows(blocks: np.ndarray, start_id: int, boundaries: set[int], length: int) -> np.ndarray:
    """`(n, length)` windows: per block, the first that starts at a `start_id` and holds no token of `boundaries` (nor
    another `start_id`) after its first; blocks without one give none."""
    windows = []
    stops = np.isin(blocks, list(boundaries | {start_id}))
    for block, stop in zip(blocks, stops, strict=True):
        for start in np.flatnonzero(block[: len(block) - length + 1] == start_id):
            if not stop[start + 1 : start + length].any():
                windows.append(block[start : start + length])
                break
    return np.array(windows, dtype=np.int64).reshape(-1, length)


def unigram_entropy(tokens: np.ndarray) -> np.ndarray:
    """`(B,)` entropy in nats of each row's token frequencies."""
    out = []
    for row in tokens:
        _, counts = np.unique(row, return_counts=True)
        p = counts / counts.sum()
        out.append(float(-(p * np.log(p)).sum()))
    return np.array(out)


def ngrams(row: np.ndarray, n: int) -> list[tuple[int, ...]]:
    return [tuple(row[i : i + n]) for i in range(len(row) - n + 1)]


def distinct_n(tokens: np.ndarray, n: int) -> np.ndarray:
    """`(B,)` distinct n-grams / n-grams of each row."""
    return np.array([len(set(grams)) / len(grams) for grams in (ngrams(row, n) for row in tokens)])


def seq_rep_n(tokens: np.ndarray, n: int = 4) -> np.ndarray:
    """`(B,)` seq-rep-n: 1 - distinct-n."""
    return 1 - distinct_n(tokens, n)


@torch.no_grad()
def judge_nll(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, prompts: list[str], continuations: list[str]
) -> np.ndarray:
    """`(B,)` mean NLL per judge token of each continuation after its prompt, one text at a time."""
    out = []
    for prompt, continuation in zip(prompts, continuations, strict=True):
        context = tokenizer(prompt)['input_ids']
        new = tokenizer(continuation)['input_ids']
        ids = torch.tensor([context + new], device=model.device)
        logits = model(ids).logits[0, len(context) - 1 : -1].float()
        out.append(torch.nn.functional.cross_entropy(logits, ids[0, len(context) :]).item())
    return np.array(out)


@torch.no_grad()
def family_nll(model: StaticLMForCausalLM, tokens: np.ndarray, prompt: int, batch: int = 64) -> np.ndarray:
    """`(B,)` mean NLL per token of `tokens[:, prompt:]` under a causal StaticLM of the same tokenizer."""
    out = []
    for start in range(0, len(tokens), batch):
        ids = torch.from_numpy(tokens[start : start + batch]).to(model.device)
        logits = model(ids).logits[:, prompt - 1 : -1].float()
        losses = torch.nn.functional.cross_entropy(logits.transpose(1, 2), ids[:, prompt:], reduction='none')
        out.append(losses.mean(dim=1).cpu().numpy())
    return np.concatenate(out)


def texts(
    tokenizer: PreTrainedTokenizerBase, tokens: np.ndarray, prompt: int, postprocess: Postprocess | None = None
) -> tuple[list[str], list[str]]:
    """The detokenized prompts, and the continuations as the text the whole row adds after its prompt. With
    `postprocess`, each continuation becomes `postprocess(prompt, continuation)` and each prompt `postprocess('',
    prompt)`, so that the judge reads one text processed throughout rather than processed text after a lower-cased
    prompt."""
    prompts, continuations = [], []
    for row in tokens:
        head = str(tokenizer.decode(row[:prompt].tolist(), skip_special_tokens=True))
        whole = str(tokenizer.decode(row.tolist(), skip_special_tokens=True))
        prompts.append(head)
        tail = str(tokenizer.decode(row[prompt:].tolist(), skip_special_tokens=True))
        continuations.append(whole[len(head) :] if whole.startswith(head) else ' ' + tail)
    if postprocess is not None:
        continuations = [processed(postprocess, *pair) for pair in zip(prompts, continuations, strict=True)]
        prompts = [processed(postprocess, '', head) for head in prompts]
    return prompts, continuations


def processed(postprocess: Postprocess, prompt: str, continuation: str) -> str:
    text = postprocess(prompt, continuation)
    if not isinstance(text, str):
        name = getattr(postprocess, '__qualname__', repr(postprocess))
        raise TypeError(f'postprocess {name} returned {type(text).__name__}; it must return the text as a str')
    return text


def text_scores(tokens: np.ndarray, prompt: int) -> dict[str, np.ndarray]:
    new = tokens[:, prompt:]
    scores = {'entropy': unigram_entropy(new), 'seq_rep_4': seq_rep_n(new, 4)}
    scores |= {f'distinct_{n}': distinct_n(new, n) for n in (1, 2, 3)}
    return scores


def summary(scores: dict[str, np.ndarray]) -> dict[str, Any]:
    return {name: bootstrap_interval(values) | {'values': values.tolist()} for name, values in scores.items()}


def sample(args: argparse.Namespace) -> None:
    data = np.load(args.prompts)
    prompts, prompt = data['prompts'], int(data['prompt'])
    new = int(data['new'])
    if args.new_tokens is not None and args.new_tokens != new:
        raise SystemExit(
            f'--new_tokens {args.new_tokens}, but the references of {args.prompts.name} continue for {new} tokens: '
            'the scores compare continuations of one length; cut prompts of that length with `prompts --new`'
        )
    model = StaticLMForCausalLM.from_pretrained(args.model).eval().to(args.device)
    rng = np.random.default_rng(args.seed)
    block = getattr(model.config, 'block_diffusion_size', None)
    rows, calls = [], []
    for start in range(0, len(prompts), args.batch):
        part = prompts[start : start + args.batch]
        if block is None:
            backend = TorchBackend(model)
            rows.append(ar_generate(backend.logits, part, new, rng, args.temperature, args.top_p))
            calls.append(np.full(len(part), new))
        else:
            commit = Commit(tau=args.tau, by=args.by) if args.calls is None else Commit(calls=args.calls, by=args.by)
            tokens, used = block_generate(
                TorchDenoiser(model, block),
                part,
                new,
                block,
                model.config.mask_token_id,
                commit,
                rng,
                args.temperature,
                args.top_p,
            )
            rows.append(tokens)
            calls.append(used)
    setting = {
        'block_diffusion_size': block,
        'tau': args.tau if args.calls is None else None,
        'calls': args.calls,
        'by': args.by,
        'temperature': args.temperature,
        'top_p': args.top_p,
        'seed': args.seed,
        'batch': args.batch,
        # The calls each sample needed, as it would decode alone, per generated token.
        'calls_per_token': float(np.concatenate(calls).mean() / new),
    }
    np.savez(
        args.out,
        tokens=np.concatenate(rows),
        calls=np.concatenate(calls),
        references=data['references'],
        prompt=prompt,
        setting=json.dumps(setting),
    )


def score(args: argparse.Namespace) -> None:
    postprocess = None
    if args.postprocess is not None:
        try:
            postprocess = import_function(args.postprocess, '--postprocess')
        except ValueError as error:
            raise SystemExit(str(error)) from error
    data = np.load(args.samples)
    tokens, references, prompt = data['tokens'], data['references'], int(data['prompt'])
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    out: dict[str, Any] = {'setting': json.loads(str(data['setting'])), 'samples': len(tokens)}
    if args.postprocess is not None:
        # Unset, the key is left out, so that the output is byte for byte that of a run before the option existed.
        out['postprocess'] = {'function': args.postprocess, 'judge_prompt': "postprocess('', prompt)"}
    systems = {'sample': tokens, 'reference': references}
    scores = {name: text_scores(rows, prompt) for name, rows in systems.items()}
    if args.judge:
        judge_tokenizer = AutoTokenizer.from_pretrained(args.judge)
        judge = AutoModelForCausalLM.from_pretrained(args.judge).eval().to(args.device)
        for name, rows in systems.items():
            scores[name]['judge_nll'] = judge_nll(judge, judge_tokenizer, *texts(tokenizer, rows, prompt, postprocess))
    if args.family_judge:
        family = StaticLMForCausalLM.from_pretrained(args.family_judge).eval().to(args.device)
        for name, rows in systems.items():
            scores[name]['family_nll'] = family_nll(family, rows, prompt)
    out |= {name: summary(values) for name, values in scores.items()}
    try:
        import mauve
    except ImportError:
        out['mauve'] = None
    else:
        sample_texts, reference_texts = (texts(tokenizer, rows, prompt, postprocess)[1] for rows in systems.values())
        device = 0 if args.device.startswith('cuda') else -1
        result = mauve.compute_mauve(
            p_text=sample_texts, q_text=reference_texts, featurize_model_name=args.judge, device_id=device
        )
        out['mauve'] = float(result.mauve)
    json.dump(out, sys.stdout)
    print()


def prompts(args: argparse.Namespace) -> None:
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    blocks = load_from_disk(args.blocks).with_format('numpy')
    start = args.start if args.start >= 0 else len(blocks) + args.start
    rows = np.asarray(blocks[start:]['input_ids'])
    opening, end = text_boundary_tokens(tokenizer)
    if opening is None:
        raise SystemExit(f'the tokenizer {type(tokenizer).__name__} puts no token before a text to find documents by')
    windows = document_windows(rows, opening, set() if end is None else {end}, args.prompt + args.new)
    if len(windows) < args.count:
        raise SystemExit(f'only {len(windows)} windows of {args.prompt + args.new} tokens from block {start} on')
    windows = windows[: args.count]
    np.savez(args.out, prompts=windows[:, : args.prompt], references=windows, prompt=args.prompt, new=args.new)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='command', required=True)
    make = commands.add_parser('prompts', help='Cut prompts and references from a token block directory.')
    make.add_argument('blocks', help='A token block directory (staticlm tokenize).')
    make.add_argument('tokenizer')
    make.add_argument('--start', type=int, default=-40000, help='First block; negative counts from the end.')
    make.add_argument('--count', type=int, default=5000)
    make.add_argument('--prompt', type=int, default=64)
    make.add_argument('--new', type=int, default=256)
    make.add_argument('--out', type=Path, required=True)
    draw = commands.add_parser('sample', help='Continue the prompts with a model.')
    draw.add_argument('model')
    draw.add_argument('--prompts', type=Path, required=True)
    draw.add_argument('--out', type=Path, required=True)
    draw.add_argument('--new_tokens', type=int, help="The prompt file's continuation length; refused if another.")
    draw.add_argument('--tau', type=float, default=0.9)
    draw.add_argument('--calls', type=int, help='Calls per block in place of tau.')
    draw.add_argument(
        '--by', choices=('sample', 'max'), default='sample', help='The confidence of block_sampler.Commit.'
    )
    draw.add_argument('--temperature', type=float, default=1.0)
    draw.add_argument('--top_p', type=float, default=1.0)
    draw.add_argument('--seed', type=int, default=0)
    draw.add_argument('--batch', type=int, default=64)
    draw.add_argument('--device', default='cpu')
    judge = commands.add_parser('score', help='Score samples against their references.')
    judge.add_argument('samples', type=Path)
    judge.add_argument('tokenizer', help='The tokenizer of the samples (the model directory).')
    judge.add_argument('--judge', help='A Hugging Face causal LM, such as gpt2-large.')
    judge.add_argument('--family_judge', help='A causal StaticLM of the same tokenizer.')
    judge.add_argument('--device', default='cpu')
    judge.add_argument(
        '--postprocess',
        metavar='MODULE:FUNCTION',
        help='function(prompt, continuation) -> str, of your own or staticlm.truecasing:restore_case, imported as '
        'staticlm serve imports it, applied to the continuation of every sample and reference, and as '
        "function('', prompt) to the judge's prompts, before the judge and MAUVE read them. The scores on tokens do "
        'not change. Scores with a function are not comparable with scores without one.',
    )
    args = parser.parse_args(argv)
    {'prompts': prompts, 'sample': sample, 'score': score}[args.command](args)


if __name__ == '__main__':
    main()
