"""Check one BLiMP paradigm scored through lm-evaluation-harness against the same accuracy computed by hand.

By hand: a pair counts as right when the summed log-probability of the good sentence after the token the
tokenizer puts before a text ([CLS]) exceeds that of the
bad one, from the model's logits, with nothing of lm_eval but the dataset. Usage:

    PYTHONPATH=research python research/tools/check_blimp_by_hand.py MODEL_DIR [--paradigm anaphor_gender_agreement]

Prints both accuracies and exits 1 when they differ.
"""

import argparse
import sys

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from staticlm.special_tokens import text_boundary_tokens
from staticlm_research import input_variants
from staticlm_research.downstream import TaskSpec, evaluate


def sentence_logprob(model: torch.nn.Module, ids: list[int], device: str) -> float:
    tokens = torch.tensor([ids], device=device)
    with torch.no_grad():
        logprobs = torch.log_softmax(model(tokens).logits[0].float(), dim=-1)
    return logprobs[torch.arange(len(ids) - 1), tokens[0, 1:]].sum().item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('model_name_or_path')
    parser.add_argument('--paradigm', default='anaphor_gender_agreement')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    input_variants.register()
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path).to(args.device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)

    start = text_boundary_tokens(tokenizer).start
    if start is None:
        raise SystemExit(f'the tokenizer {type(tokenizer).__name__} puts no token before a text to score after')
    pairs = load_dataset('nyu-mll/blimp', args.paradigm, split='train')
    right = 0
    for pair in pairs:
        good, bad = (
            [start, *tokenizer.encode(pair[key], add_special_tokens=False)]
            for key in ('sentence_good', 'sentence_bad')
        )
        right += sentence_logprob(model, good, args.device) > sentence_logprob(model, bad, args.device)
    by_hand = right / len(pairs)

    spec = TaskSpec(f'blimp_{args.paradigm}', 0, ('acc',))
    harness = evaluate(model, tokenizer, (spec,), bootstrap_iters=0)[spec.name]['acc']
    print(f'{args.paradigm}: {len(pairs)} pairs, by hand {by_hand:.4f}, through lm_eval {harness:.4f}')
    sys.exit(0 if abs(by_hand - harness) < 1e-9 else 1)


if __name__ == '__main__':
    main()
