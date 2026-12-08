"""llm_generate.py — Greedy answers for a prompt file, for teachers the project venv cannot load (follow-up experiment b,
notes/prereg_followup_experiments.md). Standard library + vLLM only, so it runs in any environment with a recent vLLM.
Input: JSONL {char, prompt} (src/llm_teacher_data.py --stage prompts). Output: JSONL {char, raw}, appended; characters
already in the output are skipped, so a rerun resumes. Filtering into pairs happens back in the project venv
(src/llm_teacher_data.py --stage pairs), with the same parser and filters as the first teacher.
Usage: python src/llm_generate.py MODEL PROMPTS_JSONL RAW_JSONL [--max_tokens 2400] [--tp 1]"""
import argparse
import json
from pathlib import Path


def todo_prompts(prompts_f, raw_f):
    """Prompt rows whose character has no answer in raw_f yet, in file order."""
    done = {json.loads(l)['char'] for l in open(raw_f, encoding='utf-8')} if Path(raw_f).exists() else set()
    return [r for r in (json.loads(l) for l in open(prompts_f, encoding='utf-8')) if r['char'] not in done]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model'); ap.add_argument('prompts'); ap.add_argument('raw')
    ap.add_argument('--max_tokens', type=int, default=2400); ap.add_argument('--tp', type=int, default=1)
    ap.add_argument('--max_model_len', type=int, default=4096)
    a = ap.parse_args()
    rows = todo_prompts(a.prompts, a.raw)
    print(len(rows), 'prompts to answer', flush=True)
    if not rows:
        return
    from vllm import LLM, SamplingParams
    llm = LLM(a.model, tensor_parallel_size=a.tp, max_model_len=a.max_model_len, dtype='bfloat16', seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens)
    outs = llm.chat([[{'role': 'user', 'content': r['prompt']}] for r in rows], sp)
    with open(a.raw, 'a', encoding='utf-8') as f:
        for r, o in zip(rows, outs):
            f.write(json.dumps({'char': r['char'], 'raw': o.outputs[0].text, 'teacher': a.model}, ensure_ascii=False) + '\n')
    print('done', len(rows), flush=True)


if __name__ == '__main__':
    main()
