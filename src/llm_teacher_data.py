"""llm_teacher_data.py — LLM-written example pairs for characters with no parallel data (pre-registered:
notes/prereg_llm_teacher.md). For every held-out character of the confirmatory splits (both NLLB sizes, splits 2-3),
Qwen2.5-32B-Instruct (greedy) gets the character, its pinyin and its full CC-CEDICT entry, and writes 20 varied Chinese
sentences that use it, each with an English translation, as JSON.

Kept pairs: the Chinese contains the character; no 12-character substring shared with any sentence of the held-out
test pool (leak guard); exact duplicates removed. Output, appended per batch so a rerun resumes:
data/llm_teacher_raw.jsonl ({char, raw}) and data/llm_teacher_pairs.jsonl ({char, rank, zh, en}), plus
results/llm_teacher_stats.json.
Usage: PYTHONPATH=src python src/llm_teacher_data.py [--n 20] [--batch 8] [--limit K]"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEACHER = 'Qwen/Qwen2.5-32B-Instruct'
LEAK_N = 12
PROMPT = ('You are helping build Chinese-English training data.\n'
          'Character: {ch}\nPinyin: {py}\nDictionary entry (CC-CEDICT): {gloss}\n\n'
          'Write {n} different, natural Chinese sentences (simplified characters) that each use the character {ch}, '
          'preferably inside a common word, covering its main senses and varied topics. Give a faithful English '
          'translation of each. Answer with only a JSON list of {n} objects with keys "zh" and "en".')
PROMPT_NODICT = ('You are helping build Chinese-English training data.\n'
                 'Character: {ch}\n\n'
                 'Write {n} different, natural Chinese sentences (simplified characters) that each use the character {ch}, '
                 'preferably inside a common word, covering its main senses and varied topics. Give a faithful English '
                 'translation of each. Answer with only a JSON list of {n} objects with keys "zh" and "en".')


def make_prompt(c, n, no_dict, ced, py):
    """The teacher prompt for one character: with pinyin and the CC-CEDICT entry, or (no_dict) the character alone."""
    if no_dict:
        return PROMPT_NODICT.format(ch=c, n=n)
    return PROMPT.format(ch=c, py=py, gloss='; '.join(ced.get(c, [])) or '(no entry)', n=n)


def heldout_chars(splits=('_s1', '_s2')):
    H = set()
    for m in ['nllb-600M', 'nllb-3.3B']:
        for s in splits:
            H |= set(json.load(open(ROOT / 'data' / f'zs_heldout_chars_{m}{s}.json'))['heldout_chars'])
    return sorted(H)


def parse_pairs(text):
    """The JSON list in a model answer (tolerates code fences and surrounding prose); [] if none parses."""
    m = re.search(r'\[.*\]', text, re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [(str(d['zh']).strip(), str(d['en']).strip()) for d in items
            if isinstance(d, dict) and d.get('zh') and d.get('en')]


def ngrams(s, n=LEAK_N):
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def filter_pairs(ch, pairs, leak_grams):
    """Keep pairs whose Chinese contains ch and shares no LEAK_N-gram with the test pool; drop exact duplicates."""
    kept, seen, drops = [], set(), {'no_char': 0, 'leak': 0, 'dup': 0}
    for zh, en in pairs:
        if ch not in zh:
            drops['no_char'] += 1; continue
        if ngrams(zh) & leak_grams:
            drops['leak'] += 1; continue
        if zh in seen:
            drops['dup'] += 1; continue
        seen.add(zh); kept.append((zh, en))
    return kept, drops


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=20); ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--splits', nargs='+', default=['_s1', '_s2'], help='held-out splits whose characters need examples (done ones are skipped)')
    ap.add_argument('--no_dict', action='store_true', help='prompt with the character only (no pinyin, no dictionary entry)')
    ap.add_argument('--prefix', default='llm_teacher', help='output files data/<prefix>_raw.jsonl, _pairs.jsonl, results/<prefix>_stats.json'); a = ap.parse_args()
    import torch
    from pypinyin import Style, pinyin
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import content_words as CW
    import unk_embedding_init as U
    chars = heldout_chars(a.splits)[:a.limit]
    ced = CW.load_cedict()
    leak = set().union(*(ngrams(z) for z in U.load_heldout().zh))
    raw_f, pairs_f = ROOT / 'data' / f'{a.prefix}_raw.jsonl', ROOT / 'data' / f'{a.prefix}_pairs.jsonl'
    done = {json.loads(l)['char'] for l in open(raw_f, encoding='utf-8')} if raw_f.exists() else set()
    todo = [c for c in chars if c not in done]
    print(len(chars), 'chars,', len(todo), 'to generate', flush=True)
    tok = AutoTokenizer.from_pretrained(TEACHER, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(TEACHER, torch_dtype=torch.bfloat16, device_map='cuda').eval()
    for i in range(0, len(todo), a.batch):
        batch = todo[i:i + a.batch]
        prompts = [tok.apply_chat_template([{'role': 'user', 'content': make_prompt(
            c, a.n, a.no_dict, ced, ' / '.join(sorted(set(pinyin(c, style=Style.TONE, heteronym=True)[0]))))}],
            tokenize=False, add_generation_prompt=True) for c in batch]
        enc = tok(prompts, return_tensors='pt', padding=True).to('cuda')
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=2400, do_sample=False, pad_token_id=tok.eos_token_id)
        outs = tok.batch_decode(g[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
        with open(raw_f, 'a', encoding='utf-8') as fr, open(pairs_f, 'a', encoding='utf-8') as fp:
            for c, o in zip(batch, outs):
                kept, _ = filter_pairs(c, parse_pairs(o), leak)
                fr.write(json.dumps({'char': c, 'raw': o}, ensure_ascii=False) + '\n')
                for r, (zh, en) in enumerate(kept):
                    fp.write(json.dumps({'char': c, 'rank': r, 'zh': zh, 'en': en}, ensure_ascii=False) + '\n')
        print(f'{i + len(batch)}/{len(todo)}', flush=True)
    # statistics over everything generated so far (re-filtered from the raw answers)
    st = {'chars': 0, 'parsed_pairs': 0, 'kept_pairs': 0, 'drops': {'no_char': 0, 'leak': 0, 'dup': 0}, 'chars_with_n_kept': 0, 'chars_unparsed': 0}
    for line in open(raw_f, encoding='utf-8'):
        d = json.loads(line); p = parse_pairs(d['raw']); kept, drops = filter_pairs(d['char'], p, leak)
        st['chars'] += 1; st['parsed_pairs'] += len(p); st['kept_pairs'] += len(kept); st['chars_unparsed'] += not p
        st['chars_with_n_kept'] += len(kept) >= a.n
        for k, v in drops.items(): st['drops'][k] += v
    json.dump(st | {'teacher': TEACHER, 'n_requested': a.n, 'leak_ngram': LEAK_N}, open(ROOT / 'results' / f'{a.prefix}_stats.json', 'w'), indent=1)
    print(st, flush=True)


if __name__ == '__main__':
    main()
