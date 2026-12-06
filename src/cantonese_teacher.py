"""cantonese_teacher.py — LLM-written written-Cantonese examples for the 27 zero-data characters
(notes/prereg_cantonese.md). Qwen2.5-32B-Instruct, greedy, one prompt per character with its dictionary text and Jyutping;
parsing, character check and the 12-character leak guard (Chinese side, against Cantonese and Taiwanese-Mandarin
FLORES+ dev/devtest) are the pilot's (llm_teacher_data). Each kept sentence is also scored for written-Cantonese vs
Mandarin markers (amendment 1; reported, not filtered).
Outputs: data/cantonese_teacher_raw.jsonl, data/cantonese_teacher_pairs.jsonl, results/cantonese/teacher_stats.json.
Usage: PYTHONPATH=src python src/cantonese_teacher.py [--n 20] [--batch 8]"""
import argparse
import json
import zipfile
from pathlib import Path

from cantonese import ZERO_CHARS, dictionary_text, jyutping_plain, parse_cccanto, register_score
from llm_teacher_data import filter_pairs, ngrams, parse_pairs

ROOT = Path(__file__).resolve().parent.parent
TEACHER = 'Qwen/Qwen2.5-32B-Instruct'
PROMPT = ('You are helping build Cantonese-English training data.\n'
          'Character: {ch}\nJyutping: {jy}\nDictionary entry: {gloss}\n\n'
          'Write {n} different, natural sentences in written Cantonese (Hong Kong usage, traditional characters, e.g. using '
          '係/嘅/唔/咗 where natural) that each use the character {ch}, preferably inside a common word, covering its main '
          'senses and varied topics. Give a faithful English translation of each. Answer with only a JSON list of {n} '
          'objects with keys "zh" and "en".')


def load_dicts():
    canto = parse_cccanto(zipfile.ZipFile(ROOT / 'data' / 'cccanto_dl' / 'cccanto-170202.zip').read('cccanto-webdist.txt').decode('utf-8').splitlines())
    import content_words as CW
    ced = dict(CW.load_cedict('simp')); ced.update(CW.load_cedict('hant'))
    return canto, ced


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=20); ap.add_argument('--batch', type=int, default=8); a = ap.parse_args()
    import torch
    from pypinyin import Style, pinyin
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import unk_embedding_init as U
    canto, ced = load_dicts()
    leak = set()
    for v in ['yue', 'cmn']:
        leak |= set().union(*(ngrams(z) for z in U.load_hant(v).zh))
    raw_f, pairs_f = ROOT / 'data' / 'cantonese_teacher_raw.jsonl', ROOT / 'data' / 'cantonese_teacher_pairs.jsonl'
    done = {json.loads(l)['char'] for l in open(raw_f, encoding='utf-8')} if raw_f.exists() else set()
    todo = [c for c in ZERO_CHARS if c not in done]
    tok = AutoTokenizer.from_pretrained(TEACHER, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(TEACHER, dtype=torch.bfloat16, device_map='cuda').eval()
    for i in range(0, len(todo), a.batch):
        batch = todo[i:i + a.batch]
        prompts = []
        for c in batch:
            text, _ = dictionary_text(c, canto, ced)
            jy = jyutping_plain(c, canto) or ' / '.join(pinyin(c, style=Style.TONE)[0])
            prompts.append(tok.apply_chat_template([{'role': 'user', 'content': PROMPT.format(ch=c, jy=jy, gloss=text or '(no dictionary entry)', n=a.n)}],
                                                   tokenize=False, add_generation_prompt=True))
        enc = tok(prompts, return_tensors='pt', padding=True).to('cuda')
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=2400, do_sample=False, pad_token_id=tok.eos_token_id)
        outs = tok.batch_decode(g[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
        with open(raw_f, 'a', encoding='utf-8') as fr, open(pairs_f, 'a', encoding='utf-8') as fp:
            for c, o in zip(batch, outs):
                kept, _ = filter_pairs(c, parse_pairs(o), leak)
                fr.write(json.dumps({'char': c, 'raw': o}, ensure_ascii=False) + '\n')
                for r, (zh, en) in enumerate(kept):
                    yc, mc = register_score(zh)
                    fp.write(json.dumps({'char': c, 'rank': r, 'zh': zh, 'en': en, 'canto_markers': yc, 'mandarin_markers': mc}, ensure_ascii=False) + '\n')
        print(f'{i + len(batch)}/{len(todo)}', flush=True)
    pairs = [json.loads(l) for l in open(pairs_f, encoding='utf-8')]
    per = {}
    for p in pairs:
        d = per.setdefault(p['char'], [0, 0]); d[0] += 1; d[1] += p['canto_markers'] > p['mandarin_markers']
    st = dict(teacher=TEACHER, chars=len(ZERO_CHARS), chars_with_pairs=len(per), kept_pairs=len(pairs),
              cantonese_register_share=sum(v[1] for v in per.values()) / max(len(pairs), 1),
              per_char={c: dict(kept=v[0], cantonese_share=v[1] / v[0]) for c, v in per.items()},
              dictionary_source={c: dictionary_text(c, canto, ced)[1] for c in ZERO_CHARS})
    (ROOT / 'results' / 'cantonese').mkdir(parents=True, exist_ok=True)
    json.dump(st, open(ROOT / 'results' / 'cantonese' / 'teacher_stats.json', 'w'), indent=1, ensure_ascii=False)
    print({k: v for k, v in st.items() if k not in ('per_char', 'dictionary_source')}, flush=True)


if __name__ == '__main__':
    main()
