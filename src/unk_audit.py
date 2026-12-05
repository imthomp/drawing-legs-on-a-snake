"""unk_audit.py — Breadth audit: how much input do closed-vocabulary MT models silently fail to read, per language?
FLORES+ devtest (all languages present in FLORES_DIR), tokenizers of NLLB-200 (all sizes share one), M2M-100 1.2B,
MADLAD-400 3B and mBART-50. A character is unreadable for a model if tokenizing it alone yields the unknown token
(the paper's test). Per model x language: share of sentences with >=1 unreadable character, unreadable characters per
1,000 non-space characters, number of distinct unreadable characters (with examples), and, for NLLB, whether the
language is one of its 200. Writes results/unk_audit.csv and results/unk_audit.json.
Usage: PYTHONPATH=src python src/unk_audit.py [FLORES_DIR]"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FLORES = Path(sys.argv[1] if len(sys.argv) > 1 else '/nobackup/autodelete/usr/it238/flores_plus/devtest')
MODELS = {'nllb-200': 'facebook/nllb-200-distilled-600M', 'm2m100-1.2B': 'facebook/m2m100_1.2B',
          'madlad-3b': 'google/madlad400-3b-mt', 'mbart-50': 'facebook/mbart-large-50-many-to-many-mmt'}


def unreadable(tok, chars):
    """The subset of chars that the tokenizer maps to its unknown token when tokenized alone."""
    unk = tok.unk_token_id
    return {c for c in chars if unk in tok(c, add_special_tokens=False)['input_ids']}


def audit_language(sentences, bad):
    """Per-language statistics given the set of unreadable characters."""
    chars = [c for s in sentences for c in s if not c.isspace()]
    hit = [c for c in chars if c in bad]
    return dict(n_sent=len(sentences), affected_share=sum(bool(set(s) & bad) for s in sentences) / max(len(sentences), 1),
                unk_per_1k_chars=1000 * len(hit) / max(len(chars), 1), distinct_unreadable=len(set(hit)),
                examples=''.join(sorted(set(hit))[:20]))


def main():
    from transformers import AutoTokenizer
    langs = {}
    for f in sorted(FLORES.glob('*.jsonl')):
        langs[f.stem] = [json.loads(l)['text'] for l in open(f, encoding='utf-8')]
    rows = []
    for name, mid in MODELS.items():
        tok = AutoTokenizer.from_pretrained(mid)
        nllb_langs = set(getattr(tok, 'additional_special_tokens', []) or []) if name == 'nllb-200' else set()
        allchars = {c for ss in langs.values() for s in ss for c in s if not c.isspace()}
        bad = unreadable(tok, allchars)
        for lang, ss in langs.items():
            r = audit_language(ss, bad) | dict(model=name, lang=lang)
            if name == 'nllb-200':
                r['nllb_supported'] = lang in nllb_langs
            rows.append(r)
        print(name, 'unreadable chars across FLORES+:', len(bad), flush=True)
    import pandas as pd
    df = pd.DataFrame(rows); df.to_csv(ROOT / 'results' / 'unk_audit.csv', index=False)
    summ = {}
    for name in MODELS:
        d = df[df.model == name]
        summ[name] = dict(n_langs=int(len(d)),
                          langs_ge_5pct=int((d.affected_share >= .05).sum()), langs_ge_20pct=int((d.affected_share >= .20).sum()),
                          worst=d.sort_values('affected_share', ascending=False).head(15)[['lang', 'affected_share', 'distinct_unreadable', 'examples']].to_dict('records'))
        if name == 'nllb-200':
            s = d[d.nllb_supported]
            summ[name] |= dict(n_supported=int(len(s)), supported_ge_5pct=int((s.affected_share >= .05).sum()),
                               supported_worst=s.sort_values('affected_share', ascending=False).head(15)[['lang', 'affected_share', 'distinct_unreadable', 'examples']].to_dict('records'))
    json.dump(summ, open(ROOT / 'results' / 'unk_audit.json', 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if 'worst' not in kk} for k, v in summ.items()}, indent=1))


if __name__ == '__main__':
    main()
