"""metric_encoder_audit.py — Can the encoders inside neural MT metrics read the text they score? Same test as
unk_audit.py (a character is unreadable if tokenizing it alone gives the unknown token; letters only), applied to the
tokenizers of XLM-R (COMET-22, CometKiwi-23, xCOMET), InfoXLM (CometKiwi-22), mT5 (MetricX-23/24) and BLEURT-20,
over FLORES+ devtest. Writes results/metric_encoder_audit.csv and .json.
Usage: PYTHONPATH=src python src/metric_encoder_audit.py [FLORES_DIR]"""
import json
import sys
from pathlib import Path

from unk_audit import FLORES, audit_language, unreadable

ROOT = Path(__file__).resolve().parent.parent
ENCODERS = {'xlm-r (COMET-22, CometKiwi-23, xCOMET)': 'FacebookAI/xlm-roberta-base', 'infoxlm (CometKiwi-22)': 'microsoft/infoxlm-large',
            'mt5 (MetricX)': 'google/mt5-small', 'bleurt-20': 'lucadiliello/BLEURT-20'}


def main():
    import pandas as pd
    from transformers import AutoTokenizer
    flores = Path(sys.argv[1]) if len(sys.argv) > 1 else FLORES
    langs = {f.stem: [json.loads(l)['text'] for l in open(f, encoding='utf-8')] for f in sorted(flores.glob('*.jsonl'))}
    allchars = {c for ss in langs.values() for s in ss for c in s if not c.isspace()}
    rows = []
    for name, mid in ENCODERS.items():
        try:
            tok = AutoTokenizer.from_pretrained(mid)
        except Exception as e:  # report and continue: one missing tokenizer should not hide the others
            print(name, 'tokenizer unavailable:', type(e).__name__, e, flush=True); continue
        if tok.unk_token_id is None:
            print(name, 'has no unknown token (byte fallback or similar)', flush=True); continue
        bad = unreadable(tok, allchars)
        rows += [audit_language(ss, bad) | dict(encoder=name, lang=lang) for lang, ss in langs.items()]
        print(name, 'unreadable chars across FLORES+:', len(bad), flush=True)
    df = pd.DataFrame(rows); df.to_csv(ROOT / 'results' / 'metric_encoder_audit.csv', index=False)
    out = {}
    for name, d in df.groupby('encoder'):
        out[name] = dict(letters_ge_1pct=int((d.letter_affected_share >= .01).sum()), letters_ge_5pct=int((d.letter_affected_share >= .05).sum()),
                         worst=d.sort_values('letter_affected_share', ascending=False).head(15)[['lang', 'letter_affected_share', 'distinct_unreadable_letters', 'letter_examples']].to_dict('records'))
    json.dump(out, open(ROOT / 'results' / 'metric_encoder_audit.json', 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
