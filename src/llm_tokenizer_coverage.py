"""llm_tokenizer_coverage.py — Do LLM tokenizers have NLLB's unknown-character gap?
For each tokenizer: <unk> rate over CJK URO+ExtA, and how NLLB-unknown characters in the newstest sample are encoded.
Output: results/llm_tokenizer_coverage.json"""
import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

import unk_embedding_init as U

ROOT = Path(__file__).resolve().parent.parent
LLMS = {'Qwen2.5': 'Qwen/Qwen2.5-0.5B-Instruct', 'Llama-3.1': 'meta-llama/Llama-3.1-8B-Instruct',
        'Aya-Expanse': 'CohereForAI/aya-expanse-8b', 'Gemma': 'google/gemma-7b', 'Mistral': 'mistralai/Mistral-7B-v0.1'}

nt = AutoTokenizer.from_pretrained(U.MODELS['nllb-600M']['id'], **U.MODELS['nllb-600M']['tok_kw'])
cjk = U.cjk_range()
nllb_unk = {c for c in cjk if nt.unk_token_id in nt(c, add_special_tokens=False)['input_ids']}
news = U.load_eval_sets()['newstest']['zh'].tolist()
occ = Counter(c for s in news for c in s if c in nllb_unk)
out = {'nllb_unknown_occurrences_newstest': sum(occ.values())}
for name, mid in LLMS.items():
    t = AutoTokenizer.from_pretrained(mid)
    n = {c: t(c, add_special_tokens=False)['input_ids'] for c in cjk}
    unk = t.unk_token_id
    out[name] = dict(cjk_single_token=sum(len(v) == 1 for v in n.values()),
                     cjk_unk=sum(unk is not None and unk in v for v in n.values()),
                     nllb_unknown_occ_split=sum(k for c, k in occ.items() if len(n[c]) > 1))
    print(name, out[name], flush=True)
json.dump(out, open(ROOT / 'results' / 'llm_tokenizer_coverage.json', 'w'), indent=1)
