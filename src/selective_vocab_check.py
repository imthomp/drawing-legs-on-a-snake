"""selective_vocab_check.py — Are the radical components used by selective_radicals themselves in each model's vocabulary?
For every CJK char a model maps to <unk>, decompose (depth 1, as in finetune_experiment_v8.radical_units) and check each
component. Also reports usage-weighted figures over the held-out affected pool. Output: results/selective_vocab_check.json"""
import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

import unk_embedding_init as U
from encoder import LinguisticEncoder

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
ENC = LinguisticEncoder(ids_path=str(DATA / 'ids.txt'), wubi_path=str(DATA / 'wubi.txt'),
                        cangjie_path=str(DATA / 'cangjie.txt'))


def units(ch):
    return ENC.to_radicals(ch).split() or [ch]


def main():
    held = U.load_heldout()
    out = {}
    for mk in ['nllb-600M', 'opus-mt', 'm2m100-1.2B']:
        cfg = U.MODELS[mk]
        tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
        unk = tok.unk_token_id
        isunk = lambda s: unk in tok(s, add_special_tokens=False)['input_ids']
        oov = {c for c in U.cjk_range() if isunk(c)}
        nodec = sum(units(c) == [c] for c in oov)
        comps = {c: units(c) for c in oov}
        allc = [u for v in comps.values() for u in v if v != [u]]
        unk_comp = {u for u in set(allc) if isunk(u)}
        some_unk = sum(any(u in unk_comp for u in v) or v == [c] for c, v in comps.items())
        all_unk = sum(all(u in unk_comp for u in v) or v == [c] for c, v in comps.items())
        use = Counter(c for z in held.zh for c in z if c in oov)
        tot = sum(use.values())
        w_some = sum(n for c, n in use.items() if any(u in unk_comp for u in comps[c]) or comps[c] == [c]) / tot
        w_all = sum(n for c, n in use.items() if all(u in unk_comp for u in comps[c]) or comps[c] == [c]) / tot
        out[mk] = dict(oov_chars=len(oov), no_decomposition=nodec, distinct_components=len(set(allc)),
                       components_unk=len(unk_comp), chars_with_any_unk_component=some_unk,
                       chars_all_components_unk=all_unk, heldout_occurrences=tot,
                       heldout_share_any_unk=w_some, heldout_share_all_unk=w_all)
        print(mk, out[mk], flush=True)
    json.dump(out, open(ROOT / 'results' / 'selective_vocab_check.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
