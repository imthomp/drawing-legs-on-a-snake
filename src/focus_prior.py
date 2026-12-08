"""focus_prior.py — Follow-up f (notes/prereg_followup_experiments.md): a FOCUS-style prior from monolingual embeddings.
Auxiliary space: static word-piece embeddings of bert-base-chinese. Anchors: CJK characters with a pretrained NLLB row
that are single BERT tokens. Each held-out character in the BERT vocabulary gets sparsemax(cosine similarities to the
anchors) as weights over the anchors' NLLB rows, rescaled to the mean known-CJK norm; others keep the mean row.
Swapped into the zero-data model like every other prior (mean-init reproduction check as in src/zs_rich_priors.py);
predictions -> results/unk_v3_zs<sp>/<model>/zs_preds_focus_bert.json, stats -> focus_prior.json in the same directory.
Usage: PYTHONPATH=src python src/focus_prior.py --model nllb-600M --suffix _s1 [--bf16]"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
AUX = 'google-bert/bert-base-chinese'


def sparsemax(z):
    """Sparsemax of a 1-D array (Martins & Astudillo 2016): Euclidean projection onto the simplex."""
    s = np.sort(z)[::-1]; cs = np.cumsum(s); k = np.arange(1, len(z) + 1)
    kz = k[1 + k * s > cs][-1]
    tau = (cs[kz - 1] - 1) / kz
    return np.maximum(z - tau, 0)


def focus_weights(aux, anchors, chars):
    """{char: (anchor indices, weights)} for each char with an auxiliary vector; aux maps char -> vector."""
    A = np.stack([aux[a] for a in anchors]); A = A / np.linalg.norm(A, axis=1, keepdims=True)
    out = {}
    for c in chars:
        if c not in aux:
            continue
        v = aux[c] / np.linalg.norm(aux[c])
        w = sparsemax(A @ v); nz = np.nonzero(w)[0]
        out[c] = (nz, w[nz])
    return out


def bert_char_vectors():
    from safetensors import safe_open
    from huggingface_hub import snapshot_download
    d = Path(snapshot_download(AUX, allow_patterns=['vocab.txt', 'model.safetensors']))
    vocab = [line.rstrip('\n') for line in open(d / 'vocab.txt', encoding='utf-8')]
    with safe_open(str(d / 'model.safetensors'), 'pt') as f:
        W = f.get_tensor('bert.embeddings.word_embeddings.weight').float().numpy()
    return {t: W[i] for i, t in enumerate(vocab) if len(t) == 1}


def main():
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    import unk_embedding_init as U
    from heldout_chars import test_pool
    from prior_math import rescale_row
    ap = argparse.ArgumentParser(); ap.add_argument('--model', default='nllb-600M'); ap.add_argument('--bf16', action='store_true')
    ap.add_argument('--suffix', default=''); a = ap.parse_args()
    out = ROOT / 'results' / f'unk_v3_zs{a.suffix}' / a.model
    cfg = U.MODELS[a.model]; tok = AutoTokenizer.from_pretrained(cfg['id'], **cfg['tok_kw'])
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg['id']).cuda().eval()
    E0 = model.get_input_embeddings().weight.detach().float().cpu()
    vocab = tok.get_vocab(); known = {c: i for c in U.cjk_range() if (i := U.char_token_id(tok, vocab, c)) is not None}
    Z = torch.load(out / 'zs_inits.pt'); H = Z['chars']; mean_init = Z['inits']['mean']
    aux = bert_char_vectors()
    anchors = sorted(c for c in known if c in aux and c not in set(H))
    W8 = focus_weights(aux, anchors, H)
    tnorm = E0[torch.tensor(list(known.values()))].norm(dim=1).mean().item()
    AE = E0[[known[c] for c in anchors]].numpy()
    rows = mean_init.clone()
    for k, c in enumerate(H):
        if c in W8:
            idx, w = W8[c]
            rows[k] = torch.tensor(rescale_row((w[:, None] * AE[idx]).sum(0), tnorm), dtype=torch.float32)
    nnz = [len(W8[c][0]) for c in W8]
    stats = {'aux': AUX, 'anchors': len(anchors), 'heldout': len(H), 'covered': len(W8), 'coverage': len(W8) / len(H),
             'anchors_per_char_median': float(np.median(nnz)), 'anchors_per_char_max': int(max(nnz)),
             'top_anchor_examples': {c: [anchors[i] for i in W8[c][0][np.argsort(-W8[c][1])][:5]] for c in list(W8)[:20]}}
    print(stats, flush=True)
    R = torch.load(out / 'mean_cjk_newrows.pt'); start = R['start']
    model.resize_token_embeddings(start + len(R['chars'])); W = model.get_input_embeddings().weight
    with torch.no_grad():
        W[start:] = R['rows'].to(W)
    newmap = dict(zip(R['chars'], range(start, start + len(R['chars'])))); hid = torch.tensor([newmap[c] for c in H], device=W.device)
    Hs = set(H); held = test_pool('simp'); df = held[[bool(Hs & set(z)) for z in held.zh]].reset_index(drop=True)
    ref = json.load(open(out / 'zs_preds_mean.json'))['predictions']
    with torch.no_grad():
        W[hid] = mean_init.to(W)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=a.bf16):
        chk = U.translate(model, tok, list(df.zh[:50]), cfg['bos'], newmap)
    nrep = sum(x == y for x, y in zip(chk, ref[:50])); print('mean-init reproduction', nrep, '/ 50', flush=True)
    assert nrep >= 45, 'precision does not match the original zero-data evaluation'
    stats['mean_reproduction'] = nrep
    with torch.no_grad():
        W[hid] = rows.to(W)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=a.bf16):
        preds = U.translate(model, tok, list(df.zh), cfg['bos'], newmap)
    json.dump({'variant': 'focus_bert', 'predictions': preds}, open(out / 'zs_preds_focus_bert.json', 'w'), ensure_ascii=False)
    torch.save({'chars': H, 'inits': {'focus_bert': rows}}, out / 'focus_inits.pt')
    json.dump(stats, open(out / 'focus_prior.json', 'w'), indent=1, ensure_ascii=False)
    print('done', flush=True)


if __name__ == '__main__':
    main()
