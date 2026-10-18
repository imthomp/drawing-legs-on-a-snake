"""init_fidelity.py — How close does each zero-data initialization start to the embedding the character learns when it
does have data? Target: the held-out characters' rows in the full frozen fix (results/unk_v3_rows/<m>/mean_cjk_newrows.pt,
trained with all their mined pairs). For each prior (results/unk_v3_zs/<m>/zs_inits.pt): mean cosine to the trained row,
and the cosine of the prior's offset from the shared mean init with the trained row's offset from it (the direction
training moved the row; the mean init itself has no offset). Output: results/init_fidelity.csv"""
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
rows = []
for m in ['nllb-600M', 'nllb-1.3B', 'nllb-3.3B']:
    Z = torch.load(ROOT / 'results' / 'unk_v3_zs' / m / 'zs_inits.pt')
    fp = ROOT / 'results' / 'unk_v3_rows' / m / 'mean_cjk_newrows.pt'
    if not fp.exists(): continue
    F = torch.load(fp); pos = {c: i for i, c in enumerate(F['chars'])}
    H = [c for c in Z['chars'] if c in pos]; idx = [Z['chars'].index(c) for c in H]
    T = F['rows'][[pos[c] for c in H]].float()
    M = Z['inits']['mean'][idx].float()
    cos = torch.nn.functional.cosine_similarity
    for v, X in Z['inits'].items():
        X = X[idx].float()
        rows.append(dict(model=m, init=v, n=len(H), cos_trained=cos(X, T, dim=1).mean().item(),
                         cos_offset=(cos(X - M, T - M, dim=1).nan_to_num().mean().item() if v != 'mean' else float('nan'))))
out = pd.DataFrame(rows); out.to_csv(ROOT / 'results' / 'init_fidelity.csv', index=False)
print(out.pivot_table(index='init', columns='model', values=['cos_trained', 'cos_offset']).round(3).to_string())

# Control for the shared drift: every trained row moves in a common direction from the mean init, and a ridge predictor
# fit on trained rows learns that direction through its intercept. Compare each prior with the centroid of the OTHER
# characters' trained rows in the zero-data fix, and measure character-specific alignment after removing the drift.
rows2 = []
for m in ['nllb-600M', 'nllb-3.3B']:
    Z = torch.load(ROOT / 'results' / 'unk_v3_zs' / m / 'zs_inits.pt'); F = torch.load(ROOT / 'results' / 'unk_v3_rows' / m / 'mean_cjk_newrows.pt')
    Rz = torch.load(ROOT / 'results' / 'unk_v3_zs' / m / 'mean_cjk_newrows.pt')
    pos = {c: i for i, c in enumerate(F['chars'])}; H = [c for c in Z['chars'] if c in pos]; idx = [Z['chars'].index(c) for c in H]
    T = F['rows'][[pos[c] for c in H]].float(); M = Z['inits']['mean'][idx].float()
    Hs = set(Z['chars']); trained = [i for i, c in enumerate(Rz['chars']) if c not in Hs and not torch.allclose(Rz['rows'][i].float(), M[0], atol=1e-4)]
    d = (Rz['rows'][trained].float() - M[0]).mean(0)               # shared drift of trained rows in the zero-data fix
    cos = torch.nn.functional.cosine_similarity
    rows2.append(dict(model=m, init='trained_centroid (control)', cos_offset=cos((M + d) - M, T - M, dim=1).mean().item(), cos_specific=float('nan')))
    for v, X in Z['inits'].items():
        if v == 'mean': continue
        X = X[idx].float(); off = X - M
        # component of the prior's offset orthogonal to the drift, vs the trained offset orthogonal to the drift
        u = d / d.norm(); po = off - (off @ u)[:, None] * u; to = (T - M) - ((T - M) @ u)[:, None] * u
        rows2.append(dict(model=m, init=v, cos_offset=cos(off, T - M, dim=1).mean().item(), cos_specific=cos(po, to, dim=1).nan_to_num().mean().item(),
                          cos_specific_shuffled=cos(po[torch.randperm(len(po), generator=torch.Generator().manual_seed(0))], to, dim=1).nan_to_num().mean().item()))
o2 = pd.DataFrame(rows2); o2.to_csv(ROOT / 'results' / 'init_fidelity_drift.csv', index=False)
print(o2.round(3).to_string(index=False))
