"""wordsplit_power.py — Power check for the draft pre-registration w (notes/prereg_wordsplit.md), run 2026-12-10 before
deciding whether to run it. Uses only existing confirmation outputs (seeds 0-2, both judges); no new GPU work.

Emulation of w on the confirmation cells:
  - test words of a held-out character = CJK bigrams containing it in that cell's judged sentences; split at random
    (seed 0, half rounded up) into A and B; B-sentences = single-marked-character sentences whose bigrams with the
    character are all in B (the w1-w3 subset).
  - size: w has 2 cells (one per model) and 205 characters per cell; the emulation keeps one split per model (_s3) and
    subsamples its held-out characters to 205 (several draws).
For the B-subset it reports the interval half-width of synth10_prior minus prior (the w1 contrast, with synth10_prior
standing in for synth10nob_prior) under three estimators:
  share_single_run: the pre-registered one (difference of pooled recovered shares, seed-aware, one seed per run);
  points_single_run: difference of judged-correct rates in points, mean over cells, seed-aware;
  points_seed_mean: the same averaged over the three seeds inside each resample (interval for the 3-seed mean).
Expected effect: the same contrasts on the "new" sentences of results/context_split.json (examples never contain them).
Writes results/wordsplit_power.json. Usage: PYTHONPATH=src python src/wordsplit_power.py"""
import json
from pathlib import Path

import numpy as np

from context_split import MARK, bigrams, examples, label, sources
from recovered_ci import JUDGES, ci
from seeds_analyze import MODELS, SETS, cells_for

ROOT = Path(__file__).resolve().parent.parent
N_CHARS, B = 205, 2000
A, P = 'synth10_prior', 'gm_full_ctx_py'


def b_mask(srcs, rng):
    """Random A/B split of each character's bigrams; True for B-sentences."""
    words = {}
    for s in srcs:
        m = set(MARK.findall(s))
        if len(m) == 1:
            c = m.pop()
            words.setdefault(c, set()).update(bigrams(s, c))
    side = {}
    for c, ws in words.items():
        ws = sorted(ws)
        perm = rng.permutation(len(ws))
        nb = (len(ws) + 1) // 2
        for k, i in enumerate(perm):
            side[ws[i]] = 'B' if k < nb else 'A'
    out = []
    for s in srcs:
        m = set(MARK.findall(s))
        if len(m) != 1:
            out.append(False); continue
        c = m.pop()
        g = bigrams(s, c)
        out.append(bool(g) and all(side[x] == 'B' for x in g))
    return np.array(out)


def resample(cells, systems, rng, n=B):
    """Per cell {system: (n x seeds) resampled rates}, shared character draw (as seeds_analyze.seed_aware)."""
    keys = sorted(set().union(*[set(c['clusters']) for c in cells]))
    pos = {k: i for i, k in enumerate(keys)}
    W = rng.multinomial(len(keys), np.full(len(keys), 1 / len(keys)), size=n).astype(float)
    out = []
    for c in cells:
        cl = np.asarray(c['clusters']); labels = sorted(set(cl.tolist()))
        Wg = W[:, [pos[k] for k in labels]]
        den = Wg @ np.array([np.sum(cl == k) for k in labels])
        out.append({s: np.stack([Wg @ np.array([ok[s][cl == k].sum() for k in labels]) for ok in c['ok']], 1) / den[:, None]
                    for s in systems})
    return out


def halfwidths(cells, systems, rng):
    rs = resample(cells, systems, rng)
    n, k = rs[0][A].shape
    pick = {r: rng.integers(0, k, n) for r in ['zs', 'few50', 'synth']}
    single = [{'mean': r['mean'][np.arange(n), pick['zs']], P: r[P][np.arange(n), pick['zs']],
               'full50': r['full50'][np.arange(n), pick['few50']], A: r[A][np.arange(n), pick['synth']]} for r in rs]
    gain = sum(r['full50'] - r['mean'] for r in single)
    share = sum(r[A] - r[P] for r in single) / gain
    pts1 = np.mean([r[A] - r[P] for r in single], 0)
    ptsm = np.mean([r[A].mean(1) - r[P].mean(1) for r in rs], 0)
    hw = lambda x: (lambda c: (c[1] - c[0]) / 2)(ci(x))  # noqa: E731
    return {'share_single_run': hw(share), 'points_single_run': hw(pts1), 'points_seed_mean': hw(ptsm)}


def sub(cell, mask):
    return {'ok': [{s: v[mask] for s, v in ok.items()} for ok in cell['ok']],
            'clusters': [k for k, keep in zip(cell['clusters'], mask) if keep]}


def main():
    sps, _, systems = SETS['confirmation']
    systems = [s for s in systems if s != 'synth20_prior']
    out = {'judges': {}}
    for j, jt in JUDGES.items():
        cells = cells_for('confirmation', jt)  # order: model x split
        srcs = [sources(m, sp) for m in MODELS for sp in sps]
        R = {'new_effect': {}, 'w_size': []}
        # expected effect on never-shown words (all 4 cells, all characters)
        labs = []
        for m in MODELS:
            for sp in sps:
                ex = examples(m, sp)
                labs.append(np.array([bool(lab) and lab[0] == 'new' for lab in (label(s, ex, set()) for s in sources(m, sp))]))
        nc = [sub(c, L) for c, L in zip(cells, labs)]
        rs = resample(nc, systems, np.random.default_rng(0))
        R['new_effect'] = {
            'points_seed_mean': float(np.mean([c['ok'][i][A].mean() - c['ok'][i][P].mean() for c in nc for i in range(3)])),
            'gain_full50_minus_mean_points': float(np.mean([c['ok'][i]['full50'].mean() - c['ok'][i]['mean'].mean() for c in nc for i in range(3)])),
            'points_seed_mean_ci': ci(np.mean([r[A].mean(1) - r[P].mean(1) for r in rs], 0)),
            'n_sentences': int(sum(L.sum() for L in labs))}
        # w-sized emulation: _s3 cells only (one per model), 205 characters, B-sentences
        for draw in range(5):
            rng = np.random.default_rng(draw)
            wc, nb = [], 0
            for ci_, (m, sp) in enumerate([(m, sp) for m in MODELS for sp in sps]):
                if sp != '_s3':
                    continue
                c, s_ = cells[ci_], srcs[ci_]
                chars = sorted(set(c['clusters']))
                keep = set(rng.choice(chars, size=min(N_CHARS, len(chars)), replace=False).tolist())
                mask = b_mask(s_, rng) & np.array([k in keep for k in c['clusters']])
                nb += int(mask.sum())
                wc.append(sub(c, mask))
            R['w_size'].append({'n_b_sentences': nb} | halfwidths(wc, systems, rng))
        # for comparison: same estimators on all 4 confirmation cells' "new" sentences
        R['new_4cells_halfwidths'] = halfwidths(nc, systems, np.random.default_rng(0))
        out['judges'][j] = R
    (ROOT / 'results' / 'wordsplit_power.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
