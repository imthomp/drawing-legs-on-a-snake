"""heldout_exclusions.py — write data/heldout_in_wmt19_train.txt: held-out-pool Chinese sentences that occur in WMT19 train."""
from pathlib import Path
from datasets import load_dataset
import unk_embedding_init as U
ROOT = Path(__file__).resolve().parent.parent
excl = ROOT / 'data' / 'heldout_in_wmt19_train.txt'
if excl.exists(): excl.unlink()
want = {s.strip() for s in U.load_heldout().zh}
hit = set()
for b in load_dataset('wmt19', 'zh-en', split='train').iter(batch_size=200_000):
    hit |= {tr['zh'].strip() for tr in b['translation']} & want
excl.write_text(''.join(h + '\n' for h in sorted(hit)), encoding='utf-8')
print(len(want), 'held-out sentences;', len(hit), 'found in WMT19 train and excluded')
