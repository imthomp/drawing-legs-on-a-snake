"""citation_audit.py — Check every bibliography entry cited in latex/main.tex against an authoritative record:
ACL Anthology .bib (url), Crossref (doi, or title search), or the arXiv API (eprint). Compares normalized title, year,
and first-author surname. Writes audit/citation_audit.md."""
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
bib = (ROOT / 'latex' / 'custom.bib').read_text(encoding='utf-8')
CITE = re.compile(r'\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}')


def cited_keys(tex_files):
    """Citation keys used in the given LaTeX files (\\cite, \\citep, \\citet, \\citealp, ... with optional [..] args)."""
    keys = []
    for f in tex_files:
        for m in CITE.finditer(Path(f).read_text(encoding='utf-8')):
            keys += [k.strip() for k in m.group(1).split(',') if k.strip()]
    return list(dict.fromkeys(keys))


# keys: one per line from a file given on the command line, else read from the paper source itself
cited = ([l.strip() for l in open(sys.argv[1]) if l.strip()] if len(sys.argv) > 1
         else cited_keys(sorted((ROOT / 'latex').glob('*.tex'))))


def entries(text):
    out = {}
    for m in re.finditer(r'@(\w+)\s*\{\s*([^,\s]+)\s*,', text):
        start = m.end(); depth = 1; i = start
        while depth and i < len(text):
            depth += {'{': 1, '}': -1}.get(text[i], 0); i += 1
        body = text[start:i - 1]
        f = {}
        for fm in re.finditer(r'(\w+)\s*=\s*', body):
            j = fm.end()
            if body[j] == '{':
                d, k = 1, j + 1
                while d and k < len(body): d += {'{': 1, '}': -1}.get(body[k], 0); k += 1
                f[fm.group(1).lower()] = body[j + 1:k - 1]
            elif body[j] == '"':
                k = body.index('"', j + 1); f[fm.group(1).lower()] = body[j + 1:k]
            else:
                f[fm.group(1).lower()] = re.match(r'[^,\n]*', body[j:]).group(0).strip()
        out[m.group(2)] = f
    return out


def norm(t): return re.sub(r'[^a-z0-9]', '', re.sub(r'\\[a-z]+|[{}]', '', (t or '').lower()))
def surname(a):
    a = re.sub(r'[{}]', '', (a or '').split(' and ')[0]).strip()
    return norm(a.split(',')[0] if ',' in a else a.split()[-1] if a.split() else a)


def get(url, tries=6):
    for t in range(tries):  # Crossref rate-limits bursts (HTTP 429): back off and retry
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'citation-audit/1.0 (research script)'})
            with urllib.request.urlopen(req, timeout=30) as r: return r.read().decode('utf-8', 'replace')
        except urllib.error.HTTPError as ex:
            if ex.code != 429 or t == tries - 1: raise
            time.sleep(5 * (t + 1))


E_ = entries(bib); rows = []
for k in cited:
    e = E_.get(k)
    if e is None: rows.append((k, 'MISSING FROM BIB', '')); continue
    title, year, auth = e.get('title'), e.get('year'), e.get('author')
    src, rt, ry, ra = '', None, None, None
    try:
        if 'aclanthology.org' in e.get('url', ''):
            u = e['url'].rstrip('/') + '.bib'; src = u
            r = entries(get(u)); r = next(iter(r.values()))
            rt, ry, ra = r.get('title'), r.get('year'), r.get('author')
        elif e.get('eprint') or 'arxiv' in (e.get('journal', '') + e.get('howpublished', '')).lower():
            aid = e.get('eprint') or re.search(r'(\d{4}\.\d{4,5})', e.get('journal', '') + e.get('howpublished', '')).group(1)
            src = f'arXiv:{aid}'; x = get(f'https://export.arxiv.org/api/query?id_list={aid}')
            rt = re.findall(r'<title>(.*?)</title>', x, re.S)[1]; ry = re.search(r'<published>(\d{4})', x).group(1)
            ra = re.search(r'<name>(.*?)</name>', x).group(1)
        else:
            q = e.get('doi')
            if q:
                src = f'doi:{q}'; j = json.loads(get('https://api.crossref.org/works/' + urllib.parse.quote(q)))['message']
            else:
                src = 'crossref title search'
                j = json.loads(get('https://api.crossref.org/works?rows=1&query.bibliographic=' + urllib.parse.quote(re.sub(r'[{}]', '', title or ''))))['message']['items'][0]
            rt = (j.get('title') or [''])[0]; ry = str((j.get('issued', {}).get('date-parts') or [[None]])[0][0])
            ra = (j.get('author') or [{}])[0].get('family', '')
    except Exception as ex:
        rows.append((k, f'LOOKUP FAILED ({type(ex).__name__})', src)); continue
    probs = []
    if norm(rt) != norm(title): probs.append(f'title: bib "{title}" vs source "{(rt or "").strip()}"')
    if ry and year and str(ry) != str(year) and not (src.startswith('arXiv') and int(year) >= int(ry)): probs.append(f'year: bib {year} vs source {ry}')
    if ra and surname(ra) and surname(auth) != surname(ra) and not auth.startswith('{'): probs.append(f'first author: bib "{surname(auth)}" vs source "{surname(ra)}"')
    rows.append((k, 'OK' if not probs else 'CHECK: ' + '; '.join(probs), src))
    time.sleep(2)
lines = ['# Citation audit', '', '| key | result | source |', '|---|---|---|'] + [f'| {k} | {r} | {s} |' for k, r, s in rows]
(ROOT / 'audit' / 'citation_audit.md').write_text('\n'.join(lines) + '\n')
print('\n'.join(f'{k:36s} {r[:160]}  [{s}]' for k, r, s in rows))
