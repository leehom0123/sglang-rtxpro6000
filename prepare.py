"""Rebuild the exact token streams in cases.jsonl, using local LongBench files."""

import json
import random
import sys
import zipfile
from array import array
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True)
out = Path('inputs')
out.mkdir(exist_ok=True)
assert sys.byteorder == 'little' and array('I').itemsize == 4


def enc(text):
    return tok.encode(text, add_special_tokens=False)


def chat(text, thinking=False):
    return tok.apply_chat_template([dict(role='user', content=text)], tokenize=False,
                                   enable_thinking=thinking, add_generation_prompt=True)


marker = 'ZZZ_DOCUMENT_SPLIT_92813'
left, right = map(enc, chat(marker).split(marker))
start, end = map(enc, chat(marker, True).split(marker))
assert end[-2:] == [248068, 198] and tok.convert_tokens_to_ids('</think>') == 248069


def checked(path, digest):
    f = Path(path)
    assert sha256(f.read_bytes()).hexdigest() == digest, path
    return f


z = zipfile.ZipFile(checked('longbench.zip', 'cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64'))
prompts = json.loads(checked('lb-prompts.json', '56d22ad4f382169c2b8a11ff4c982a4a1bea096c8152b0f0b85b64686b157c30').read_bytes())
template = Path('0shot.txt').read_text(encoding='utf8').strip()
cases = list(map(json.loads, Path('cases.jsonl').read_bytes().splitlines()))
v2_ids = {q['id'] for q in cases if q['task'].startswith('v2-')}
source = checked('longbench-v2.json', '15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2')
v2 = {r['_id']: r for r in json.loads(source.read_bytes()) if r['_id'] in v2_ids}


@lru_cache(None)
def rows(task):
    data = list(map(json.loads, z.read('data/' + task + '.jsonl').splitlines()))
    random.Random(246).shuffle(data)
    return data


@lru_cache(None)
def background(lang):
    ids = []
    short = None
    for row in rows('multifieldqa_' + lang)[20:] + rows('passage_retrieval_' + lang)[20:]:
        ids.extend(enc(row['context'] + '\n\n'))
        if short is None and len(ids) > 900000:
            short = ids[:]
        if len(ids) > 1800000:
            break
    return short or ids, ids


def synthetic(q):
    key = q['id']
    lang, length, task, j = key.split('-')
    length, j = int(length), int(j)
    corpus = background(lang)[length == 1000000]
    zh = lang == 'zh'
    rng = random.Random(key)
    values = rng.sample(range(100000, 1000000), 200)
    if task == 'nll':
        pos = rng.randrange(len(corpus) - length)
        return corpus[pos:pos + length]
    facts = []
    if task in ('single', 'multi'):
        n = 1 if task == 'single' else [4, 8, 16][j]
        for i, k in enumerate(rng.sample(range(1000, 9999), n)):
            facts.append(f'项目 P{k} 的验收码为 {values[i]}。' if zh else
                         f'Project P{k} has approval code {values[i]}.')
        gold = values[:n]
    elif task == 'similar':
        gold = [values[i] for i in rng.sample(range(80), 3)]
        for i in range(80):
            facts.append(f'订单 A8736{i:02} 初审 {values[i+80]}，终审 {values[i]}。' if zh else
                         f'Order A8736{i:02} preliminary {values[i+80]}, final {values[i]}.')
    else:
        for i in range(0, 40, 5):
            for h in range(j + 2):
                a, b = values[i + h:i + h + 2]
                if task == 'chain':
                    facts.append(f'节点 {a} 指向 {b}。' if zh else f'Node {a} points to {b}.')
                else:
                    assert task == 'code'
                    facts.append(f'def f{a}(): return ' + (str(b) if h == j + 1 else f'f{b}()'))
        gold = [values[j + 2]]
    assert list(map(str, gold)) == q['gold']
    prefix, suffix = map(enc, chat(key + '\n' + marker + '\n' + q['question']).split(marker))
    chunks = [enc('\n' + f + '\n') for f in facts]
    # The final questions took more tokens. Restore the original background
    # length for the seeded placements, then apply the recorded filler cuts.
    space = length + sum(size for _, size in q['filler_cuts'])
    space -= len(prefix) + len(suffix) + sum(map(len, chunks))
    offset = rng.randrange(len(corpus) - space)
    depths = ([0.05, 0.25, 0.5, 0.75, 0.95][j:j+1] if task == 'single'
              else [(i + 0.5) / len(chunks) for i in range(len(chunks))])
    rng.shuffle(depths)
    ids = prefix[:]
    prev = 0
    for depth, chunk in sorted(zip(depths, chunks)):
        pos = int(space * depth)
        ids += corpus[offset + prev:offset + pos] + chunk
        prev = pos
    ids += corpus[offset + prev:offset + space]
    for pos, size in q['filler_cuts']:
        del ids[pos:pos + size]
    return ids + suffix


def build(q):
    if 'source' in q:
        r = next(r for r in rows(q['task']) if r['_id'] == q['source'])
        ids = enc(chat(prompts[q['task']].format(**r)))
        q['gold'] = r['answers']
    elif q['id'] in v2:
        r = v2[q['id']]
        text = template.replace('$DOC$', r['context'].strip()).replace('$Q$', r['question'].strip())
        for c in 'ABCD':
            text = text.replace('$C_' + c + '$', r['choice_' + c].strip())
        ids = enc(chat(text))
        q['gold'] = [r['answer']]
    else:
        ids = synthetic(q)
    if q['task'] != 'nll':
        assert ids[:len(left)] == left and ids[-len(right):] == right
        ids = start + ids[len(left):-len(right)] + end
    for pos, size in reversed(q.get('background_cuts', [])):
        del ids[pos:pos + size]
    return array('I', ids).tobytes()


assert len(cases) == len({q['id'] for q in cases}) == 352
for q in cases:
    data = build(q)
    assert len(data) == 4 * q['n'] and sha256(data).hexdigest() == q['sha256'], q['id']
    (out / (q['id'] + '.bin')).write_bytes(data)
(out / 'manifest.jsonl').write_text(''.join(json.dumps(q) + '\n' for q in cases))
print('Verified', len(cases), 'inputs;', sum(q['n'] for q in cases), 'tokens')
