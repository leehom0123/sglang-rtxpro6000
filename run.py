"""Replay one configuration on an already running SGLang server."""

import csv
import json
import math
import re
import sys
from array import array
from hashlib import sha256
from pathlib import Path

import requests
import lb_metrics as lb

metrics = {
    'passage_retrieval_zh': lb.retrieval_zh_score,
    'passage_retrieval_en': lb.retrieval_score,
    'multifieldqa_zh': lb.qa_f1_zh_score,
    'multifieldqa_en': lb.qa_f1_score,
    'hotpotqa': lb.qa_f1_score,
    'repobench-p': lb.code_sim_score,
}


def score(q, text):
    task, gold = q['task'], q['gold']
    if task in metrics:
        return max(metrics[task](text, g) for g in gold)
    if task.startswith('v2-'):
        text = text.replace('*', '')
        m = re.search(r'The correct answer is \(([A-D])\)', text) or re.search(
            r'The correct answer is ([A-D])', text)
        return int(m is not None and m[1] == gold[0])
    return int(re.findall(r'\d+', text) == gold)


def run(url, group, writer):
    info = requests.get(url + '/get_server_info', timeout=10).json()
    assert group in ('A', 'B', 'C', 'D')
    assert info['kv_cache_dtype'] == ('nvfp4' if group in 'BD' else 'fp8_e4m3')
    assert info['speculative_algorithm'] == ('EAGLE' if group in 'CD' else None)
    assert info['mem_fraction_static'] == (0.97 if group in 'CD' else 0.94)
    assert info['context_length'] == 1048576 and not info['enable_hierarchical_cache']
    assert not info['disable_radix_cache']
    root = Path('inputs')
    cases = list(map(json.loads, (root / 'manifest.jsonl').read_bytes().splitlines()))
    def section(q):
        return 2 if q['task'].startswith('v2-') else int(q['n'] != 940040)

    for part in ([1, 2, 0] if group == 'D' else [0, 1, 2]):
        qs = sorted((q for q in cases if section(q) == part), key=lambda q: (
            'question' not in q, q['task'] == 'nll', q['n'], q['id']))
        assert len(qs) == [6, 310, 36][part]
        batch = 2 if part == 2 else 1
        for i in range(0, len(qs), batch):
            pair = qs[i:i+batch]
            inputs = []
            for q in pair:
                raw = (root / (q['id'] + '.bin')).read_bytes()
                assert sha256(raw).hexdigest() == q['sha256']
                inputs.append(array('I', raw).tolist())
            limit = pair[0]['max_new_tokens']
            body = dict(input_ids=inputs if batch == 2 else inputs[0], sampling_params=dict(
                temperature=0, max_new_tokens=limit, skip_special_tokens=False))
            if batch == 1:
                body['cache_salt'] = 'think60-' + pair[0]['sha256']
            if limit == 1:
                body.update(return_logprob=True, logprob_start_len=len(inputs[0])-129)
            response = requests.post(url + '/generate', json=body, timeout=(10, 7200))
            response.raise_for_status()
            results = response.json() if batch == 2 else [response.json()]
            assert len(results) == batch
            for q, res in zip(pair, results):
                meta = res['meta_info']
                finish = meta['finish_reason']['type']
                assert finish in ('stop', 'length') and meta['prompt_tokens'] == q['n']
                closed = thinking = None
                if limit == 1:
                    lp = [v for v in meta['input_token_logprobs'] if v[0] is not None][-128:]
                    assert [v[1] for v in lp] == inputs[0][-128:]
                    value = -math.fsum(v[0] for v in lp) / 128
                else:
                    ids = res['output_ids']
                    closed = 248069 in ids and '</think>' in res['text']
                    thinking = ids.index(248069) if closed else len(ids)
                    text = res['text'].rsplit('</think>', 1)[1].strip() if closed else ''
                    value = score(q, text)
                writer.writerow([group, q['id'], value, finish, closed, thinking,
                                 meta['completion_tokens'], meta.get('cached_tokens')])


if __name__ == '__main__':
    group, url = sys.argv[1:]
    with open(group + '.csv', 'x', newline='', buffering=1) as f:
        writer = csv.writer(f)
        writer.writerow('group id score finish think_closed thinking_tokens completion_tokens cached'.split())
        run(url.rstrip('/'), group, writer)
