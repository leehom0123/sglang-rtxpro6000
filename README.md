# Flash-Next: FP8 vs NVFP4 KV on one RTX PRO 6000 96 GB

These are the paired quality runs for [Pennyroyal #246](https://github.com/jpezzulli/sglang-rtxpro6000/pull/246). Both KV formats ran on the same Pennyroyal 3.2.2 image with the [45d43ab implementation](https://github.com/leehom0123/sglang-rtxpro6000/commit/45d43ab8473ba1ad247ae46f96b6f9e14a0ec71f), before the review fixes. Model weights stayed NVFP4. Each run used the same 352 inputs (48,236,696 tokens). Compare A with B and C with D.

| Run | KV | Native MTP | Static fraction | KV capacity (tokens) |
|---|---|---|---:|---:|
| A | FP8 E4M3 | off | 0.94 | 1,428,864 |
| B | NVFP4 | off | 0.94 | 2,429,120 |
| C | FP8 E4M3 | on | 0.97 | 1,220,352 |
| D | NVFP4 | on | 0.97 | 2,074,432 |

## Results

| Task | A | B | C | D |
|---|---:|---:|---:|---:|
| Synthetic, 4,136 tokens | 34/34 | 34/34 | 34/34 | 34/34 |
| 32,808 | 34/34 | 34/34 | 34/34 | 34/34 |
| 131,112 | 34/34 | 34/34 | 34/34 | 34/34 |
| 262,184 | 34/34 | 34/34 | 34/34 | 34/34 |
| 501,800 | 33/34 | 34/34 | 32/34 | 34/34 |
| 940,040 | 6/6 | 4/6 | 5/6 | 4/6 |
| Synthetic total | 175/176 | 174/176 | 173/176 | 174/176 |
| LongBench passage retrieval, EN + ZH | 40/40 | 40/40 | 40/40 | 40/40 |
| MultiFieldQA ZH F1 | 0.7552 | 0.7514 | 0.7514 | 0.7028 |
| MultiFieldQA EN F1 | 0.6283 | 0.6598 | 0.5667 | 0.5945 |
| HotpotQA F1 | 0.8183 | 0.8183 | 0.8150 | 0.8183 |
| RepoBench-P similarity | 0.8435 | 0.7605 | 0.8255 | 0.8135 |
| LongBench v2 | 26/36 | 26/36 | 26/36 | 27/36 |
| Mean NLL (20 windows) | 1.9588 | 2.0881 | 1.8060 | 1.8899 |
| exp(mean NLL) | 7.091 | 8.069 | 6.086 | 6.619 |

All eight synthetic misses had no final answer. Seven exhausted the 60,000-token budget. C stopped before closing the thinking block on `en-501760-code-2`. These count as misses; we cannot tell from a missing answer whether retrieval failed. The six longest probes cover 16 needles, similar order IDs and four-hop links in English and Chinese. Their IDs retain the original `1000000` seed. We removed 60,000 background tokens to leave room for reasoning. The manifest's `n` is the actual input length.

| Mean NLL, four windows per length (lower is better) | A | B | C | D |
|---|---:|---:|---:|---:|
| 131,072 | 2.6744 | 3.3335 | 2.1024 | 2.7273 |
| 262,144 | 1.4557 | 1.4187 | 1.4192 | 1.5385 |
| 501,760 | 0.8473 | 0.8773 | 0.8160 | 0.8367 |

One window, `zh-131072-nll-1`, changes the direction of both overall comparisons. Its NLL was 5.143, 8.701, 4.147 and 6.374 respectively. As a sensitivity check, the other 19 averaged 1.791, 1.740, 1.683 and 1.654. The main table retains all 20. These small samples do not establish quality parity or a uniform loss.

## Rebuild the inputs

`cases.jsonl` contains synthetic questions and answers, public sample IDs, token counts and SHA-256 hashes. `scores.csv` contains one row per (run, ID). Join on `id`. The source documents and public answers come from [LongBench and LongBench v2](https://github.com/THUDM/LongBench). Use their respective terms. Run these commands in this branch's root with the model tokenizer available locally. The preparation environment used Transformers 5.12.1 and tokenizers 0.22.2.

```bash
curl -fL https://huggingface.co/datasets/THUDM/LongBench/resolve/5e628be450b7e67fb7ae6e201bd6d8f7056f7672/data.zip -o longbench.zip
curl -fL https://huggingface.co/datasets/THUDM/LongBench-v2/resolve/2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9/data.json -o longbench-v2.json
LB=https://raw.githubusercontent.com/THUDM/LongBench/2e00731f8d0bff23dc4325161044d0ed8af94c1e
curl -fL "$LB/LongBench/config/dataset2prompt.json" -o lb-prompts.json
curl -fL "$LB/prompts/0shot.txt" -o 0shot.txt
curl -fL "$LB/LongBench/metrics.py" -o lb_metrics.py
python prepare.py /path/to/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4
```

The script checks the archives and each little-endian uint32 input against the manifest. We rebuilt and verified all 352 hashes. For each of the six LongBench tasks we took 20 examples after shuffling with seed 246. The background text for generated tasks comes from the remaining MultiFieldQA and passage retrieval examples. For v2 we shuffled with seed 246 and picked 12 complete examples in each of short, medium and long that fit the original 524,288-token selection window with 256 tokens reserved. The actual runs used the 1M configuration below.

## Replay one group

Start a fresh Pennyroyal Flash-Next server per group using `jpezzulli/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4`, TP 1, FlashInfer, page size 64, context 1,048,576, chunked prefill 4,096, max running requests 12, max Mamba cache size 60, GPU radix on, HiCache off. Set `--mem-fraction-static` per the table. Use `--kv-cache-dtype fp8_e4m3` for A/C. For B/D set `SGLANG_QSA_NVFP4_KV=1` and `--kv-cache-dtype nvfp4`, leaving draft KV inherited. C/D used native MTP with FR-Spec and the adaptive W8 at c1, W4 at c2–6, off at c7+ policy. The YaRN override was:

```json
{"text_config":{"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"rope_type":"yarn","rope_theta":10000000,"partial_rotary_factor":0.25,"factor":4.0,"original_max_position_embeddings":262144}}}
```

```bash
python -m pip install requests jieba==0.42.1 rouge==1.0.1 fuzzywuzzy==0.18.0
python run.py A http://127.0.0.1:8000
```

The runner writes `A.csv` (substitute B, C or D as appropriate). We used fuzzywuzzy's Python SequenceMatcher. Generation used temperature zero, thinking enabled, and 60,000 tokens shared by reasoning and the final answer. We scored only text after `</think>`. Synthetic scores compare the full ordered sequence of numbers. LongBench uses its task metrics; v2 uses the zero-shot answer format. Requests ran singly with a per-input cache salt except v2, which ran in pairs. For NLL we requested one output token and checked the logprob token IDs against the last 128 real input tokens. The score is the negative mean of those 128 natural log probabilities. The published runner consolidates preparation and scoring for replay. The original runs used separate scripts; outputs can vary even with greedy decoding.
