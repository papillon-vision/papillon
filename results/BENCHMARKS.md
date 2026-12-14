# Papillon benchmarks

We selected `refine_heads` (overlap, epoch 2) with a weighted FP32 validation score of 83.884%. The exported C model placed its point inside an accepted box on **6,068 of 7,200 photos (84.28%)**. Against `scaled`, it gained 377 hits and lost 192 (+185 net, +2.57 percentage points).

## Training set size

![C hit rates for three training set sizes](scaling.svg)

Each `overlap` model started from random weights and trained for 10 epochs on a nested subset or the full pool. Larger pools also increased the number of optimizer steps. The dashed line shows a separate reference. We trained `scaled` for 13 epochs on 8,863 photos and continued for three epochs on 14,634 photos.

| Run | Training images | Steps | FP32 hits | C hits | C hit rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| `size25` | 25,000 | 3,910 | 5,978 | 5,969 | 82.90% |
| `size50` | 50,000 | 7,820 | 6,049 | 6,045 | 83.96% |
| `sizefull` | 99,804 | 15,600 | 6,034 | 6,042 | 83.92% |

## Model selection

Validation gives 75% weight to the hit rate on `select` (800 photos) and 25% to `pets-val` (369). We chose the best epoch for each run without a center penalty, then ranked the saved FP32 checkpoints with a fixed center penalty and one pass. We froze the choice before testing. The historical reference was outside the competition. Its original training pool included near-duplicates of some validation and test photos. We screened the new training pool for these overlaps.

The full-pool runs compare a two-layer stem (`base`), overlapping kernels (`overlap`), even kernels aligned to the output grid (`aligned`), three stride-two stages (`pyramid`) and two additional spatial convolutions in place of pointwise layers (`context`).

The `head2` run reused the highest-ranked full-pool architecture and doubled the loss weight for Oxford and hand-labeled pet heads. Both refinements started from the same validation checkpoint and used the screened portion of the original pool. Only `refine_heads` doubled the head weight in this pair.

| Run | Architecture | FP32 validation | FP32 hits | C hits | Gained in C | Lost in C |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `scaled` | overlap | 81.853% | 5,887 | 5,883 | 0 | 0 |
| `size25` | overlap | 80.748% | 5,978 | 5,969 | 325 | 239 |
| `size50` | overlap | 81.993% | 6,049 | 6,045 | 395 | 233 |
| `sizefull` | overlap | 80.722% | 6,034 | 6,042 | 394 | 235 |
| `full_base` | base | 80.222% | 5,954 | 5,940 | 351 | 294 |
| `full_aligned` | aligned | 81.764% | 6,056 | 6,056 | 423 | 250 |
| `full_pyramid` | pyramid | 81.899% | 6,113 | 6,119 | 422 | 186 |
| `full_context` | context | 81.826% | 6,119 | 6,124 | 432 | 191 |
| `head2` | pyramid | 81.931% | 6,080 | 6,083 | 423 | 223 |
| `refine_plain` | overlap | 83.681% | 6,089 | 6,087 | 395 | 191 |
| **refine_heads** | overlap | 83.884% | 6,082 | 6,068 | 377 | 192 |

The highest pooled C count came from `full_context` (6,124). It scored 297/369 on Oxford pet heads, compared with 346/369 for `refine_heads`. We kept the validation choice.

Hits, gains and losses refer to the same 7,200 photos. A gain is a miss by `scaled` that became a hit. A loss is the reverse.

## Where the selected model changed

Changes count hits relative to `scaled` in the same precision. Bold negative values flag regressions.

| Main splits | Photos | FP32 hits | FP32 change | C hits | C change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unseen | 1,800 | 1,508 | +70 | 1,506 | +68 |
| Field | 1,800 | 1,560 | +51 | 1,555 | +49 |
| Blind | 3,600 | 3,014 | +74 | 3,007 | +68 |

| The same photos by subject | Photos | FP32 hits | FP32 change | C hits | C change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Faces | 2,250 | 1,907 | +55 | 1,899 | +50 |
| Groups of people | 1,600 | 1,374 | +74 | 1,374 | +76 |
| People with pets | 550 | 429 | +26 | 426 | +26 |
| Partially visible people | 550 | 221 | +8 | 222 | +7 |
| Pets | 2,250 | 2,151 | +32 | 2,147 | +26 |

| Separate checks | Photos | FP32 hits | FP32 change | C hits | C change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Oxford pet heads | 369 | 347 | +4 | 346 | +5 |
| Hand-labeled pet heads | 54 | 50 | +2 | 50 | +2 |
| Open Images guard | 1,397 | 1,207 | +38 | 1,204 | +34 |

Some pet labels cover the entire animal. The two head checks require a point inside a head box. Neither measures eye focus or optical sharpness. The model returns a point even on empty scenes. We reused these benchmarks during development. Independent confirmation requires fresh images.

## Compute and timing

Logged epochs across the new runs took **264m 42s** including validation. We used AdamW, a one-cycle schedule, batches of 64 and five CPU threads. The table counts only each stage’s own training images, epochs, steps and time. It excludes data preparation, earlier checkpoints, export and final benchmarks.

| Run | Start | Images | Best / epochs | Steps | Time |
| --- | --- | ---: | ---: | ---: | ---: |
| `scaled` | `overlap` | 14,634 | 3 / 3 | 687 | 1m 41s |
| `size25` | Random | 25,000 | 10 / 10 | 3,910 | 9m 43s |
| `size50` | Random | 50,000 | 10 / 10 | 7,820 | 18m 16s |
| `sizefull` | Random | 99,804 | 6 / 10 | 15,600 | 36m 38s |
| `full_base` | Random | 99,804 | 9 / 10 | 15,600 | 30m 17s |
| `full_aligned` | Random | 99,804 | 7 / 10 | 15,600 | 36m 33s |
| `full_pyramid` | Random | 99,804 | 10 / 10 | 15,600 | 44m 50s |
| `full_context` | Random | 99,804 | 9 / 10 | 15,600 | 39m 53s |
| `head2` | Random | 99,804 | 8 / 10 | 15,600 | 44m 13s |
| `refine_plain` | `size50` | 14,590 | 2 / 4 | 912 | 2m 10s |
| `refine_heads` | `size50` | 14,590 | 2 / 4 | 912 | 2m 08s |

We timed the C runtime through Python ctypes on an Apple M1 Pro. After 10 warm-up frames, we processed the first 128 prepared RGB frames from `select` five times. Each timing is the median of five per-frame means, including decoding the point and Python overhead. Image preparation and camera latency are outside this measurement.

| Run | Parameters | MACs | PFL1 bytes | Workspace bytes | C ms/frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| `scaled` | 53,217 | 14,370,048 | 55,344 | 62,848 | 0.8622 |
| `size25` | 53,217 | 14,370,048 | 55,344 | 62,848 | 0.8621 |
| `size50` | 53,217 | 14,370,048 | 55,344 | 62,848 | 0.8632 |
| `sizefull` | 53,217 | 14,370,048 | 55,344 | 62,848 | 0.8625 |
| `full_base` | 50,561 | 11,287,296 | 52,532 | 62,848 | 0.6311 |
| `full_aligned` | 55,529 | 14,217,984 | 57,632 | 62,848 | 0.8039 |
| `full_pyramid` | 54,069 | 13,720,320 | 56,112 | 62,848 | 0.9187 |
| `full_context` | 69,601 | 17,908,992 | 71,728 | 62,848 | 0.9922 |
| `head2` | 54,069 | 13,720,320 | 56,112 | 62,848 | 0.9246 |
| `refine_plain` | 53,217 | 14,370,048 | 55,344 | 62,848 | 0.8638 |
| `refine_heads` | 53,217 | 14,370,048 | 55,344 | 62,848 | 0.8686 |

Workspace excludes the 41,472-byte RGB input, 216 float scores and stack. MACs count multiply–accumulate operations. The C runtime uses integer dot products and floating-point scaling, residual additions and decoding.

[Download the complete results table](summary.csv)

## New images after selection

We froze the weights before preparing a separate COCO val2017 check. Of 5,000 images, 1,487 contained a non-crowd person with both eyes marked visible. We dropped eight frames flagged as similar to earlier data and both members of one internal pair. No model predictions entered this filter.

For each visible pair, we centered a square on the midpoint of the eyes. Its half-width was the inter-eye distance or four source pixels, whichever was larger. A point inside any such square counted as a hit. This tighter target only covers people with visible eyes, so the rate is not directly comparable with the main benchmark.

| Method | Hits on 1,477 photos |
| --- | ---: |
| Frame center | 52 |
| `scaled` C | 550 (37.24%) |
| `refine_heads` C | 676 (45.77%) |

The selected model gained 177 hits and lost 51. These are annotation-based regions around visible landmarks. They do not measure focus on an individual eye.

[Holdout manifest](coco-val-eyes.json) · [Screening](coco-audit.json) · [Result](coco-score.json)

## Equalizing the number of updates

The ten-epoch comparison changes both training set size and the number of optimizer updates. We also ran a separate validation check with 7,820 updates on 50,000 photos and 7,800 updates on 99,804 photos. Both used `overlap` and a complete one-cycle schedule. We set the initialization and data seeds to the same value in each pair. We reused the original 50,000-photo run for seed 143.

| Seed | 50,000 × 10 epochs FP32 | 99,804 × 5 epochs FP32 | 50,000 × 10 epochs C | 99,804 × 5 epochs C |
| --- | ---: | ---: | ---: | ---: |
| 143 | 81.99% | 80.86% | 81.71% | 80.48% |
| 144 | 80.93% | 80.76% | 80.96% | 80.83% |
| 145 | 81.61% | 81.07% | 81.28% | 80.78% |
| Mean | 81.51% | 80.89% | 81.32% | 80.70% |

The mean FP32 difference (full minus 50k) was −0.62 percentage points. The 95% paired bootstrap interval was −1.52 to +0.28 points. We averaged per-image differences over the three fixed seeds, resampled images within each validation set 10,000 times and combined them using the original 75/25 weights. The interval describes variation across images for these seeds. It does not establish a general advantage for either size. This check had no role in selecting the released model.

[Validation records](matched.json)
