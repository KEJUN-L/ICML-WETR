# Reproducing the 4B experiment

## Fixed inference setup

- InternVL3.5-4B with a 36-layer Qwen3 language backbone. Weights are frozen and generation runs in evaluation and inference mode.
- Eight segment-midpoint video frames at 448 × 448, one image tile per frame, plus the dataset transcript.
- WETR hooks run at layers 18, 27, and 36 during prefill. Visual and text target retention ratios are 3% and 20%, reached by the original exponential schedule and ceiling rule.
- Contrastive positive and negative emotion queries, original 4B STR gating, delta 4, and anchor protection. The method masks and reweights tokens while retaining the original sequence dimensions.
- Greedy generation with a maximum of 128 new tokens, followed by the original label parser. Unsupported outputs are scored as other.

## Benchmark inputs and metrics

| Dataset | Test protocol | Required inputs |
|---|---|---|
| MER23 | 411 items, test1, six emotion labels | test-label-with-text.csv with name, text and discrete columns, plus test1/*.avi |
| CH-SIMS | 457 items for three-way inference, 388 non-neutral items for the independent two-way prompt | label.csv with mode, video_id, clip_id, text and annotation, plus Raw/video_id/clip_id.mp4 |
| MAFW | Official single-label folds of sizes 1839, 1837, 1833, 1832 and 1831, averaged equally across folds | with_caption/set_N/test.txt, no_caption/set_N/test.txt and the corresponding video clips |

For CH-SIMS, paper_acc2 and paper_f1_2_weighted use a separate positive/negative prompt on non-neutral test items. The fields acc2 and f1_2_weighted are the shared three-way prediction filtered to the same non-neutral items. acc3 and f1_3_weighted are computed from the three-way predictions.

The reference comparison uses support-weighted F1, matching the original 4B evaluation path and retained result table. Macro F1 is emitted separately. MAFW fold means are calculated only after all five complete predictions are available.

The README's local values are from complete archived 4B predictions rescored with this code. The row order, IDs, labels and media-path mapping were checked against the original test readers on all seven splits. A separate CPU test with the frozen 4B checkpoint compared the release with the original 4B hook on one official clip per dataset. The preprocessed video tensors, generated token IDs and predicted labels matched for all three clips. Small differences from the paper are retained as measured.
