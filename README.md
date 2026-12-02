# WETR on InternVL3.5-4B

Training-free video and text emotion recognition with a frozen InternVL3.5-4B backbone. WETR applies Noise-suppressed Token Selection (NTS) and State-strengthened Token Reweighting (STR) during the language model prefill.

**ICML 2026** · [Paper and citation](https://proceedings.mlr.press/v306/liu26o.html) · [Backbone checkpoint](https://huggingface.co/OpenGVLab/InternVL3_5-4B)

## Install and predict

Tested with Python 3.9, PyTorch 2.7 and Transformers 4.53.3. For CUDA, install the matching PyTorch build for your system. Obtain the official InternVL3.5-4B snapshot and put it in a local directory. The loader uses that checkpoint's prompt template and model code.

~~~bash
python -m pip install -r requirements.txt
python -m wetr predict \
  --model /path/to/InternVL3_5-4B \
  --video /path/to/clip.avi \
  --caption "Transcript of the clip." \
  --task mer23
~~~

The default device is cuda:0. Use --device cpu for a small correctness check. The language model uses eager attention for the original masks. The vision tower can use FlashAttention when available; use --eager-vision for the vision eager path.

## Evaluate

Copy configs/datasets.example.yaml to configs/datasets.local.yaml and edit the paths. Relative paths are resolved against the configuration file. Obtain each benchmark under its own terms.

~~~bash
python -m wetr evaluate \
  --dataset mer23 \
  --config configs/datasets.local.yaml \
  --check-data

python -m wetr evaluate \
  --dataset mer23 \
  --config configs/datasets.local.yaml \
  --model /path/to/InternVL3_5-4B \
  --output outputs/mer23
~~~

Use --dataset ch_sims for CH-SIMS, or --dataset mafw for the five official MAFW folds. MAFW also accepts --fold 1 through --fold 5 when running folds separately. Use one output directory across folds to keep the fold databases together. Running without --fold reuses compatible checkpoints and computes the complete five-fold mean. Every checkpoint stores a hash of the input protocol and a signature of the model, device and code. Repeating the command skips predictions already committed to SQLite.

## Reproduction reference

Table entries are percentages. The local column was recomputed with the release evaluator from complete archived predictions of the original 4B pipeline. Fresh release runs should report their own measured results. See [reproduction protocol and verification](REPRODUCIBILITY.md).

| Dataset | Metrics | Paper Table 1 | Local 4B reproduction | Weighted F1 difference (pp) |
|---|---|---|---|---:|
| MER23 | WAR / UAR / weighted F1 | 64.72 / 59.86 / 65.17 | 64.48 / 59.69 / 65.02 | −0.15 |
| CH-SIMS | ACC-2 / ACC-3 / weighted F1-2 | 87.63 / 69.15 / 87.68 | 87.89 / 67.83 / 87.99 | +0.31 |
| MAFW | WAR / UAR / weighted F1 | 60.96 / 46.95 / 57.08 | 60.82 / 46.44 / 56.77 | −0.31 |

## Tests

~~~bash
python -m unittest discover -s tests -v
~~~

The tests cover the original trigger schedule, protected query positions, frame sampling, prediction parsing, and the benchmark metrics. Model weights and dataset files are supplied separately.
