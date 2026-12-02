# WETR: World-Model Inspired Emotion-aware Token Refinement for Training-Free
Multimodal Large Language Models (MLLMs) show promise for Multimodal Emotion Recognition (MER) but often remain unreliable because sparse emotional cues could be easily overwhelmed and affected by redundant context. While fine-tuning is effective, it is usually costly when using large models. Training-free methods like chain-of-thought reasoning provide a practical alternative, but they mostly rely on heuristic prompting to influence the model behaviors and do not explicitly focus on emotion relevant tokens internally, which would allow decision-relevant emotional tokens to be diluted by environmental noise, resulting in unstable predictions. To address this limitation without training, we rethink MER from a world-model perspective that treats emotion as a latent state inferred from noisy and redundant multimodal observations. Under frozen parameters, this view suggests that robustness depends on constraining why and how tokens contribute to inference. Based on this insight, we propose WETR (World-Model inspired Emotion-aware Token Refinement), a training-free, plug-and-play regulator that reshapes token usage through two mechanisms: Noise-suppressed Token Selection (NTS), which suppresses redundant intra-modal noise, and State-strengthened Token Reweighting (STR), which amplifies decision-relevant emotional tokens. Experiments on multiple MER benchmarks demonstrate that WETR consistently improves accuracy and stability under frozen parameters, which also improves token-level interpretability.

<img width="4730" height="2404" alt="framework-new" src="https://github.com/user-attachments/assets/4826d5c8-7fc7-4818-a596-16020f4f1972" />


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


