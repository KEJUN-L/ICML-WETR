import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from wetr.datasets import LABELS
from wetr.evaluate import evaluate_tests, score_test
from wetr.hooks import register_wetr_hooks
from wetr.metrics import fold_mean
from wetr.prompts import build_question, parse_response
from wetr.video import frame_indices


class ReleaseTests(unittest.TestCase):
    def test_evaluation_reuses_only_a_matching_checkpoint(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "clip.avi"
            video.touch()
            rows = [dict(id="sample", path=video, caption="text", target="happy")]
            with patch("wetr.evaluate.load_test", return_value=rows), patch(
                "wetr.evaluate.model_identity", return_value={"config": "fixture"}
            ), patch(
                "wetr.evaluate.load_model", return_value=(None, None)
            ) as loader, patch(
                "wetr.evaluate.predict", return_value={"prediction": "happy"}
            ) as infer:
                args = "mer23", {}, [0], root, "cpu", False, root / "predictions"
                first = evaluate_tests(*args)
                self.assertEqual(first, evaluate_tests(*args))
                loader.assert_called_once()
                infer.assert_called_once()
                with self.assertRaisesRegex(ValueError, "Checkpoint mismatch"):
                    evaluate_tests(*args[:4], "cuda:0", *args[5:])

    def test_segment_midpoints_and_output_parser(self):
        self.assertEqual(frame_indices(1), [0] * 8)
        self.assertEqual(frame_indices(81), [5, 15, 25, 35, 45, 55, 65, 75])
        self.assertEqual(
            parse_response("Predict: surprised.", LABELS["mer23"]), "surprise"
        )
        self.assertEqual(
            parse_response("Predict: happy, angry.", LABELS["mer23"]), "other"
        )
        self.assertIn("Q_pos:", build_question("A transcript.", 8, LABELS["mer23"]))

    def test_binary_metrics_use_the_independent_prompt(self):
        rows = [
            {"id": "negative", "target": "negative"},
            {"id": "positive", "target": "positive"},
            {"id": "neutral", "target": "neutral"},
        ]
        pred = {
            "negative": {
                "prediction": "neutral",
                "paper_binary_prediction": "negative",
            },
            "positive": {
                "prediction": "positive",
                "paper_binary_prediction": "positive",
            },
            "neutral": {"prediction": "neutral"},
        }
        result = score_test("ch_sims", rows, pred)
        self.assertEqual(result["paper_acc2"], 100)
        self.assertEqual(result["paper_f1_2_weighted"], 100)
        self.assertEqual(result["acc2"], 50)
        with self.assertRaises(ValueError):
            score_test("ch_sims", rows, {"positive": pred["positive"]})
        self.assertEqual(fold_mean({i: {"war": i} for i in range(1, 6)}), {"war": 3})
        with self.assertRaises(ValueError):
            fold_mean({1: {"war": 1}})

    @torch.inference_mode()
    def test_hooks_execute_with_published_schedule_and_protect_queries(self):
        cfg = Qwen3Config(
            vocab_size=48,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=36,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            attn_implementation="eager",
        )
        model = Qwen3ForCausalLM(cfg).requires_grad_(False).eval()
        v, t = torch.arange(1, 17), torch.arange(17, 23)
        positive, negative = torch.tensor([23, 24]), torch.tensor([25, 26])
        trace = []
        handles = register_wetr_hooks(
            model, v, t, positive, negative, prompt_len=28, trace=trace
        )
        try:
            out = model(
                input_ids=torch.arange(28).view(1, 28), attention_mask=torch.ones(1, 28)
            )
        finally:
            for handle in handles:
                handle.remove()
        self.assertTrue(torch.isfinite(out.logits).all())
        self.assertEqual([x["layer"] for x in trace], [18, 27, 36])
        self.assertEqual([x["visual_budget"] for x in trace], [5, 2, 1])
        self.assertEqual([x["text_budget"] for x in trace], [4, 3, 2])
        self.assertTrue(all(x["protected"] for x in trace))
        self.assertTrue(
            all(not layer.self_attn._forward_pre_hooks for layer in model.model.layers)
        )


if __name__ == "__main__":
    unittest.main()
