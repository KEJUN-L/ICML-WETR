"""Score the original tests and resume inference from committed SQLite rows."""

from contextlib import closing
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sqlite3

from .datasets import EXPECTED, LABELS, load_test
from .metrics import classification, evaluate, fold_mean
from .model import load_model, model_identity, predict


def score_test(dataset, rows, predictions):
    keys = {row["id"] for row in rows}
    if len(keys) != len(rows) or set(predictions) != keys:
        raise ValueError("Predictions must match the full test split.")
    targets = [row["target"] for row in rows]
    outcomes = [predictions[row["id"]] for row in rows]
    result = evaluate(
        dataset, targets, [x["prediction"] for x in outcomes], LABELS[dataset]
    )
    if dataset == "ch_sims":
        indices = [i for i, target in enumerate(targets) if target != "neutral"]
        binary = classification(
            [targets[i] for i in indices],
            [outcomes[i]["paper_binary_prediction"] for i in indices],
            ("negative", "positive"),
        )
        result.update(
            paper_acc2=binary["war"],
            paper_f1_2_weighted=binary["f1_weighted"],
            paper_f1_2_macro=binary["f1_macro"],
        )
    return result


def manifest(dataset, fold, rows, identity, device, flash_vision):
    code = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path(__file__).parent.glob("*.py"))
    }
    split = [
        dict(
            row,
            path=str(row["path"].resolve()),
            size=row["path"].stat().st_size,
            mtime=row["path"].stat().st_mtime_ns,
        )
        for row in rows
    ]
    split_id = hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()
    libraries = {}
    for name in (
        "torch",
        "torchvision",
        "transformers",
        "accelerate",
        "decord",
        "Pillow",
        "flash-attn",
    ):
        try:
            libraries[name] = version(name)
        except PackageNotFoundError:
            libraries[name] = None
    return json.dumps(
        dict(
            dataset=dataset,
            fold=fold,
            split_id=split_id,
            model=identity,
            device=device,
            libraries=libraries,
            flash_vision=flash_vision,
            code=code,
        ),
        sort_keys=True,
    )


def evaluate_tests(dataset, paths, folds, weights, device, flash_vision, output):
    output.mkdir(parents=True, exist_ok=True)
    identity = model_identity(weights)
    loaded = None
    metrics = {}
    for fold in folds:
        rows = load_test(dataset, paths, fold)
        signature = manifest(dataset, fold, rows, identity, device, flash_vision)
        db_path = output / f"{dataset}-fold{fold}.sqlite3"
        with closing(sqlite3.connect(str(db_path))) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS manifest (id INTEGER PRIMARY KEY, value TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS predictions (id TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            cached = db.execute("SELECT value FROM manifest WHERE id=1").fetchone()
            if cached and cached[0] != signature:
                raise ValueError(
                    f"Checkpoint mismatch in {db_path}. Use a separate output directory."
                )
            if not cached:
                db.execute("INSERT INTO manifest VALUES (1, ?)", (signature,))
                db.commit()
            predictions = {
                key: json.loads(value)
                for key, value in db.execute("SELECT id,value FROM predictions")
            }
            if set(predictions) - {r["id"] for r in rows}:
                raise ValueError(
                    "Checkpoint includes predictions outside the test split."
                )
            for row in rows:
                key = row["id"]
                if key in predictions:
                    continue
                if loaded is None:
                    loaded = load_model(weights, device, flash_vision)
                result = predict(*loaded, row["path"], row["caption"], LABELS[dataset])
                if dataset == "ch_sims" and row["target"] != "neutral":
                    paired = predict(
                        *loaded, row["path"], row["caption"], ("negative", "positive")
                    )
                    result["paper_binary_prediction"] = paired["prediction"]
                db.execute(
                    "INSERT INTO predictions VALUES (?, ?)",
                    (key, json.dumps(result, allow_nan=False)),
                )
                db.commit()
                predictions[key] = result
                print(
                    f"{dataset} fold {fold}: {len(predictions)}/{len(rows)}", flush=True
                )
        metrics[fold] = score_test(dataset, rows, predictions)
        (output / f"{dataset}-fold{fold}.json").write_text(
            json.dumps(metrics[fold], indent=2) + "\n"
        )
    if dataset == "mafw" and set(metrics) == set(EXPECTED["mafw"]):
        metrics["official_fold_mean"] = fold_mean(metrics)
    aggregate = output / f"{dataset}-metrics.json"
    aggregate.write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics
