"""Load only the published benchmark test protocols."""

from pathlib import Path

import pandas as pd

LABELS = {
    "mer23": ("worried", "happy", "neutral", "sad", "surprise", "angry"),
    "ch_sims": ("negative", "positive", "neutral"),
    "mafw": (
        "anger",
        "anxiety",
        "contempt",
        "disappointment",
        "disgust",
        "fear",
        "happiness",
        "helplessness",
        "neutral",
        "sadness",
        "surprise",
    ),
}
EXPECTED = {
    "mer23": {0: 411},
    "ch_sims": {0: 457},
    "mafw": dict(zip(range(1, 6), (1839, 1837, 1833, 1832, 1831))),
}


def load_test(dataset, config, fold):
    if fold not in EXPECTED[dataset]:
        raise ValueError(f"Invalid {dataset} test fold: {fold}.")
    if dataset == "mer23":
        root = Path(config["test_videos"])
        labels = pd.read_csv(config["test_labels"], keep_default_na=False)
        rows = [
            dict(
                id=str(r.name),
                path=root / f"{r.name}.avi",
                caption=r.text if r.text != "" else "nan",
                target=str(r.discrete).lower(),
            )
            for r in labels.itertuples(index=False)
        ]
    elif dataset == "ch_sims":
        root = Path(config["videos"])
        labels = pd.read_csv(config["labels"], keep_default_na=False)
        rows = []
        for r in labels[labels["mode"] == "test"].itertuples(index=False):
            key = f"{r.video_id}/{int(r.clip_id):04d}"
            rows.append(
                dict(
                    id=key,
                    path=root / f"{key}.mp4",
                    caption=str(r.text),
                    target=str(r.annotation).lower(),
                )
            )
        if sum(row["target"] != "neutral" for row in rows) != 388:
            raise ValueError("CH-SIMS must contain 388 non-neutral test items.")
    else:
        root, videos = Path(config["splits"]), Path(config["videos"])
        files = f"set_{fold}/test.txt"
        captions = {}
        for line in (
            (root / "with_caption" / files).read_text(encoding="gbk").splitlines()
        ):
            fields = line.strip().split("\t")
            if len(fields) >= 4:
                captions[Path(fields[0]).stem] = fields[3]
        rows = []
        for line in (
            (root / "no_caption" / files).read_text(encoding="gbk").splitlines()
        ):
            if line.strip():
                media, target = line.split()
                stem = Path(media).stem
                rows.append(
                    dict(
                        id=f"set{fold}/{stem}",
                        path=videos / media,
                        caption=captions.get(stem, "Corresponding to neutral text."),
                        target=target.lower(),
                    )
                )
    if len(rows) != EXPECTED[dataset][fold] or len({r["id"] for r in rows}) != len(
        rows
    ):
        raise ValueError(
            f"{dataset} fold {fold} does not match the expected test sample count or unique IDs."
        )
    for row in rows:
        if row["target"] not in LABELS[dataset]:
            raise ValueError(f"Unexpected label for {row['id']}: {row['target']}.")
        if not row["path"].is_file():
            raise FileNotFoundError(row["path"])
    return rows
