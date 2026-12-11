"""Reconstruct RANLP features from frozen checkpoints and score predictions."""

import argparse
import csv
import gzip
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

from ranlp import soco


HERE = Path(__file__).resolve().parent
ENCODERS = {
    "notebook": {
        "plbart": ("uclanlp/plbart-cs-java", "fa09d595f1a3b9950cee749c13b0feaa2d08ad4e", "sentence-transformer"),
        "codeberta": ("huggingface/CodeBERTa-small-v1", "e93b5898cff07f03f1c1c09cde284d1b85962363", "sentence-transformer"),
        "unixcoder": ("microsoft/unixcoder-base-nine", "1e114832924596b75dcd2e0bdde218c0f7ee039f", "unixcoder-encoder-only"),
    },
    "cached_smoke": {
        "plbart": ("uclanlp/plbart-base", "0406c65fd119e3970827f06001bc4b50cd268c81", "sentence-transformer"),
        "unixcoder": ("microsoft/unixcoder-base", "727b99cf2a9cab12f417ac638ecd7c9242e896bf", "sentence-transformer"),
        "codeberta": ("huggingface/CodeBERTa-small-v1", "e93b5898cff07f03f1c1c09cde284d1b85962363", "sentence-transformer"),
    },
}
MAX_TOKENS = 512
PROVENANCE = "reconstruction"
SCENARIOS_BY_LANGUAGE = {
    "java": ("A1", "A2", "B1", "B2", "C2"),
    "c": ("A1", "A2", "B1", "B2", "C1"),
}


def run_metadata(start):
    revision = None
    if (HERE / ".git").exists() and shutil.which("git"):
        result = subprocess.run(
            ["git", "-C", str(HERE), "rev-parse", "--verify", "HEAD"],
            capture_output=True, text=True, check=False,
        )
        revision = result.stdout.strip() or None
    return {
        "argv": sys.argv,
        "revision": revision,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "elapsed_seconds": round(time.monotonic() - start, 3),
    }


def source_files(directory, *, normalize=False, deduplicate=False):
    files = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        name = path.name
        if deduplicate and name.endswith("(1)"):
            original = path.with_name(name[:-3])
            if original.is_file() and original.read_bytes() == path.read_bytes():
                continue
        file_id = soco.test_file_id(name) if normalize else name
        if file_id in files:
            raise ValueError(f"Duplicate SOCO ID {file_id} in {directory}")
        files[file_id] = path
    if not files:
        raise ValueError(f"No SOCO files in {directory}")
    return dict(sorted(files.items()))


def input_groups(args):
    training = args.raw / soco.archive_name("training") / args.language
    test_full = getattr(args, "test_full", None)
    test = (test_full or args.raw / soco.archive_name("test")) / args.language
    groups = {"all": source_files(training)}
    for scenario in args.scenario or SCENARIOS_BY_LANGUAGE[args.language]:
        groups[scenario] = source_files(
            test / scenario, normalize=bool(test_full),
            deduplicate=bool(test_full and args.language == "c" and scenario == "A2"),
        )
    return groups


def snapshot_name(args):
    if getattr(args, "test_full", None):
        return "test_full_2024_candidate"
    return "zenodo"


def embed(args):
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    start = time.monotonic()
    if args.out.suffix != ".npz":
        raise ValueError("Embedding cache must use the .npz extension")
    groups = input_groups(args)
    embeddings = {f"{group}__ids": np.array(tuple(files)) for group, files in groups.items()}
    torch.set_num_threads(args.threads)
    models = ENCODERS[args.profile]
    for nickname, (model_id, revision, method) in models.items():
        print(f"Loading {nickname} on {args.device}", flush=True)
        uses_unixcoder = method == "unixcoder-encoder-only"
        if uses_unixcoder:
            from ranlp.unixcoder import UniXcoderEncoder

            encoder = UniXcoderEncoder(
                model_id, revision, args.device,
                args.offline, MAX_TOKENS,
            )
        else:
            encoder = SentenceTransformer(
                model_id, revision=revision, device=args.device,
                local_files_only=args.offline, trust_remote_code=False,
            )
            encoder.max_seq_length = MAX_TOKENS
        for group, files in groups.items():
            print(f"Encoding {nickname} / {group} / {len(files)} files", flush=True)
            texts = [source.read_text(encoding="iso-8859-1") for source in files.values()]
            if uses_unixcoder:
                vectors = encoder.encode(texts, batch_size=args.batch_size)
            else:
                vectors = encoder.encode(
                    texts, batch_size=args.batch_size, normalize_embeddings=True, show_progress_bar=False
                )
            embeddings[f"{group}__{nickname}"] = vectors
        del encoder
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **embeddings)
    report = {
        **run_metadata(start),
        "provenance": PROVENANCE,
        "device": args.device,
        "accelerator": torch.cuda.get_device_name() if args.device.startswith("cuda") else None,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if args.device.startswith("cuda") else None,
        "snapshot": snapshot_name(args),
        "language": args.language,
        "groups": {group: len(files) for group, files in groups.items()},
        "model_profile": args.profile,
        "models": models,
        "feature_order": list(models),
        "max_tokens": MAX_TOKENS,
        "cache_sha256": soco.sha256_file(args.out),
    }
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


def pair_batches(cache, group, block_size, feature_order):
    import numpy as np

    ids = cache[f"{group}__ids"]
    vectors = [cache[f"{group}__{name}"] for name in feature_order]
    for start in range(0, len(ids), block_size):
        stop = min(start + block_size, len(ids))
        row, col = np.where(np.arange(start, stop)[:, None] < np.arange(len(ids))[None, :])
        if not len(row):
            continue
        features = [
            (vector[start:stop] @ vector.T)[row, col] for vector in vectors
        ]
        yield start + row, col, np.stack(features, axis=-1)


def choose_threshold(labels, probabilities):
    import numpy as np
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    best = np.flatnonzero(f1 == f1.max())[-1]
    return float(thresholds[best])


def fit_classifier(args, features, labels):
    from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    if args.backend == "autosklearn":
        from ranlp.automl_backend import fit_autosklearn

        model = fit_autosklearn(
            features, labels, seconds=args.seconds, jobs=args.jobs, seed=args.seed,
            objective=args.automl_objective, memory_limit=args.memory_limit_mib,
        )
        print(model.sprint_statistics(), flush=True)
        print(model.leaderboard(), flush=True)
        return model, args.threshold
    estimator = ExtraTreesClassifier if args.language == "java" else GradientBoostingClassifier
    model = estimator(random_state=args.seed)
    folds = StratifiedKFold(10, shuffle=True, random_state=args.seed)
    thresholds = args.threshold
    if not thresholds:
        probabilities = cross_val_predict(
            model, features, labels, cv=folds, method="predict_proba", n_jobs=args.jobs
        )[:, 1]
        threshold = choose_threshold(labels, probabilities)
        thresholds = [threshold]
    return model.fit(features, labels), thresholds


def training_pairs(cache, block_size, feature_order, gold):
    import numpy as np

    train_ids = cache["all__ids"]
    training_features = []
    training_labels = []
    for rows_left, rows_right, features in pair_batches(cache, "all", block_size, feature_order):
        training_features.append(features)
        training_labels.extend(
            soco.pair(train_ids[left], train_ids[right]) in gold
            for left, right in zip(rows_left, rows_right)
        )
    return np.concatenate(training_features), np.array(training_labels)


def classify(args):
    import numpy as np

    if (args.backend == "autosklearn" or args.strict) and not args.threshold:
        raise ValueError("Supply an explicit threshold for Auto-sklearn or strict cutoff comparison")
    if args.backend == "autosklearn" and args.memory_limit_mib < 1:
        raise ValueError("The Auto-sklearn memory limit must be positive")
    if args.block_size < 1:
        raise ValueError("Block size must be positive")
    if args.score_scenario and args.score_scenario not in SCENARIOS_BY_LANGUAGE[args.language]:
        raise ValueError("The requested scenario does not belong to this language")
    start = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    gold = soco.load_qrels(soco.qrel_path(args.raw, "training", args.language))
    test_gold = soco.load_qrels(soco.qrel_path(args.raw, "test", args.language))
    embedding_run = json.loads(args.cache.with_suffix(".json").read_text())
    if embedding_run["language"] != args.language:
        raise ValueError("Embedding run has a different language")
    if embedding_run["cache_sha256"] != soco.sha256_file(args.cache):
        raise ValueError("Embedding cache differs from its recorded hash")
    feature_order = embedding_run["feature_order"]
    search = {
        "seconds": args.seconds, "jobs": args.jobs, "seed": args.seed, "folds": 10,
        "memory_limit_mib": args.memory_limit_mib, "objective": args.automl_objective,
    }
    rows = []
    with np.load(args.cache, allow_pickle=False) as cache:
        groups = [name for name in SCENARIOS_BY_LANGUAGE[args.language] if f"{name}__ids" in cache]
        if args.score_scenario:
            if args.score_scenario not in groups:
                raise ValueError("Embedding cache does not contain the requested scenario")
            groups = [args.score_scenario]
        features, labels = training_pairs(cache, args.block_size, feature_order, gold)
        training_count = len(labels)
        training_positive = int(np.count_nonzero(labels))
        model, thresholds = fit_classifier(args, features, labels)
        del features, labels
        thresholds = np.array(sorted(set(thresholds)), dtype=float)
        if not np.all(np.isfinite(thresholds)) or thresholds.min() < 0 or thresholds.max() > 1:
            raise ValueError("Thresholds must be within [0, 1]")
        compare = np.greater if args.strict else np.greater_equal
        all_hits = np.zeros(thresholds.shape, dtype=int)
        all_retrieved = np.zeros(thresholds.shape, dtype=int)
        all_relevant, all_scored = 0, 0
        for group in groups:
            ids = cache[f"{group}__ids"]
            gold_group = {endpoints for endpoints in test_gold if endpoints[0].startswith(group)}
            hits = np.zeros(thresholds.shape, dtype=int)
            retrieved = np.zeros(thresholds.shape, dtype=int)
            scored = 0
            path = args.out / f"{args.language}-{group}-predictions.csv.gz"
            with gzip.open(path, "wt", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("file1", "file2", "score"))
                for row, col, features in pair_batches(
                    cache, group, args.block_size, feature_order
                ):
                    scores = model.predict_proba(features)[:, 1]
                    selected = np.flatnonzero(compare(scores, thresholds[0]))
                    positive = []
                    for index in selected:
                        left, right = soco.pair(ids[row[index]], ids[col[index]])
                        positive.append((left, right) in gold_group)
                        writer.writerow((left, right, float(scores[index])))
                    selected_by_cutoff = compare(scores[selected, None], thresholds[None, :])
                    retrieved += np.count_nonzero(selected_by_cutoff, axis=0)
                    hits += np.count_nonzero(
                        selected_by_cutoff & np.array(positive, dtype=bool)[:, None], axis=0
                    )
                    scored += len(scores)
            if scored != len(ids) * (len(ids) - 1) // 2:
                raise ValueError("Scored pair count differs from the scenario size")
            for threshold, tp, returned in zip(thresholds, hits, retrieved):
                rows.append({
                    "language": args.language, "scenario": group, "pairs_scored": scored,
                    "threshold": float(threshold), "provenance": PROVENANCE,
                    **soco.statistics(int(tp), int(returned), len(gold_group)),
                })
            all_hits += hits
            all_retrieved += retrieved
            all_relevant += len(gold_group)
            all_scored += scored
    if set(groups) == set(SCENARIOS_BY_LANGUAGE[args.language]):
        for threshold, tp, returned in zip(thresholds, all_hits, all_retrieved):
            rows.append({
                "language": args.language, "scenario": "overall", "pairs_scored": all_scored,
                "threshold": float(threshold), "provenance": PROVENANCE,
                **soco.statistics(int(tp), int(returned), all_relevant),
            })
    report = {
        **run_metadata(start),
        "provenance": PROVENANCE,
        "backend": args.backend,
        "snapshot": embedding_run.get("snapshot", "zenodo"),
        "model": type(model).__name__,
        "feature_order": feature_order,
        "thresholds": thresholds.tolist(),
        "threshold_operator": ">" if args.strict else ">=",
        "training_pairs": training_count,
        "training_positive_pairs": training_positive,
        "test_qrels_scope": "full public qrels for scored scenarios",
        "embeddings_sha256": embedding_run["cache_sha256"],
        "rows": rows,
    }
    if args.backend == "autosklearn":
        report["search"] = search
    (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


def score(args):
    start = time.monotonic()
    if not args.xml and not args.csv:
        raise ValueError("Supply a saved XML or CSV predictions file")
    qrels = soco.load_qrels(args.qrels)
    split_by_scenario = args.scenario != "overall"
    if split_by_scenario:
        qrels = {endpoints for endpoints in qrels if endpoints[0].startswith(args.scenario)}
    if args.xml:
        if args.threshold is not None:
            raise ValueError("XML files contain selected pairs without probabilities")
        predictions = [pair for path in args.xml for pair in soco.load_xml(path)]
    else:
        predictions = []
        for path in args.csv:
            open_csv = gzip.open if path.suffix == ".gz" else open
            with open_csv(path, "rt", newline="") as stream:
                for row in csv.DictReader(stream):
                    if args.threshold is not None:
                        value = float(row["score"])
                        if value < args.threshold or (args.strict and value == args.threshold):
                            continue
                    predictions.append(soco.pair(row["file1"], row["file2"]))
    if args.test_full_aliases:
        predictions = [
            soco.pair(soco.test_file_id(left), soco.test_file_id(right)) for left, right in predictions
        ]
    if split_by_scenario and any(
        not left.startswith(args.scenario) or not right.startswith(args.scenario) for left, right in predictions
    ):
        raise ValueError("Predictions include a pair from another scenario")
    report = {
        **run_metadata(start),
        "prediction_sha256": {str(path): soco.sha256_file(path) for path in args.xml or args.csv},
        "qrels_sha256": soco.sha256_file(args.qrels),
        "rows": [{
            "language": args.language, "scenario": args.scenario, "provenance": args.provenance,
            **soco.evaluate(predictions, qrels),
        }],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    embedding = commands.add_parser("embed")
    classification = commands.add_parser("classify")
    for cmd in (embedding, classification):
        cmd.add_argument("--raw", type=Path, default=HERE / "dataset/local")
        cmd.add_argument("--language", choices=soco.LANGUAGES, required=True)
        cmd.add_argument("--out", type=Path, required=True)
    embedding.add_argument("--scenario", choices=soco.SCENARIOS, action="append")
    embedding.add_argument("--test-full", type=Path)
    embedding.add_argument("--device", default="cpu")
    embedding.add_argument("--profile", choices=("notebook", "cached_smoke"), default="notebook")
    embedding.add_argument("--batch-size", type=int, default=16)
    embedding.add_argument("--threads", type=int, default=2)
    embedding.add_argument("--offline", action="store_true")
    embedding.set_defaults(call=embed)
    classification.add_argument("--cache", type=Path, required=True)
    classification.add_argument("--backend", choices=("fixed", "autosklearn"), default="fixed")
    classification.add_argument("--threshold", type=float, action="append")
    classification.add_argument("--strict", action="store_true", help="Require probability > cutoff as in the notebook")
    classification.add_argument("--automl-objective", choices=("f1", "notebook"), default="notebook")
    classification.add_argument("--seconds", type=int, default=1800)
    classification.add_argument("--seed", type=int, default=1)
    classification.add_argument("--jobs", type=int, default=2)
    classification.add_argument("--memory-limit-mib", type=int, default=4096,
                                help="Auto-sklearn memory limit per worker, in MiB (default: 4096)")
    classification.add_argument("--block-size", type=int, default=32)
    classification.add_argument("--score-scenario", choices=soco.SCENARIOS, help="Score one scenario")
    classification.set_defaults(call=classify)
    scoring = commands.add_parser("score")
    prediction_source = scoring.add_mutually_exclusive_group(required=True)
    prediction_source.add_argument("--xml", type=Path, action="append")
    prediction_source.add_argument("--csv", type=Path, action="append")
    scoring.add_argument("--language", choices=soco.LANGUAGES, required=True)
    scoring.add_argument("--scenario", choices=("overall",) + soco.SCENARIOS, required=True)
    scoring.add_argument("--provenance", choices=("replay from saved outputs", "reconstruction"), required=True)
    scoring.add_argument("--qrels", type=Path, required=True)
    scoring.add_argument("--out", type=Path, required=True)
    scoring.add_argument("--threshold", type=float)
    scoring.add_argument("--strict", action="store_true")
    scoring.add_argument("--test-full-aliases", action="store_true", help="Strip .mp3 aliases from TEST_FULL file IDs")
    scoring.set_defaults(call=score)
    args = parser.parse_args()
    args.call(args)


if __name__ == "__main__":
    main()
