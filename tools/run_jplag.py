"""Reconstruct RANLP Baseline 1 with pinned JPlag 6.2 and full SOCO qrels."""

import argparse
import csv
import heapq
import json
from pathlib import Path
import subprocess
import tempfile
import time

from run import HERE, input_groups, run_metadata, snapshot_name
from ranlp.soco import LANGUAGES, SCENARIOS, evaluate, load_qrels, pair, qrel_path, sha256_file


JAR_SHA256 = "f2d2b98ce57018d074be023583ce5d1801240e67dd37344ef7834e63ba7e521f"


def read_matches(path):
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            left = Path(row["submissionName1"]).name
            right = Path(row["submissionName2"]).name
            yield pair(left, right), float(row["averageSimilarity"])


def run_scenario(args, scenario, files):
    with tempfile.TemporaryDirectory(prefix="ranlp-jplag-") as scratch:
        out = Path(scratch)
        submissions = out / "submissions"
        submissions.mkdir()
        suffix, language = (".java", "java") if args.language == "java" else (".cpp", "cpp")
        for file_id, source in files.items():
            destination = submissions / file_id
            destination.mkdir()
            (destination / f"Main{suffix}").symlink_to(source.resolve())
        result = out / "results"
        command = [
            "java", f"-Xmx{args.heap}", "-jar", str(args.jar.resolve()), "-l", language,
            "--csv-export", "--cluster-skip", "-M", "RUN", "-n", "1", "-m", "0",
            "-r", str(result), str(submissions),
        ]
        with (args.out / f"{args.language}-{scenario}.log").open("w") as report:
            report.write(json.dumps(command) + "\n")
            report.flush()
            subprocess.run(
                command, stdout=report, stderr=subprocess.STDOUT, check=True, timeout=args.timeout
            )
        export = result / "results.csv"
        threshold95 = []
        top20 = []
        pairs_seen = 0
        # The historical text reports a score cutoff. The paper's confusion
        # counts also support a separate candidate interpretation of six x 20.
        for endpoints, similarity in read_matches(export):
            pairs_seen += 1
            if similarity > 0.95:
                threshold95.append(endpoints)
            top20.append((endpoints, similarity))
            if len(top20) > 10000:
                top20 = heapq.nsmallest(20, top20, key=lambda row: (-row[1], row[0]))
        selected = heapq.nsmallest(20, top20, key=lambda row: (-row[1], row[0]))
        return command, pairs_seen, {"threshold95": threshold95, "top20": [key for key, _ in selected]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=HERE / "dataset/local")
    parser.add_argument("--test-full", type=Path)
    parser.add_argument("--language", choices=LANGUAGES, required=True)
    parser.add_argument("--scenario", choices=SCENARIOS, action="append")
    parser.add_argument("--jar", type=Path, required=True)
    parser.add_argument("--heap", default="8g")
    parser.add_argument("--timeout", type=int, default=1200, help="Worker timeout per scenario in seconds")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if sha256_file(args.jar) != JAR_SHA256:
        raise ValueError("JPlag jar differs from the pinned 6.2.0 executable")
    args.scenario = args.scenario or SCENARIOS
    groups = input_groups(args)
    all_gold = load_qrels(qrel_path(args.raw, "test", args.language))
    args.out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    rows, commands = [], {}
    aggregate = {"threshold95": [], "top20": []}
    for scenario in args.scenario:
        command, pairs_seen, variants = run_scenario(args, scenario, groups[scenario])
        commands[scenario] = command
        gold = {endpoints for endpoints in all_gold if endpoints[0].startswith(scenario)}
        for variant, predictions in variants.items():
            aggregate[variant].extend(predictions)
            with (args.out / f"{args.language}-{scenario}-{variant}.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("file1", "file2"))
                writer.writerows(predictions)
            rows.append({
                "scenario": scenario, "variant": variant, "candidate_pairs_evaluated": pairs_seen,
                **evaluate(predictions, gold),
            })
    if set(args.scenario) == set(SCENARIOS):
        for variant, predictions in aggregate.items():
            rows.append({"scenario": "overall", "variant": variant, **evaluate(predictions, all_gold)})
    result = {
        **run_metadata(start),
        "provenance": "reconstruction",
        "tool": "JPlag 6.2.0",
        "jar_sha256": JAR_SHA256,
        "java": subprocess.check_output(["java", "-version"], stderr=subprocess.STDOUT, text=True).strip(),
        "language": args.language,
        "similarity": "averageSimilarity",
        "snapshot": snapshot_name(args),
        "qrels_sha256": sha256_file(qrel_path(args.raw, "test", args.language)),
        "jplag_commands": commands,
        "rows": rows,
    }
    (args.out / "jplag-results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
