"""Read SOCO labels and score reuse predictions."""

import hashlib
import xml.etree.ElementTree as ET


LANGUAGES = ("java", "c")
SCENARIOS = ("A1", "A2", "B1", "B2", "C1", "C2")

def archive_name(split):
    return f"fire14-source-code-{split}-dataset"


def qrel_path(root, split, language):
    name = f"SOCO14-{language}.qrel" if split == "training" else f"soco14-test-{language}-update.qrel"
    return root / archive_name(split) / name


def test_file_id(name):
    return name[:-4] if name.endswith(".mp3") else name


def pair(left, right):
    if not left or not right or left == right:
        raise ValueError(f"Invalid pair: {left!r}, {right!r}")
    return tuple(sorted((left, right)))


def load_qrels(path):
    rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
    return {pair(*row) for row in rows}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_xml(path):
    for _, element in ET.iterparse(path, events=("end",)):
        if element.tag == "reuse_case":
            yield pair(element.attrib["source_code1"], element.attrib["source_code2"])
        element.clear()


def statistics(tp, retrieved, relevant):
    return {
        "true_positive": tp,
        "false_positive": retrieved - tp,
        "false_negative": relevant - tp,
        "precision": tp / retrieved if retrieved else 0.0,
        "recall": tp / relevant if relevant else 0.0,
        "f1": 2 * tp / (retrieved + relevant) if retrieved + relevant else 0.0,
    }


def evaluate(predictions, gold):
    """Match PAN's unordered unique hits and its full retrieval denominator."""
    hits = set()
    retrieved = 0
    for prediction in predictions:
        retrieved += 1
        if prediction in gold:
            hits.add(prediction)
    return statistics(len(hits), retrieved, len(gold))
