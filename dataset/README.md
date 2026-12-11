# SOCO data

Download and extract `fire14-source-code-training-dataset.zip` and `fire14-source-code-test-dataset.zip` under `dataset/local/`, or pass `--raw PATH` to use another copy. [FIRE 2014 SOCO dataset](https://doi.org/10.5281/zenodo.7433031)

```text
dataset/local/
  fire14-source-code-training-dataset/
    java/
    c/
    SOCO14-java.qrel
    SOCO14-c.qrel
  fire14-source-code-test-dataset/
    java/
    c/
    soco14-test-java-update.qrel
    soco14-test-c-update.qrel
```

For the later TEST_FULL snapshot, pass the extracted `TEST_FULL` path to `embed --test-full` or the JPlag script. The runner uses the public training data and qrels, strips `.mp3` aliases from the test file IDs, and omits byte-identical C/C++ A2 copies ending in `(1)`. The public SOCO test archive and the later TEST_FULL snapshot contain different test populations. [TEST_FULL folder](https://drive.google.com/drive/folders/1ZLyYqcpEtQB7KFiGZHVQsFEzJDISb73C)
