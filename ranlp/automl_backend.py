"""The Auto-sklearn configuration shared by the raw and numeric feature runners."""


def fit_autosklearn(features, labels, *, seconds, jobs, seed, objective, memory_limit=4096):
    from autosklearn.classification import AutoSklearnClassifier
    from autosklearn.metrics import f1

    scoring = {"metric": f1} if objective == "f1" else {"scoring_functions": [f1]}
    model = AutoSklearnClassifier(
        time_left_for_this_task=seconds,
        per_run_time_limit=min(180, seconds // 2),
        n_jobs=jobs,
        seed=seed,
        memory_limit=memory_limit,
        resampling_strategy="cv",
        resampling_strategy_arguments={"folds": 10},
        **scoring,
    )
    model.fit(features, labels)
    model.refit(features, labels)
    return model
