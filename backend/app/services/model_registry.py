ALLOWED_MODELS = frozenset({"adaboost", "xgboost", "catboost"})


def validate_model_name(name: str):
    if name not in ALLOWED_MODELS:
        raise ValueError(f"Unknown model '{name}'. Choose one of: {', '.join(sorted(ALLOWED_MODELS))}.")
    return name

