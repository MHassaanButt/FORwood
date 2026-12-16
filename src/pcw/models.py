"""Model registry. A model has fit(trees, stem, branch) and predict(source, height, tree_id)."""
from pcw import baselines, stem, whorl


def get_model(cfg: dict):
    """Fresh model from a run config."""
    if cfg["model"] == "trivial":
        return baselines.TrivialBaseline()
    if cfg["model"] == "stem":
        return stem.StemModel(**cfg.get("stem", {}))
    if cfg["model"] == "whorl":
        return whorl.WhorlModel(**cfg.get("whorl", {}))
    if cfg["model"] == "full":
        return whorl.WhorlModel(**cfg.get("whorl", {}),
                                stem_model=stem.StemModel(**cfg.get("stem", {})))
    raise ValueError(f"unknown model {cfg['model']}")
