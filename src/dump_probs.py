import json

import torch

from src.train_vit import RUNS, build_model


def load_run(run_id: str, device) -> tuple[torch.nn.Module, dict]:
    m = json.loads((RUNS / run_id / "metrics.json").read_text())
    model = build_model(m["mode"], m["rank"] or 8)
    model.load_state_dict(torch.load(RUNS / run_id / "weights.pt"), strict=False)
    return model.to(device).eval(), m
