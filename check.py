import json
from pathlib import Path
import torch
from src.data import prep
from src.export_onnx import quantize_dynamic
from src.train_vit import build_model

def load(name):
    return json.loads(Path("evidence", name + ".json").read_text())

a, b, c, d = map(load, ["vit_lora_r16_ep8", "vit_full", "deploy_bench", "data_audit"])
assert a["data_hash"] == b["data_hash"] == d["data_hash"]
assert c["run"] == a["run_id"]
assert c["onnx_fp32_cpu"]["test_macro_f1"] == a["test_macro_f1"]
x = prep(torch.zeros((2, 28, 28, 3), dtype=torch.uint8), a["input_size"])
assert x.shape == (2, 3, 112, 112) and torch.isfinite(x).all()
print("OK", a["test_macro_f1"], b["test_macro_f1"], c["onnx_int8_cpu"]["test_macro_f1"])
