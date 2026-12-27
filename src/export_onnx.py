"""Merge LoRA, export to ONNX, INT8-quantize, and benchmark.

    python -m src.export_onnx --run vit_lora_r16_ep8

Writes serving/model_fp32.onnx, serving/model_int8.onnx, serving/calib.json
(OOD energy threshold) and reports/deploy_bench.json.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import f1_score

from src.data import ROOT, loaders, prep, splits
from src.dump_probs import load_run

SERVING = ROOT / "serving"


class Wrapped(torch.nn.Module):
    """Fixes interpolate_pos_encoding so the graph accepts non-224 px input."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, pixel_values):
        return self.m(pixel_values=pixel_values, interpolate_pos_encoding=True).logits


def export(run: str) -> tuple[torch.nn.Module, dict]:
    model, meta = load_run(run, "cpu")
    size = meta["input_size"]
    if hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload()
    wrapped = Wrapped(model).eval()
    dummy = torch.randn(1, 3, size, size)
    SERVING.mkdir(exist_ok=True)
    torch.onnx.export(wrapped, (dummy,), SERVING / "model_fp32.onnx", input_names=["pixel_values"],
                      output_names=["logits"], dynamic_axes={"pixel_values": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    quantize_dynamic(SERVING / "model_fp32.onnx", SERVING / "model_int8.onnx", weight_type=QuantType.QInt8)
    return wrapped, meta


def to_input(X: np.ndarray, size: int) -> np.ndarray:
    return prep(torch.from_numpy(X), size).numpy()


def bench_session(path, X_test, y_test, size) -> dict:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    one = to_input(X_test[:1], size)
    for _ in range(10):
        sess.run(None, {"pixel_values": one})
    lat = []
    for i in range(200):
        x = to_input(X_test[i:i + 1], size)
        t = time.perf_counter()
        sess.run(None, {"pixel_values": x})
        lat.append((time.perf_counter() - t) * 1000)
    logits, t = [], time.perf_counter()
    for b in range(0, len(X_test), 64):
        logits.append(sess.run(None, {"pixel_values": to_input(X_test[b:b + 64], size)})[0])
    total = time.perf_counter() - t
    logits = np.concatenate(logits)
    pred = logits.argmax(1)
    return {"size_mb": round(path.stat().st_size / 1e6, 1),
            "latency_b1_p50_ms": round(float(np.median(lat)), 2),
            "latency_b1_p95_ms": round(float(np.percentile(lat, 95)), 2),
            "throughput_b64_img_s": round(len(X_test) / total, 1),
            "test_acc": round(float((pred == y_test).mean()), 4),
            "test_macro_f1": round(float(f1_score(y_test, pred, average="macro")), 4)}, logits


def energy(logits: np.ndarray) -> np.ndarray:
    m = logits.max(1, keepdims=True)
    return -(m[:, 0] + np.log(np.exp(logits - m).sum(1)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="vit_lora_r16_ep8")
    a = ap.parse_args()
    wrapped, meta = export(a.run)
    meta_size = meta["input_size"]
    sp = splits()
    X_te, y_te = sp["test"]
    fp32, logits32 = bench_session(SERVING / "model_fp32.onnx", X_te, y_te, meta_size)
    int8, logits8 = bench_session(SERVING / "model_int8.onnx", X_te, y_te, meta_size)
    agree = float((logits32.argmax(1) == logits8.argmax(1)).mean())

    # PyTorch eager on MPS for reference (Apple silicon only)
    mps_p50 = None
    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        w = wrapped.to(dev)
        xb = prep(torch.from_numpy(X_te[:1]), meta_size, dev)
        lat = []
        with torch.no_grad():
            for _ in range(10):
                w(xb)
            torch.mps.synchronize()
            for i in range(100):
                t = time.perf_counter()
                w(prep(torch.from_numpy(X_te[i:i + 1]), meta_size, dev))
                torch.mps.synchronize()
                lat.append((time.perf_counter() - t) * 1000)
        mps_p50 = round(float(np.median(lat)), 2)

    # OOD threshold: 99th percentile of validation energy under the int8 model
    sess = ort.InferenceSession(str(SERVING / "model_int8.onnx"), providers=["CPUExecutionProvider"])
    X_val = sp["val"][0]
    val_logits = np.concatenate([sess.run(None, {"pixel_values": to_input(X_val[b:b + 128], meta_size)})[0]
                                 for b in range(0, len(X_val), 128)])
    thr = float(np.percentile(energy(val_logits), 99))
    (SERVING / "calib.json").write_text(json.dumps({"run": a.run, "input_size": meta_size,
                                                     "energy_ood_threshold": round(thr, 4),
                                                     "calibrated_on": "val split, 99th percentile"}, indent=2))
    res = {"run": a.run, "onnx_fp32_cpu": fp32, "onnx_int8_cpu": int8,
           "int8_vs_fp32_top1_agreement": round(agree, 4),
           "torch_mps_b1_p50_ms": mps_p50,
           "energy_ood_threshold": round(thr, 4), "cpu_threads": 4}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "deploy_bench.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
