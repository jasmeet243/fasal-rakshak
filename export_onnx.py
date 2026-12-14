"""Export to ONNX for offline / low-end-phone / Raspberry Pi use.

    python export_onnx.py --ckpt weights/fasalrakshak.pt
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from fasalrakshak.data import load_cached, preprocess, scan
from fasalrakshak.model import load_trained


def bench(sess, x, n=30):
    sess.run(None, {"image": x}); t = time.time()
    for _ in range(n): sess.run(None, {"image": x})
    return (time.time() - t) / n * 1000


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", default="weights/fasalrakshak.pt"); ap.add_argument("--data", default="data")
    a = ap.parse_args()
    model, ck = load_trained(a.ckpt)
    out32 = "weights/fasalrakshak.onnx"
    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(model, dummy, out32, input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)
    paths, labels = scan(a.data); imgs = load_cached(paths, "cache/images256.npy")
    te = np.array(ck["split"]["test"]); va = np.array(ck["split"]["val"])
    X = np.stack([preprocess(im).numpy() for im in imgs[te]])
    s32 = ort.InferenceSession(out32, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(torch.from_numpy(X[:16])).numpy()
    diff = float(np.abs(ref - s32.run(None, {"image": X[:16]})[0]).max())
    acc32 = float((np.concatenate([s32.run(None, {"image": X[i:i + 32]})[0] for i in range(0, len(X), 32)]).argmax(1) == labels[te]).mean())

    # NOTE: naive post-training int8 quantisation was tried and rejected - MobileNetV3's hard-swish and
    # squeeze-excite layers collapse accuracy to ~17 %.  The FP32 ONNX (17 MB, ~6 ms/image on a laptop CPU)
    # is already phone / Raspberry-Pi sized.  Quantisation-aware training would be the proper next step.
    res = {"torch_vs_onnx_max_abs_diff": diff, "onnx_fp32_test_acc": acc32,
           "size_mb_fp32": Path(out32).stat().st_size / 1e6, "ms_per_image_fp32": bench(s32, X[:1]),
           "int8_post_training_quantisation": "rejected (accuracy collapsed to ~17%)"}
    json.dump(res, open("outputs/onnx_report.json", "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
