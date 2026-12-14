"""Lightweight OFFLINE inference - needs only numpy, opencv and onnxruntime (no PyTorch).
Runs on a Raspberry Pi / old laptop.   python infer_offline.py leaf.jpg [--lang hi]
(Grad-CAM and the 'not sure' detector need PyTorch; this path gives class + severity + advice.)
"""
import argparse, json
import cv2, numpy as np, onnxruntime as ort

from fasalrakshak import knowledge as K
from fasalrakshak.severity import estimate_severity

MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)

ap = argparse.ArgumentParser(); ap.add_argument("image"); ap.add_argument("--lang", default="en")
a = ap.parse_args()
rgb = cv2.cvtColor(cv2.imread(a.image), cv2.COLOR_BGR2RGB)
x = ((cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
sess = ort.InferenceSession("weights/fasalrakshak.onnx", providers=["CPUExecutionProvider"])
lg = sess.run(None, {"image": x})[0][0]; p = np.exp(lg - lg.max()); p /= p.sum()
classes = K.class_names(); i = int(p.argmax()); d = K.get(classes[i]); hi = a.lang == "hi"
sev = estimate_severity(rgb)
print(f"{d.crop_hi if hi else d.crop_en} - {d.name_hi if hi else d.name_en}   ({p[i]*100:.1f}% sure)")
print(f"{'नुकसान' if hi else 'Damage'}: {sev.percent:.1f}% ({sev.band_hi if hi else sev.band_en})")
for s in (d.organic_hi if hi else d.organic_en) + (d.chemical_hi if hi else d.chemical_en): print(" -", s)
