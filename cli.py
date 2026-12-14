"""Command-line diagnosis with a saved visual report.   python cli.py leaf.jpg --lang hi --temp 22 --hum 92"""
import argparse
import cv2, numpy as np
from fasalrakshak import knowledge as K
from fasalrakshak.diagnose import URGENCY_TEXT, Diagnoser

ap = argparse.ArgumentParser(); ap.add_argument("image"); ap.add_argument("--lang", default="en", choices=["en", "hi"])
ap.add_argument("--temp", type=float); ap.add_argument("--hum", type=float); ap.add_argument("--out", default="report.jpg")
a = ap.parse_args(); hi = a.lang == "hi"
rgb = cv2.cvtColor(cv2.imread(a.image), cv2.COLOR_BGR2RGB)
d = Diagnoser().diagnose(rgb, a.temp, a.hum); s = d.disease
print(f"verdict   : {d.verdict}\ndiagnosis : {s.crop_hi if hi else s.crop_en} - {s.name_hi if hi else s.name_en} ({d.confidence*100:.1f}%)")
print(f"damage    : {d.severity.percent:.1f}% ({d.severity.band_hi if hi else d.severity.band_en})  spots={d.severity.n_spots}")
print(f"urgency   : {URGENCY_TEXT[d.urgency][1 if hi else 0]}")
if d.risk is not None: print(f"weather   : {(K.RISK_LEVELS_HI if hi else K.RISK_LEVELS)[d.risk]}")
for en, h in d.notes: print("note      :", h if hi else en)
r = lambda z: cv2.resize(z, (320, 320))
cv2.imwrite(a.out, cv2.cvtColor(np.hstack([r(rgb), r(d.heatmap), r(d.severity.overlay)]), cv2.COLOR_RGB2BGR)); print("saved", a.out)
