import json
from collections import defaultdict

det_path = "data/detections/6.json"

with open(det_path, "r") as f:
    detections = json.load(f)

by_frame = defaultdict(list)
for d in detections:
    by_frame[int(d["frame"])].append(d["category"])

for f in sorted(by_frame.keys()):
    print(f"Frame {f}: {by_frame[f]}")
