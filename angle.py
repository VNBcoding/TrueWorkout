import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO

VIDEO = "squat.mp4"
HIP, KNEE, ANKLE = 12, 14, 16   # right side

def angle(a, b, c):
    """Angle at point b, in degrees."""
    v1, v2 = a - b, c - b
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))

model = YOLO("yolo11n-pose.pt")

angles = []

for frame in model(VIDEO, stream=True, verbose=False):
    if len(frame.boxes) == 0:            # nobody found
        angles.append(np.nan)
        continue
    points = frame.keypoints.xy[0].cpu().numpy()
    sure = frame.keypoints.conf[0].cpu().numpy()
    if min(sure[HIP], sure[KNEE], sure[ANKLE]) < 0.5:   # not sure
        angles.append(np.nan)
        continue
    angles.append(angle(points[HIP], points[KNEE], points[ANKLE]))

plt.plot(angles)
plt.xlabel("Frame")
plt.ylabel("Knee angle (degrees)")
plt.savefig("angles.png")
print("Frames:", len(angles), "| Unsure:", int(np.isnan(angles).sum()))
np.save("angles.npy", angles)