import cv2
from ultralytics import YOLO
from reps import reps, DEEP

VIDEO = "squat.mp4"
HIP, KNEE, ANKLE = 12, 14, 16   # right side

model = YOLO("yolo11n-pose.pt")
video = cv2.VideoCapture(VIDEO)

for number, rep in enumerate(reps, start=1):
    # Jump to the lowest frame of this rep
    video.set(cv2.CAP_PROP_POS_FRAMES, rep["frame"])
    ok, image = video.read()
    if not ok:
        print("Could not read frame", rep["frame"])
        continue

    # Find the body points and draw the leg
    points = model(image, verbose=False)[0].keypoints.xy[0].cpu().numpy().astype(int)
    hip, knee, ankle = [tuple(map(int, points[p])) for p in (HIP, KNEE, ANKLE)]
    cv2.line(image, hip, knee, (0, 255, 255), 4)
    cv2.line(image, knee, ankle, (0, 255, 255), 4)
    for dot in (hip, knee, ankle):
        cv2.circle(image, dot, 7, (0, 0, 255), -1)

    # Write the result on the picture
    result = "deep" if rep["lowest"] <= DEEP else "too shallow"
    text = f"Rep {number}: {rep['lowest']:.0f} degrees - {result}"
    cv2.putText(image, text, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

    cv2.imwrite(f"proof_rep{number}.png", image)
    print("Saved", f"proof_rep{number}.png")