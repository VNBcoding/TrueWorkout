import numpy as np

DOWN = 140    # below this, a rep has started
UP = 160      # above this, she is standing again
DEEP = 90     # lowest angle must reach this to count as deep

def find_reps(angles):
    """Return a list of reps, each with its lowest angle and frame."""
    reps = []
    state = "waiting"        # wait until we first see her standing
    lowest, lowest_frame = 180, 0

    for i, a in enumerate(angles):
        if np.isnan(a):
            continue
        if state == "waiting" and a > UP:
            state = "up"
        elif state == "up" and a < DOWN:
            state = "down"
            lowest, lowest_frame = a, i
        elif state == "down":
            if a < lowest:
                lowest, lowest_frame = a, i
            if a > UP:
                reps.append({"lowest": lowest, "frame": lowest_frame})
                state = "up"
    return reps

angles = np.load("angles.npy")
reps = find_reps(angles)

print("Reps:", len(reps))
for number, rep in enumerate(reps, start=1):
    result = "deep" if rep["lowest"] <= DEEP else "too shallow"
    print(f"Rep {number}: {rep['lowest']:.0f} degrees at frame {rep['frame']} -> {result}")