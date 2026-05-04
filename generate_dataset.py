import numpy as np
import subprocess
import csv
np.random.seed(42)
radii = np.concatenate([
    np.linspace(0.02, 0.08, 60),
    np.linspace(0.02, 0.03, 15),
    np.linspace(0.07, 0.08, 15)
])
data = []

print("Running CFD simulations...\n")

for r in radii:

    result = subprocess.check_output(
        ["python3", "fenics_solver.py", str(r)]
    )

    output = result.decode()

    # take last line (drag value)
    drag = float(output.strip().split("\n")[-1])

    print(f"radius={r:.4f} drag={drag:.6f}")

    data.append([r, drag])

with open("cfd_dataset.csv","w",newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["radius","drag"])
    data = np.array(data)
    np.random.shuffle(data)
    writer.writerows(data)

print("\nDataset saved to cfd_dataset.csv")