import random

random.seed(42)
N = 150
a = [1.5, 0.5, -0.25]
b = [0.6, 0.3]

v = [random.gauss(0.0, 1.0) for _ in range(N)]
y = [0.0] * N
for k in range(N):
    y[k] = a[0] + v[k]
    if k >= 1: y[k] += a[1] * y[k - 1] + b[0] * v[k - 1]
    if k >= 2: y[k] += a[2] * y[k - 2] + b[1] * v[k - 2]

with open("test.txt", "w") as f:
    f.write("a0 = 1.5\na1 = 0.5\na2 = -0.25\nb1 = 0.6\nb2 = 0.3\n")
with open("v.txt", "w") as f:
    f.write("\n".join(f"{val:.8f}" for val in v))
with open("y.txt", "w") as f:
    f.write("\n".join(f"{val:.8f}" for val in y))