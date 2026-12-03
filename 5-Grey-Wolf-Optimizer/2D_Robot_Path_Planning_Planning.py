import numpy as np
import matplotlib.pyplot as plt

print("Natali Pawar")
print("1WN24CS169")

# 1. Define robot environment
start = np.array([0, 0])
goal = np.array([10, 10])

obstacles = [
    (3, 3, 1),
    (6, 5, 1),
    (7, 8, 0.8)
]

# 2. Initialize GWO parameters
N = 30
MAX_ITER = 150
dim = 6                  # 3 waypoints (x, y)
lower, upper = 0, 10
penalty_weight = 1000

# 3. Calculate distance from point to line segment
def segment_distance(a, b, center):
    ab = b - a
    t = np.dot(center - a, ab) / (np.dot(ab, ab) + 1e-10)
    t = np.clip(t, 0, 1)
    closest = a + t * ab
    return np.linalg.norm(center - closest)

# 4. Fitness function
def fitness(X):
    points = [start] + list(X.reshape(3, 2)) + [goal]

    length = sum(
        np.linalg.norm(points[i+1] - points[i])
        for i in range(len(points)-1)
    )

    penalty = 0

    for i in range(len(points)-1):
        for ox, oy, radius in obstacles:
            center = np.array([ox, oy])
            d = segment_distance(points[i], points[i+1], center)

            if d < radius + 0.3:
                penalty += (radius + 0.3 - d) ** 2

    return length + penalty_weight * penalty

# 5. Initialize wolves randomly
wolves = np.random.uniform(lower, upper, (N, dim))

# 6. GWO optimization
for iteration in range(MAX_ITER):

    scores = np.array([fitness(w) for w in wolves])
    order = np.argsort(scores)

    alpha = wolves[order[0]].copy()
    beta = wolves[order[1]].copy()
    delta = wolves[order[2]].copy()

    a = 2 - 2 * iteration / MAX_ITER

    for i in range(N):
        r1, r2 = np.random.rand(dim), np.random.rand(dim)
        A1, C1 = 2*a*r1 - a, 2*r2
        D1 = abs(C1 * alpha - wolves[i])
        X1 = alpha - A1 * D1

        r1, r2 = np.random.rand(dim), np.random.rand(dim)
        A2, C2 = 2*a*r1 - a, 2*r2
        D2 = abs(C2 * beta - wolves[i])
        X2 = beta - A2 * D2

        r1, r2 = np.random.rand(dim), np.random.rand(dim)
        A3, C3 = 2*a*r1 - a, 2*r2
        D3 = abs(C3 * delta - wolves[i])
        X3 = delta - A3 * D3

        wolves[i] = np.clip(
            (X1 + X2 + X3) / 3, lower, upper
        )

# 7. Find best path
scores = np.array([fitness(w) for w in wolves])
best_path = wolves[np.argmin(scores)].reshape(3, 2)
points = [start] + list(best_path) + [goal]

print("Best Path:")
for p in points:
    print(np.round(p, 2))

print("Path Length:", round(
    sum(np.linalg.norm(points[i+1] - points[i])
        for i in range(len(points)-1)), 2
))
print("Fitness:", round(min(scores), 2))

# 8. Plot the path
for ox, oy, radius in obstacles:
    plt.gca().add_patch(
        plt.Circle((ox, oy), radius, color="red", alpha=0.4)
    )

path = np.array(points)
plt.plot(path[:, 0], path[:, 1], "b-o", label="Robot Path")
plt.scatter(*start, marker="s", label="Start")
plt.scatter(*goal, marker="*", label="Goal")

plt.xlim(0, 10)
plt.ylim(0, 10)
plt.grid()
plt.legend()
plt.title("GWO Robot Path Planning")
plt.xlabel("X")
plt.ylabel("Y")
plt.show()
