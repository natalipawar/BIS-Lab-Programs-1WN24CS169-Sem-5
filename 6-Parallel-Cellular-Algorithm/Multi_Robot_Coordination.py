import numpy as np

print("Natali Pawar")
print("1WN24CS169")

# 1. Initialize parameters
N = 9
MAX_ITER = 100

# 2. Initialize cells randomly
cell = np.random.uniform(-10, 10, N)

# 3. Define neighborhood (left and right cells)
def GetNeighbors(i):
    return [(i - 1) % N, (i + 1) % N]

# 4. Fitness function
def fitness(x):
    return x * x

best = cell[0]

# 5. Main PCA iterations
for iteration in range(MAX_ITER):

    old_cell = cell.copy()
    new_cell = old_cell.copy()

    for i in range(N):

        fitness_values = [fitness(x) for x in old_cell]

        neighbor = GetNeighbors(i)

        best_neighbor = min(
            neighbor, key=lambda j: fitness_values[j]
        )

        if fitness_values[best_neighbor] < fitness_values[i]:
            new_cell[i] = old_cell[best_neighbor]

    # Update all cells together
    cell = new_cell.copy()

    # Track global best solution
    for i in range(N):
        if fitness(cell[i]) < fitness(best):
            best = cell[i]

# 6. Display output
print("Best Solution:", round(best, 4))
print("Best Fitness:", round(fitness(best), 4))
