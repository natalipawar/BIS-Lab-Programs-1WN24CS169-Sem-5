
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

print("Natali Pawar")
print("1WN24CS169")

# 1. Load and preprocess image dataset
data = load_digits()
X = data.images.reshape(len(data.images), -1)
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Feature extraction using PCA
pca = PCA(n_components=8)
X_train = pca.fit_transform(X_train)
X_test = pca.transform(X_test)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 3. GEP parameters
POP_SIZE = 20
MAX_ITER = 15
HEAD = 5
TAIL = HEAD + 1
GENE_LENGTH = HEAD + TAIL
NUM_CLASSES = 10

FUNCTIONS = ["+", "-", "*", "/"]
TERMINALS = ["x" + str(i) for i in range(8)]
SYMBOLS = FUNCTIONS + TERMINALS

rng = np.random.default_rng(42)

# 4. Generate random GEP chromosome
def create_individual():
    individual = []

    for i in range(NUM_CLASSES):
        gene = []

        for j in range(GENE_LENGTH):
            if j < HEAD:
                gene.append(rng.choice(SYMBOLS))
            else:
                gene.append(rng.choice(TERMINALS))

        individual.append(gene)

    return np.array(individual, dtype=object)


# 5. Decode gene into expression tree
def decode_gene(gene):
    index = [0]

    def build():
        symbol = gene[index[0]]
        index[0] += 1

        if symbol in FUNCTIONS:
            left = build()
            right = build()
            return (symbol, left, right)

        return symbol

    return build()


# 6. Evaluate expression tree
def evaluate_tree(tree, X):

    if isinstance(tree, str):
        feature = int(tree[1:])
        return X[:, feature]

    operator, left, right = tree

    a = evaluate_tree(left, X)
    b = evaluate_tree(right, X)

    if operator == "+":
        return a + b

    if operator == "-":
        return a - b

    if operator == "*":
        return a * b

    if operator == "/":
        return a / np.where(np.abs(b) < 0.001, 0.001, b)


# 7. Generate classification scores
def predict_scores(individual, X):
    scores = np.zeros((len(X), NUM_CLASSES))

    for i in range(NUM_CLASSES):
        tree = decode_gene(individual[i])
        scores[:, i] = evaluate_tree(tree, X)

    return scores


# 8. Calculate cross-entropy fitness
def fitness_function(individual):
    scores = predict_scores(individual, X_train)

    scores = scores - np.max(scores, axis=1, keepdims=True)

    exp_scores = np.exp(np.clip(scores, -50, 50))
    probabilities = exp_scores / np.sum(
        exp_scores, axis=1, keepdims=True
    )

    loss = -np.mean(
        np.log(probabilities[np.arange(len(y_train)), y_train] + 1e-10)
    )

    return loss


# 9. Selection using tournament selection
def selection(population, fitness):

    candidates = rng.choice(
        len(population), size=3, replace=False
    )

    winner = candidates[np.argmin(fitness[candidates])]

    return population[winner].copy()


# 10. Crossover
def crossover(parent1, parent2):

    p1 = parent1.flatten()
    p2 = parent2.flatten()

    point = rng.integers(1, len(p1))

    child1 = np.concatenate((p1[:point], p2[point:]))
    child2 = np.concatenate((p2[:point], p1[point:]))

    return (
        child1.reshape(NUM_CLASSES, GENE_LENGTH),
        child2.reshape(NUM_CLASSES, GENE_LENGTH)
    )


# 11. Mutation
def mutation(individual, rate=0.08):

    child = individual.copy()

    for i in range(NUM_CLASSES):
        for j in range(GENE_LENGTH):

            if rng.random() < rate:

                if j < HEAD:
                    child[i, j] = rng.choice(SYMBOLS)
                else:
                    child[i, j] = rng.choice(TERMINALS)

    return child


# 12. Initialize population
population = [
    create_individual() for i in range(POP_SIZE)
]

best_fitness = float("inf")
best_solution = None

# 13. GEP evolution
for generation in range(MAX_ITER):

    fitness = np.array([
        fitness_function(ind) for ind in population
    ])

    best_index = np.argmin(fitness)

    if fitness[best_index] < best_fitness:
        best_fitness = fitness[best_index]
        best_solution = population[best_index].copy()

    print(
        "Generation:", generation + 1,
        "Best Fitness:", round(best_fitness, 4)
    )

    new_population = [best_solution.copy()]

    while len(new_population) < POP_SIZE:

        parent1 = selection(population, fitness)
        parent2 = selection(population, fitness)

        child1, child2 = crossover(parent1, parent2)

        child1 = mutation(child1)
        child2 = mutation(child2)

        new_population.append(child1)

        if len(new_population) < POP_SIZE:
            new_population.append(child2)

    population = new_population


# 14. Test the best evolved classifier
scores = predict_scores(best_solution, X_test)

predictions = np.argmax(scores, axis=1)

accuracy = np.mean(predictions == y_test) * 100

print("\nBest Fitness:", round(best_fitness, 4))
print("Test Accuracy:", round(accuracy, 2), "%")

print("\nActual Labels:   ", y_test[:15])
print("Predicted Labels:", predictions[:15])
