import numpy as np


def binary_entropy(p):
    p = np.asarray(p, dtype=np.float64)
    p = np.clip(p, 1e-10, 1 - 1e-10)
    H = -p * np.log2(p) - (1-p) * np.log2(1-p)
    return H

def entropy_map(probabilities):
    return binary_entropy(probabilities)

def total_entropy(probabilities):
    return np.sum(binary_entropy(probabilities))

def average_entropy(probabilities):
    return np.mean(binary_entropy(probabilities)) 
    

if __name__ == "__main__":

    probabilities = np.array([
        0.01, 0.1, 0.3, 0.5,
        0.7, 0.9, 0.99
    ])

    print("Probabilities:")
    print(probabilities)

    print("Entropy:")
    print(binary_entropy(probabilities))
