#!/usr/bin/env python
# coding: utf-8
"""
Iris flower classification with k-Nearest Neighbors (k-NN), using only PyTorch.

Goal: predict the species of an iris flower from four measurements.
Flow: load data -> explore -> split -> build model -> fit -> predict -> evaluate
"""

import torch

# CODE 13-1: Load the dataset
# PyTorch has no built-in Iris dataset, so the 150 samples are written here.
# Each row is one flower (a "sample"); each column is one measurement (a "feature").
# Rows 0-49 are setosa, 50-99 are versicolor, and 100-149 are virginica.
iris_data = [
    [5.1, 3.5, 1.4, 0.2], [4.9, 3.0, 1.4, 0.2], [4.7, 3.2, 1.3, 0.2],
    [4.6, 3.1, 1.5, 0.2], [5.0, 3.6, 1.4, 0.2], [5.4, 3.9, 1.7, 0.4],
    [4.6, 3.4, 1.4, 0.3], [5.0, 3.4, 1.5, 0.2], [4.4, 2.9, 1.4, 0.2],
    [4.9, 3.1, 1.5, 0.1], [5.4, 3.7, 1.5, 0.2], [4.8, 3.4, 1.6, 0.2],
    [4.8, 3.0, 1.4, 0.1], [4.3, 3.0, 1.1, 0.1], [5.8, 4.0, 1.2, 0.2],
    [5.7, 4.4, 1.5, 0.4], [5.4, 3.9, 1.3, 0.4], [5.1, 3.5, 1.4, 0.3],
    [5.7, 3.8, 1.7, 0.3], [5.1, 3.8, 1.5, 0.3], [5.4, 3.4, 1.7, 0.2],
    [5.1, 3.7, 1.5, 0.4], [4.6, 3.6, 1.0, 0.2], [5.1, 3.3, 1.7, 0.5],
    [4.8, 3.4, 1.9, 0.2], [5.0, 3.0, 1.6, 0.2], [5.0, 3.4, 1.6, 0.4],
    [5.2, 3.5, 1.5, 0.2], [5.2, 3.4, 1.4, 0.2], [4.7, 3.2, 1.6, 0.2],
    [4.8, 3.1, 1.6, 0.2], [5.4, 3.4, 1.5, 0.4], [5.2, 4.1, 1.5, 0.1],
    [5.5, 4.2, 1.4, 0.2], [4.9, 3.1, 1.5, 0.2], [5.0, 3.2, 1.2, 0.2],
    [5.5, 3.5, 1.3, 0.2], [4.9, 3.6, 1.4, 0.1], [4.4, 3.0, 1.3, 0.2],
    [5.1, 3.4, 1.5, 0.2], [5.0, 3.5, 1.3, 0.3], [4.5, 2.3, 1.3, 0.3],
    [4.4, 3.2, 1.3, 0.2], [5.0, 3.5, 1.6, 0.6], [5.1, 3.8, 1.9, 0.4],
    [4.8, 3.0, 1.4, 0.3], [5.1, 3.8, 1.6, 0.2], [4.6, 3.2, 1.4, 0.2],
    [5.3, 3.7, 1.5, 0.2], [5.0, 3.3, 1.4, 0.2], [7.0, 3.2, 4.7, 1.4],
    [6.4, 3.2, 4.5, 1.5], [6.9, 3.1, 4.9, 1.5], [5.5, 2.3, 4.0, 1.3],
    [6.5, 2.8, 4.6, 1.5], [5.7, 2.8, 4.5, 1.3], [6.3, 3.3, 4.7, 1.6],
    [4.9, 2.4, 3.3, 1.0], [6.6, 2.9, 4.6, 1.3], [5.2, 2.7, 3.9, 1.4],
    [5.0, 2.0, 3.5, 1.0], [5.9, 3.0, 4.2, 1.5], [6.0, 2.2, 4.0, 1.0],
    [6.1, 2.9, 4.7, 1.4], [5.6, 2.9, 3.6, 1.3], [6.7, 3.1, 4.4, 1.4],
    [5.6, 3.0, 4.5, 1.5], [5.8, 2.7, 4.1, 1.0], [6.2, 2.2, 4.5, 1.5],
    [5.6, 2.5, 3.9, 1.1], [5.9, 3.2, 4.8, 1.8], [6.1, 2.8, 4.0, 1.3],
    [6.3, 2.5, 4.9, 1.5], [6.1, 2.8, 4.7, 1.2], [6.4, 2.9, 4.3, 1.3],
    [6.6, 3.0, 4.4, 1.4], [6.8, 2.8, 4.8, 1.4], [6.7, 3.0, 5.0, 1.7],
    [6.0, 2.9, 4.5, 1.5], [5.7, 2.6, 3.5, 1.0], [5.5, 2.4, 3.8, 1.1],
    [5.5, 2.4, 3.7, 1.0], [5.8, 2.7, 3.9, 1.2], [6.0, 2.7, 5.1, 1.6],
    [5.4, 3.0, 4.5, 1.5], [6.0, 3.4, 4.5, 1.6], [6.7, 3.1, 4.7, 1.5],
    [6.3, 2.3, 4.4, 1.3], [5.6, 3.0, 4.1, 1.3], [5.5, 2.5, 4.0, 1.3],
    [5.5, 2.6, 4.4, 1.2], [6.1, 3.0, 4.6, 1.4], [5.8, 2.6, 4.0, 1.2],
    [5.0, 2.3, 3.3, 1.0], [5.6, 2.7, 4.2, 1.3], [5.7, 3.0, 4.2, 1.2],
    [5.7, 2.9, 4.2, 1.3], [6.2, 2.9, 4.3, 1.3], [5.1, 2.5, 3.0, 1.1],
    [5.7, 2.8, 4.1, 1.3], [6.3, 3.3, 6.0, 2.5], [5.8, 2.7, 5.1, 1.9],
    [7.1, 3.0, 5.9, 2.1], [6.3, 2.9, 5.6, 1.8], [6.5, 3.0, 5.8, 2.2],
    [7.6, 3.0, 6.6, 2.1], [4.9, 2.5, 4.5, 1.7], [7.3, 2.9, 6.3, 1.8],
    [6.7, 2.5, 5.8, 1.8], [7.2, 3.6, 6.1, 2.5], [6.5, 3.2, 5.1, 2.0],
    [6.4, 2.7, 5.3, 1.9], [6.8, 3.0, 5.5, 2.1], [5.7, 2.5, 5.0, 2.0],
    [5.8, 2.8, 5.1, 2.4], [6.4, 3.2, 5.3, 2.3], [6.5, 3.0, 5.5, 1.8],
    [7.7, 3.8, 6.7, 2.2], [7.7, 2.6, 6.9, 2.3], [6.0, 2.2, 5.0, 1.5],
    [6.9, 3.2, 5.7, 2.3], [5.6, 2.8, 4.9, 2.0], [7.7, 2.8, 6.7, 2.0],
    [6.3, 2.7, 4.9, 1.8], [6.7, 3.3, 5.7, 2.1], [7.2, 3.2, 6.0, 1.8],
    [6.2, 2.8, 4.8, 1.8], [6.1, 3.0, 4.9, 1.8], [6.4, 2.8, 5.6, 2.1],
    [7.2, 3.0, 5.8, 1.6], [7.4, 2.8, 6.1, 1.9], [7.9, 3.8, 6.4, 2.0],
    [6.4, 2.8, 5.6, 2.2], [6.3, 2.8, 5.1, 1.5], [6.1, 2.6, 5.6, 1.4],
    [7.7, 3.0, 6.1, 2.3], [6.3, 3.4, 5.6, 2.4], [6.4, 3.1, 5.5, 1.8],
    [6.0, 3.0, 4.8, 1.8], [6.9, 3.1, 5.4, 2.1], [6.7, 3.1, 5.6, 2.4],
    [6.9, 3.1, 5.1, 2.3], [5.8, 2.7, 5.1, 1.9], [6.8, 3.2, 5.9, 2.3],
    [6.7, 3.3, 5.7, 2.5], [6.7, 3.0, 5.2, 2.3], [6.3, 2.5, 5.0, 1.9],
    [6.5, 3.0, 5.2, 2.0], [6.2, 3.4, 5.4, 2.3], [5.9, 3.0, 5.1, 1.8],
]

iris = {
    # Features: float tensor of shape (150, 4)
    'data': torch.tensor(iris_data, dtype=torch.float64),
    # Labels (class indices): [0]*50 + [1]*50 + [2]*50, shape (150,)
    'target': torch.arange(3).repeat_interleave(50),
    # Class index -> species name
    'target_names': ['setosa', 'versicolor', 'virginica'],
    # Meaning of each column in 'data'
    'feature_names': ['sepal length (cm)', 'sepal width (cm)',
                      'petal length (cm)', 'petal width (cm)'],
}

# CODE 13-2: See what the dataset dictionary contains
print('iris keys:', iris.keys())

# CODE 13-3: Look at the first 5 samples (slicing [:5] takes rows 0 to 4)
print('data:\n', iris['data'][:5])

# CODE 13-4: Check the feature (column) names
print('feature names:', iris['feature_names'])

# CODE 13-5: Look at the first 5 labels
print('target:\n', iris['target'][:5])

# CODE 13-6: Check which species each label number stands for
print('target names:', iris['target_names'])

# CODE 13-7: Check the tensor shapes
# data is (samples, features); target has one label per sample.
print('data shape:', iris['data'].shape)
print('target shape:', iris['target'].shape)


# CODE 13-8: Split into a training set and a test set
# We test on data the model has never seen to measure how well it generalizes.
def train_test_split(X, y, test_size=0.25, seed=0):
    """Shuffle the samples, then split them into train and test parts."""
    # A seeded generator gives the same "random" order on every run.
    generator = torch.Generator().manual_seed(seed)
    # Shuffling is essential here because the data is sorted by class.
    indices = torch.randperm(len(X), generator=generator)

    n_test = round(len(X) * test_size)
    test_idx, train_idx = indices[:n_test], indices[n_test:]

    # Use the same indices for X and y so that each sample keeps its label.
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


X_train, X_test, y_train, y_test = train_test_split(iris['data'], iris['target'])
print(X_train.shape, y_train.shape)
print(X_test.shape, y_test.shape)


# CODE 13-9: Define the k-NN classifier
# k-NN idea: find the k training samples closest to a new sample,
# then let those neighbors vote on its class.
class KNeighborsClassifier:
    def __init__(self, n_neighbors=3):
        self.n_neighbors = n_neighbors  # k: the number of voters

    def fit(self, X, y):
        """k-NN learns no weights; "training" just stores the data."""
        self.X_train = X
        self.y_train = y
        self.n_classes = int(y.max()) + 1
        return self

    def predict(self, X):
        """Return the predicted class index for each row of X."""
        # 1. Euclidean distance from every input to every training sample
        #    Result shape: (number of inputs, number of training samples)
        distances = torch.cdist(X, self.X_train)

        # 2. Positions of the k smallest distances, shape: (inputs, k)
        neighbor_idx = distances.topk(self.n_neighbors, largest=False).indices

        # 3. Labels of those neighbors, shape: (inputs, k)
        neighbor_labels = self.y_train[neighbor_idx]

        # 4. Count the votes: one-hot (inputs, k, classes) -> sum over k
        votes = torch.nn.functional.one_hot(neighbor_labels, self.n_classes).sum(dim=1)

        # 5. The class with the most votes wins (a tie goes to the smaller index)
        return votes.argmax(dim=1)

    def score(self, X, y):
        """Accuracy = fraction of predictions that match the true labels."""
        return (self.predict(X) == y).double().mean().item()


knn = KNeighborsClassifier(n_neighbors=3)

# CODE 13-10: Train the model (use only the training set)
knn.fit(X_train, y_train)

# CODE 13-11: Make one new flower to classify
# The input must be 2-D, (samples, features), hence the double brackets.
# The dtype must match the training data.
X_new = torch.tensor([[6, 3.5, 5, 1.5]], dtype=torch.float64)

# CODE 13-12: Predict its class index
pred = knn.predict(X_new)
print(pred)

# CODE 13-13: Convert the class index into a species name
# A Python list cannot be indexed by a tensor, so convert one element at a time.
print([iris['target_names'][i] for i in pred.tolist()])

# CODE 13-14: Predict the whole test set and compare with the true labels
y_pred = knn.predict(X_test)
print('test set predictions:\n', y_pred)
print('test set true targets:\n', y_test)

# CODE 13-15: Evaluate accuracy
# A training score far above the test score is a sign of overfitting.
print(f'train accuracy: {knn.score(X_train, y_train):.3f}')
print(f'test accuracy: {knn.score(X_test, y_test):.3f}')
