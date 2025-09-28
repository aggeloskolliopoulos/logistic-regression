#!/usr/bin/env python3
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))

def add_intercept(X: np.ndarray) -> np.ndarray:
    return np.c_[np.ones((X.shape[0], 1)), X]

def map_poly_features(X: np.ndarray, degree: int) -> np.ndarray:
    if degree <= 1 or X.shape[1] != 2:
        return X
    x1, x2 = X[:, 0], X[:, 1]
    feats = [x1, x2]
    for i in range(2, degree + 1):
        for j in range(i + 1):
            feats.append((x1 ** (i - j)) * (x2 ** j))
    return np.column_stack(feats)

def compute_cost_and_grad(theta: np.ndarray, X: np.ndarray, y: np.ndarray, lambda_: float):
    m = len(y)
    h = sigmoid(X @ theta)
    eps = 1e-12
    cost = (-1.0/m) * (y @ np.log(h + eps) + (1 - y) @ np.log(1 - h + eps))
    reg = (lambda_ / (2*m)) * np.sum(theta[1:] ** 2)
    cost = cost + reg
    grad = (1.0/m) * (X.T @ (h - y))
    grad[1:] += (lambda_ / m) * theta[1:]
    return cost, grad

def gradient_descent(X, y, alpha=0.01, epochs=5000, lambda_=0.0, verbose=False):
    theta = np.zeros(X.shape[1])
    history = []
    for t in range(epochs):
        cost, grad = compute_cost_and_grad(theta, X, y, lambda_)
        theta -= alpha * grad
        if verbose and (t % max(1, epochs // 10) == 0 or t == epochs - 1):
            print(f"epoch {t:6d}  cost={cost:.6f}")
        history.append(cost)
    return theta, history

def predict(X, theta, threshold=0.5):
    return (sigmoid(X @ theta) >= threshold).astype(int)

def plot_boundary_2d(X_raw, y, theta, degree):
    if X_raw.shape[1] != 2:
        return
    x_min, x_max = X_raw[:,0].min()-0.5, X_raw[:,0].max()+0.5
    y_min, y_max = X_raw[:,1].min()-0.5, X_raw[:,1].max()+0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
    grid = np.c_[xx.ravel(), yy.ravel()]
    grid_mapped = map_poly_features(grid, degree)
    grid_mapped = add_intercept(grid_mapped)
    zz = sigmoid(grid_mapped @ theta).reshape(xx.shape)
    plt.figure()
    plt.contour(xx, yy, zz, levels=[0.5])
    plt.scatter(X_raw[y==0,0], X_raw[y==0,1], s=18, label="class 0")
    plt.scatter(X_raw[y==1,0], X_raw[y==1,1], s=18, label="class 1")
    plt.title("Decision Boundary")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()
    plt.show()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--xcols", nargs="+", required=True)
    ap.add_argument("--ycol", type=str, required=True)
    ap.add_argument("--degree", type=int, default=1)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=5000)
    ap.add_argument("--lambda", dest="lambda_", type=float, default=0.0)
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    X_raw = df[args.xcols].to_numpy(dtype=float)
    y = df[args.ycol].to_numpy(dtype=int)

    X_mapped = map_poly_features(X_raw, args.degree)
    X = add_intercept(X_mapped)

    theta, history = gradient_descent(X, y, alpha=args.alpha, epochs=args.epochs, lambda_=args.lambda_, verbose=args.verbose)
    preds = predict(X, theta)
    acc = (preds == y).mean()

    print(f"Training accuracy: {acc*100:.2f}%")
    print("Parameters:", theta.tolist())

    plt.figure()
    plt.plot(history)
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Cost")
    plt.tight_layout()
    plt.show()

    if args.plot:
        plot_boundary_2d(X_raw, y, theta, args.degree)

if __name__ == "__main__":
    main()
