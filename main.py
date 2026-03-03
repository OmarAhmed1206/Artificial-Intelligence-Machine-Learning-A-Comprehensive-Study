
from preprocessing import (
    load_data,
    remove_duplicates,
    encode_features,
    remove_impossible_outliers,
    scale_data,
    select_features,
    save_processed
)
import pandas as pd
import numpy as np
from LogisticAndDecision import *
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix,ConfusionMatrixDisplay
from sklearn.neighbors import KNeighborsClassifier
from tkinter import *
from tkinter.ttk import Treeview
import matplotlib.pyplot as plt

def main():
    # 1. Load
    train, test = load_data('train.csv', 'test.csv')

    # 2. Duplicates
    train_clean = remove_duplicates(train)

    # 3. Split
    X_train = train_clean.drop(columns=['price', 'rating'])
    Y_train = train_clean['price']
    X_test = test.drop(columns=['price', 'rating'])

    # 4. Encode
    X_train, X_test, Y_train_encoded, numerical_cols = encode_features(X_train, X_test, Y_train)

    # 5. Outlier Removal
    X_train_clean, Y_train_clean = remove_impossible_outliers(X_train, Y_train_encoded, numerical_cols)

    # 6. Scaling
    X_train_clean, X_test = scale_data(X_train_clean, X_test, numerical_cols)

    # 7. Feature Selection
    X_train_final, X_test_final, selected_cols = select_features(X_train_clean, Y_train_clean, X_test, k=20)

    # 8. Save
    save_processed(X_train_final, X_test_final, Y_train_clean)

    print("\n✔ PREPROCESSING COMPLETED!")

    # ------------------------------------ MODAL LOGISTIC AND DECISION TREE  ---------------------------------- #
    X, y = load_processed_data()

    # FIXED VARIABLE NAMES HERE ONLY
    X_train_exp, X_val_exp, y_train_exp, y_val_exp = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ---------------- Logistic Regression Experiments ----------------
    print("\n=== Logistic Regression Hyperparameter Experiments ===")

    C_options = [0.01, 0.1, 1.0, 10.0]
    iter_options = [100, 200, 300]
    best_lr_acc = 0
    best_lr_model = None
    best_lr_params = {}

    for C in C_options:
        for max_iter in iter_options:
            model = LogisticRegression(C=C, max_iter=max_iter, solver="liblinear")
            acc, _ = evaluate_model(model, X_train_exp, X_val_exp, y_train_exp, y_val_exp)

            print(f"C={C}, max_iter={max_iter} → Accuracy={acc:.4f}")

            if acc > best_lr_acc:
                best_lr_acc = acc
                best_lr_model = model
                best_lr_params = {"C": C, "max_iter": max_iter}

    print("\nBest Logistic Regression Params:", best_lr_params)
    print("Best LR Accuracy:", best_lr_acc)
    print("""
    How the LR hyperparameters affect performance:
    - Higher C = weaker regularization → risk of overfitting.
    - Lower C = stronger regularization → risk of underfitting.
    - max_iter controls convergence. Too low may stop early.
    """)

    # ---------------- Decision Tree Experiments ----------------
    print("\n=== Decision Tree Hyperparameter Experiments ===")

    depth_options = [3, 5, 8, 12]
    split_options = [2, 5, 10]

    best_dt_acc = 0
    best_dt_model = None
    best_dt_params = {}

    for depth in depth_options:
        for min_split in split_options:
            model = DecisionTreeClassifier(
                max_depth=depth,
                min_samples_split=min_split,
                random_state=42
            )

            acc, _ = evaluate_model(model, X_train_exp, X_val_exp, y_train_exp, y_val_exp)

            print(f"max_depth={depth}, min_samples_split={min_split} → Accuracy={acc:.4f}")

            if acc > best_dt_acc:
                best_dt_acc = acc
                best_dt_model = model
                best_dt_params = {"max_depth": depth, "min_samples_split": min_split}

    print("\nBest Decision Tree Params:", best_dt_params)
    print("Best DT Accuracy:", best_dt_acc)
    print("""
    Decision Tree Hyperparameter Effects:
    - max_depth controls model complexity (deep trees can overfit).
    - min_samples_split prevents the tree from splitting too aggressively.
    """)

    # ---------------- Final Comparison ----------------
    print("\n=============================================")
    print("                 FINAL RESULTS")
    print("=============================================")

    print(f"Best Logistic Regression Accuracy: {best_lr_acc:.4f}")
    print(f"Best Decision Tree Accuracy:       {best_dt_acc:.4f}")

    # ---------------- Confusion Matrices ----------------
    # Logistic Regression
    _, lr_pred = evaluate_model(best_lr_model, X_train_exp, X_val_exp, y_train_exp, y_val_exp)
    plot_conf_matrix(y_val_exp, lr_pred, "Logistic Regression")
    print("\nClassification Report - Logistic Regression:")
    print(classification_report(y_val_exp, lr_pred))

    # Decision Tree
    _, dt_pred = evaluate_model(best_dt_model, X_train_exp, X_val_exp, y_train_exp, y_val_exp)
    plot_conf_matrix(y_val_exp, dt_pred, "Decision Tree")
    print("\nClassification Report - Decision Tree:")
    print(classification_report(y_val_exp, dt_pred))

    # ------------------------------------ MODAL TRAINING SVM ---------------------------------- #
    svm = SVC()
    param_grid = {
        'C': [0.1, 1, 2, 5, 10, 20, 50, 100],
        'gamma': ['scale', 'auto', 0.1, 0.01, 0.001,0.000001],
        'kernel': ['rbf']
    }
    grid = GridSearchCV(svm, param_grid, cv=8, scoring='accuracy')
    grid.fit(X_train_final, Y_train_clean)

    best_svm = grid.best_estimator_
    print("Best Hyperparameters:", grid.best_params_)
    print("Best CV Accuracy:", grid.best_score_)
    y_pred = best_svm.predict(X_test_final)

    # ---------------------------------- MODEL TRAIN KNN ------------------------------------------
    knn = KNeighborsClassifier()

    param_grid_knn = {
        'n_neighbors': [3, 5, 7, 9, 11],
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'manhattan']
    }

    grid_knn = GridSearchCV(
        estimator=knn,
        param_grid=param_grid_knn,
        cv=8,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )

    grid_knn.fit(X_train_final, Y_train_clean)

    best_knn = grid_knn.best_estimator_
    print("KNN Best Hyperparameters:", grid_knn.best_params_)
    print("KNN Best CV Accuracy:", grid_knn.best_score_)

    y_knn_pred = best_knn.predict(X_test_final)


# Convert to rows for the Treeview




main() 
