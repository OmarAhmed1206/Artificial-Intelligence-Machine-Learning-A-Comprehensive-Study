# this file called train_models.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
import seaborn as sns
import matplotlib.pyplot as plt


# LOAD DATA
def load_processed_data():
    X = pd.read_csv("X_train_cleaned.csv")
    y = pd.read_csv("Y_train_cleaned.csv")["price"]
    return X, y


# MODEL EVALUATION
def evaluate_model(model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    return accuracy, predictions


# CONFUSION MATRIX PLOTTING
def plot_conf_matrix(y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{title} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    filename = title.lower().replace(" ", "_") + "_confusion_matrix.png"
    plt.savefig(filename, dpi=150)

    plt.show()

    return cm


# MAIN PIPELINE
def main():
    # ---------------- Load & Split Data ----------------
    X, y = load_processed_data()
    X_train, X_test, y_train, y_test = train_test_split(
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
            acc, _ = evaluate_model(model, X_train, X_test, y_train, y_test)

            print(f"C={C}, max_iter={max_iter} → Accuracy={acc:.4f}")

            if acc > best_lr_acc:
                best_lr_acc = acc
                best_lr_model = model
                best_lr_params = {"C": C, "max_iter": max_iter}

    print("\nBest Logistic Regression Params:", best_lr_params)
    print("Best LR Accuracy:", best_lr_acc)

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

            acc, _ = evaluate_model(model, X_train, X_test, y_train, y_test)

            print(f"max_depth={depth}, min_samples_split={min_split} → Accuracy={acc:.4f}")

            if acc > best_dt_acc:
                best_dt_acc = acc
                best_dt_model = model
                best_dt_params = {"max_depth": depth, "min_samples_split": min_split}

    print("\nBest Decision Tree Params:", best_dt_params)
    print("Best DT Accuracy:", best_dt_acc)


    # ---------------- Final Comparison ----------------
    print("\n=============================================")
    print("                 FINAL RESULTS")
    print("=============================================")

    print(f"Best Logistic Regression Accuracy: {best_lr_acc:.4f}")
    print(f"Best Decision Tree Accuracy:       {best_dt_acc:.4f}")

    # ---------------- Confusion Matrices ----------------
    # Logistic Regression
    _, lr_pred = evaluate_model(best_lr_model, X_train, X_test, y_train, y_test)
    plot_conf_matrix(y_test, lr_pred, "Logistic Regression")
    print("\nClassification Report - Logistic Regression:")
    print(classification_report(y_test, lr_pred))

    # Decision Tree
    _, dt_pred = evaluate_model(best_dt_model, X_train, X_test, y_train, y_test)
    plot_conf_matrix(y_test, dt_pred, "Decision Tree")
    print("\nClassification Report - Decision Tree:")
    print(classification_report(y_test, dt_pred))

    # ---------------- Decision Tree Visualization ----------------
    plt.figure(figsize=(20, 10))
    plot_tree(best_dt_model, max_depth=2, feature_names=X.columns, class_names=True, filled=True, rounded=True)
    plt.title("Decision Tree Structure (Best Model)")
    plt.tight_layout()
    plt.savefig("decision_tree_structure.png", dpi=150)
    plt.show()


def run_logistic_and_decision():
    # 1. Load and Split Data
    X, y = load_processed_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ---------- Logistic Regression Hyperparameter Search ----------
    C_options = [0.01, 0.1, 1.0, 10.0]
    iter_options = [100, 200, 300]

    best_lr_acc = 0
    best_lr_model = None

    for C in C_options:
        for max_iter in iter_options:
            model = LogisticRegression(C=C, max_iter=max_iter, solver="liblinear")
            acc, _ = evaluate_model(model, X_train, X_test, y_train, y_test)
            if acc > best_lr_acc:
                best_lr_acc = acc
                best_lr_model = model

    # Generate LR predictions and plot confusion matrix
    _, lr_pred = evaluate_model(best_lr_model, X_train, X_test, y_train, y_test)
    lr_report = classification_report(y_test, lr_pred, output_dict=True)

    plot_conf_matrix(y_test, lr_pred, "Logistic Regression")

    # ---------- Decision Tree Hyperparameter Search ----------
    depth_options = [3, 5, 8, 12]
    split_options = [2, 5, 10]

    best_dt_acc = 0
    best_dt_model = None

    for depth in depth_options:
        for min_split in split_options:
            model = DecisionTreeClassifier(
                max_depth=depth,
                min_samples_split=min_split,
                random_state=42
            )
            acc, _ = evaluate_model(model, X_train, X_test, y_train, y_test)
            if acc > best_dt_acc:
                best_dt_acc = acc
                best_dt_model = model

    # Generate DT predictions and plot confusion matrix
    _, dt_pred = evaluate_model(best_dt_model, X_train, X_test, y_train, y_test)
    dt_report = classification_report(y_test, dt_pred, output_dict=True)
    plot_conf_matrix(y_test, dt_pred, "Decision Tree")

    # ---------- Decision Tree Structure Visualization ----------
    # This section visualizes the 'logic' of your best tree for the report
    print("\nGenerating Decision Tree Visualization...")
    plt.figure(figsize=(20, 10))

    plot_tree(best_dt_model,
              max_depth=2,  # Limits depth for the visual so it stays readable
              feature_names=X.columns,
              class_names=['Non-Expensive', 'Expensive'],
              filled=True,
              rounded=True,
              fontsize=12)

    plt.title("Decision Tree Structure (Best Model)", fontsize=16)
    plt.tight_layout()

    # Automatically saves the image for your Word document
    plt.savefig("decision_tree_structure.png", dpi=300)
    plt.show()

    return lr_report, dt_report


if __name__ == "__main__":
    main()
