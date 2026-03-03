from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, cross_val_predict
from sklearn.metrics import classification_report
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D


def train_svm(X_train_final, Y_train_clean):
    svm = SVC()
    svm_param_grid = {
        'C': [0.1, 1, 2, 5, 10, 20, 50, 100],
        'gamma': ['scale', 'auto', 0.1, 0.01, 0.001, 1e-6],
        'kernel': ['rbf']
    }

    grid_svm = GridSearchCV(svm, svm_param_grid, scoring="accuracy", cv=8, n_jobs=-1)
    grid_svm.fit(X_train_final, Y_train_clean)

    print("\n=== SVM Hyperparameter Experiments ===")

    results_df = pd.DataFrame(grid_svm.cv_results_)

    for _, row in results_df.iterrows():
        C = row['param_C']
        gamma = row['param_gamma']
        acc = row['mean_test_score']
        print(f"C={C}, gamma={gamma} → Accuracy={acc:.4f}")

    print("\nGenerating SVM Hyperparameter Heatmap...")
    results_df = pd.DataFrame(grid_svm.cv_results_)
    viz_data = results_df.pivot(index='param_C', columns='param_gamma', values='mean_test_score')

    plt.figure(figsize=(10, 6))
    sns.heatmap(viz_data, annot=True, cmap='viridis', fmt=".3f")
    plt.title("SVM Accuracy: C vs Gamma (RBF Kernel)")
    plt.ylabel("Parameter C")
    plt.xlabel("Parameter Gamma")
    plt.tight_layout()
    plt.savefig("svm_hyperparameter_heatmap.png", dpi=150)
    plt.show()

    best_svm = grid_svm.best_estimator_
    svm_cv_predictions = cross_val_predict(best_svm, X_train_final, Y_train_clean, cv=8)
    classification = classification_report(Y_train_clean, svm_cv_predictions, output_dict=True)
    print(classification)
    return classification


def train_knn(X_train_final, Y_train_clean):
    knn = KNeighborsClassifier()
    knn_param_grid = {
        'n_neighbors': list(range(1, 21)),
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'manhattan']
    }

    grid_knn = GridSearchCV(knn, knn_param_grid, cv=8, scoring="accuracy", n_jobs=-1)
    grid_knn.fit(X_train_final, Y_train_clean)

    print("\n=== KNN Hyperparameter Experiments ===")

    cv_results = pd.DataFrame(grid_knn.cv_results_)

    for _, row in cv_results.iterrows():
        k = row['param_n_neighbors']
        metric = row['param_metric']
        weights = row['param_weights']
        acc = row['mean_test_score']
        print(f"k={k}, metric={metric}, weights={weights} → Accuracy={acc:.4f}")

    best_m = grid_knn.best_params_['metric']
    best_w = grid_knn.best_params_['weights']

    line_data = cv_results[(cv_results['param_metric'] == best_m) &
                           (cv_results['param_weights'] == best_w)].sort_values('param_n_neighbors')

    actual_best_row = line_data.loc[line_data['mean_test_score'].idxmax()]
    winner_k = actual_best_row['param_n_neighbors']
    winner_score = actual_best_row['mean_test_score']

    # --- KNN 2D LINE PLOT ---
    plt.figure(figsize=(10, 5))
    plt.plot(line_data['param_n_neighbors'], line_data['mean_test_score'],
             color='#1f77b4', marker='o', linewidth=2, label=f'Metric: {best_m}')
    plt.scatter(winner_k, winner_score, color='red', s=150, zorder=5, label=f'Peak Accuracy (K={winner_k})')
    plt.annotate(f"Winner: {winner_score:.3f}", xy=(winner_k, winner_score),
                 textcoords="offset points", xytext=(30, 0), ha='center', fontweight='bold', color='red')
    plt.title("KNN Optimization: Peak Accuracy at K=1")
    plt.xlabel("Number of Neighbors (K)")
    plt.ylabel("Accuracy Score")
    plt.xticks(range(1, 21))
    plt.ylim(line_data['mean_test_score'].min() - 0.02, winner_score + 0.03)
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig("knn_accuracy_line_plot.png", dpi=150)  # SAVES TO FILE
    plt.show()

    # --- KNN 3D PLOT ---
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    x = cv_results['param_n_neighbors'].astype(int)
    y = cv_results['param_metric'].factorize()[0]
    z = cv_results['mean_test_score']
    p = ax.scatter(x, y, z, c=z, cmap='plasma', s=80, edgecolors='w', alpha=0.8)

    z_padding = (z.max() - z.min()) * 0.2
    ax.set_zlim(z.min() - z_padding, z.max() + z_padding)
    ax.set_xlim(0, 21)
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlabel('K Neighbors')
    ax.set_ylabel('Metric (0:Eucl, 1:Manh)')
    ax.set_zlabel('Accuracy')
    ax.view_init(elev=20, azim=45)
    fig.colorbar(p, ax=ax, shrink=0.5, label='Accuracy')
    plt.savefig("knn_3d_parameter_map.png", dpi=150)  # SAVES TO FILE
    plt.show()

    best_knn_preds = cross_val_predict(grid_knn.best_estimator_, X_train_final, Y_train_clean, cv=8)
    return classification_report(Y_train_clean, best_knn_preds, output_dict=True)