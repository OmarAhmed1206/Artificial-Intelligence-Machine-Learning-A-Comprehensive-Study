from tkinter import Tk, Button, Frame, Label, Toplevel
from tkinter.ttk import Treeview, Style
import os

# ---------------- TABLE ----------------
def create_results_table(parent):
    style = Style()
    style.configure("Treeview", rowheight=30, borderwidth=2, relief="solid")
    style.configure("Treeview.Heading", font=("Arial", 10, "bold"))

    table = Treeview(parent, columns=("Metric", "Value"), show="headings")
    table.heading("Metric", text="Metric", anchor="center")
    table.heading("Value", text="Value", anchor="center")
    table.column("Metric", anchor="center", width=260)
    table.column("Value", anchor="center", width=200)
    table.pack(pady=10, fill="both", expand=True)
    return table


def show_report_in_table(table, report):
    table.delete(*table.get_children())

    rows = [
        ("Accuracy", f"{report['accuracy']:.4f}"),
        ("Macro Avg Precision", f"{report['macro avg']['precision']:.4f}"),
        ("Macro Avg Recall", f"{report['macro avg']['recall']:.4f}"),
        ("Macro Avg F1", f"{report['macro avg']['f1-score']:.4f}"),
        ("Weighted Avg Precision", f"{report['weighted avg']['precision']:.4f}"),
        ("Weighted Avg Recall", f"{report['weighted avg']['recall']:.4f}"),
        ("Weighted Avg F1", f"{report['weighted avg']['f1-score']:.4f}")
    ]

    for i, row in enumerate(rows):
        tag = "even" if i % 2 == 0 else "odd"
        table.insert("", "end", values=row, tags=(tag,))

    table.tag_configure("even", background="#f0f0f0")
    table.tag_configure("odd", background="#ffffff")


# ---------------- DIAGRAMS WINDOW ----------------
def open_diagrams_window(root):
    win = Toplevel(root)
    win.geometry("600x600")
    win.title("Model Diagrams")
    button_width = 40

    Label(win, text="============ Model Figures ============",
          font=("Arial",12,"bold")).pack(pady=(10,8))

    Button(win, text="SVM Heatmap", width=button_width,
           command=lambda: os.startfile("svm_hyperparam_grid.png")).pack(pady=5)

    Button(win, text="KNN Lines", width=button_width,
           command=lambda: os.startfile("knn_hyperparam_lines.png")).pack(pady=5)

    Button(win, text="Logistic Regression Confusion Matrix", width=button_width,
           command=lambda: os.startfile("logistic_regression_confusion_matrix.png")).pack(pady=5)

    Button(win, text="Decision Tree Confusion Matrix", width=button_width,
           command=lambda: os.startfile("decision_tree_confusion_matrix.png")).pack(pady=5)

    Button(win, text="Decision Tree Branches", width=button_width,
           command=lambda: os.startfile("decision_tree_structure.png")).pack(pady=5)

    Button(win, text="3D KNN Diagram", width=button_width,
           command=lambda: os.startfile("knn_3d_parameter_map.png")).pack(pady=5)

    Button(win, text="K-Line Comparison", width=button_width,
           command=lambda: os.startfile("knn_accuracy_line_plot.png")).pack(pady=5)

    Label(win, text="========= Pre-processing Figures =========",
          font=("Arial", 12, "bold")).pack(pady=(15,8))

    Button(win, text="Correlation Heatmap", width=button_width,
           command=lambda: os.startfile("correlation_heatmap.png")).pack(pady=5)

    Button(win, text="Feature vs Target", width=button_width,
           command=lambda: os.startfile("feature_vs_target.png")).pack(pady=5)

    Button(win, text="Numerical Distributions", width=button_width,
           command=lambda: os.startfile("numerical_distributions.png")).pack(pady=5)

    Button(win, text="Target Distribution", width=button_width,
           command=lambda: os.startfile("target_distribution.png")).pack(pady=5)



# ---------------- MAIN GUI ----------------
def launch_gui(reports):
    root = Tk()
    root.title("Machine Learning Results Viewer")
    root.geometry("600x400")

    # --- TOP BUTTONS FIRST ---
    top_frame = Frame(root)
    top_frame.pack(pady=10)

    Button(top_frame, text="Logistic Regression", width=20,
           command=lambda: show_report_in_table(results_table, reports["lr"])
           ).grid(row=0, column=0, padx=10, pady=5)

    Button(top_frame, text="Decision Tree", width=20,
           command=lambda: show_report_in_table(results_table, reports["dt"])
           ).grid(row=0, column=1, padx=10, pady=5)

    Button(top_frame, text="SVM", width=20,
           command=lambda: show_report_in_table(results_table, reports["svm"])
           ).grid(row=1, column=0, padx=10, pady=5)

    Button(top_frame, text="KNN", width=20,
           command=lambda: show_report_in_table(results_table, reports["knn"])
           ).grid(row=1, column=1, padx=10, pady=5)

    Button(top_frame, text="Show Diagrams", width=20,
           command=lambda: open_diagrams_window(root)
           ).grid(row=2, column=0, columnspan=2, pady=10)


    # --- TABLE AFTER BUTTONS ---
    results_table = create_results_table(root)

    root.mainloop()

