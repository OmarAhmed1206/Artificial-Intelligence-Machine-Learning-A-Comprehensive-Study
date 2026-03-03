from preprocessing import *
from LogisticAndDecision import run_logistic_and_decision
from svm_knn_Code import train_svm, train_knn
from gui_file import launch_gui

def main():
    # preprocessing
    X_train, X_test, y_train = full_preprocessing_pipeline()

    # models
    lr_report, dt_report = run_logistic_and_decision()
    svm_report = train_svm(X_train, y_train)
    knn_report = train_knn(X_train, y_train)

    reports = {
        "lr": lr_report,
        "dt": dt_report,
        "svm": svm_report,
        "knn": knn_report
    }

    # gui
    launch_gui(reports)

if __name__ == "__main__":
    main()

