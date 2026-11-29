"""Compare KNN, custom parallel bagging, and custom SAMME boosting on Iris."""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, cpu_count, delayed
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

N_ESTIMATORS = 300
RANDOM_STATE = 42


def _normalized_column_name(name):
    return "".join(character for character in name.lower() if character.isalnum())


def _load_iris_from_huggingface():
    from datasets import load_dataset

    dataset = load_dataset("scikit-learn/iris", split="train")
    columns = dataset.column_names
    target_column = next(
        (
            column
            for column in columns
            if _normalized_column_name(column)
            in {"target", "label", "labels", "class", "species", "variety"}
        ),
        None,
    )
    feature_columns = []
    for expected in ("sepallength", "sepalwidth", "petallength", "petalwidth"):
        column = next(
            (
                candidate
                for candidate in columns
                if _normalized_column_name(candidate).startswith(expected)
            ),
            None,
        )
        if column is None:
            raise ValueError(f"Could not find Iris feature column: {expected}")
        feature_columns.append(column)
    if target_column is None:
        raise ValueError("Could not find the Iris target column")

    features = np.column_stack([dataset[column] for column in feature_columns])
    labels = np.asarray(dataset[target_column])
    return features.astype(np.float64), labels


def load_iris_data():
    try:
        features, labels = _load_iris_from_huggingface()
        return features, labels, "Hugging Face datasets"
    except Exception as error:
        print(f"Hugging Face dataset unavailable ({error}); using sklearn fallback.")

    from sklearn.datasets import load_iris

    dataset = load_iris()
    return dataset.data, dataset.target, "sklearn.datasets"


def _fit_bootstrap_tree(seed, features, labels):
    rng = np.random.default_rng(seed)
    sample_indices = rng.integers(0, len(features), size=len(features))
    tree = DecisionTreeClassifier(random_state=seed)
    tree.fit(features[sample_indices], labels[sample_indices])
    return tree


def _warmup_worker(task_id):
    import numpy
    from sklearn.tree import DecisionTreeClassifier

    time.sleep(0.02)
    _ = numpy, DecisionTreeClassifier
    return os.getpid()


class CustomBaggingClassifier:
    def __init__(self, n_estimators=300, n_jobs=-1, random_state=42):
        self.n_estimators = n_estimators
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.parallel = Parallel(
            n_jobs=n_jobs,
            backend="loky",
            batch_size=10,
            pre_dispatch="all",
        )

    def warmup(self):
        """Start and retain the process pool before measuring the fit itself."""
        worker_count = cpu_count() if self.n_jobs == -1 else self.n_jobs
        start = time.perf_counter()
        worker_pids = self.parallel(
            delayed(_warmup_worker)(task_id)
            for task_id in range(worker_count * 10)
        )
        return time.perf_counter() - start, len(set(worker_pids))

    def fit(self, features, labels):
        seeds = np.random.SeedSequence(self.random_state).generate_state(
            self.n_estimators
        )
        self.classes_ = np.unique(labels)
        self.estimators_ = self.parallel(
            delayed(_fit_bootstrap_tree)(int(seed), features, labels)
            for seed in seeds
        )
        return self

    def predict(self, features):
        predictions = np.asarray(
            [estimator.predict(features) for estimator in self.estimators_]
        )
        votes = np.asarray(
            [(predictions == label).sum(axis=0) for label in self.classes_]
        )
        return self.classes_[votes.argmax(axis=0)]


class CustomSAMMEClassifier:
    def __init__(self, n_estimators=300, random_state=42):
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit(self, features, labels):
        labels = np.asarray(labels)
        self.classes_ = np.unique(labels)
        n_classes = len(self.classes_)
        if n_classes < 2:
            raise ValueError("SAMME requires at least two classes")

        sample_weights = np.full(len(labels), 1.0 / len(labels))
        self.estimators_ = []
        self.estimator_weights_ = []
        epsilon = np.finfo(float).eps

        for seed in range(self.n_estimators):
            estimator = DecisionTreeClassifier(max_depth=1, random_state=seed)
            estimator.fit(features, labels, sample_weight=sample_weights)
            predictions = estimator.predict(features)
            incorrect = predictions != labels
            error = float(sample_weights[incorrect].sum())

            if error >= 1.0 - 1.0 / n_classes:
                break

            clipped_error = min(max(error, epsilon), 1.0 - epsilon)
            alpha = math.log((1.0 - clipped_error) / clipped_error)
            alpha += math.log(n_classes - 1)
            self.estimators_.append(estimator)
            self.estimator_weights_.append(alpha)

            if error <= epsilon:
                break

            sample_weights[incorrect] *= math.exp(alpha)
            sample_weights /= sample_weights.sum()

        if not self.estimators_:
            raise RuntimeError("SAMME could not find a weak learner better than chance")
        return self

    def predict(self, features):
        class_votes = np.zeros((len(self.classes_), len(features)), dtype=np.float64)
        for estimator, alpha in zip(self.estimators_, self.estimator_weights_):
            predictions = estimator.predict(features)
            for class_index, label in enumerate(self.classes_):
                class_votes[class_index] += alpha * (predictions == label)
        return self.classes_[class_votes.argmax(axis=0)]


def _measure_model(name, model, features_train, labels_train, features_test, labels_test):
    start = time.perf_counter()
    model.fit(features_train, labels_train)
    training_time = time.perf_counter() - start

    start = time.perf_counter()
    predictions = model.predict(features_test)
    inference_time = time.perf_counter() - start

    return (
        name,
        accuracy_score(labels_test, predictions),
        training_time,
        inference_time,
    )


def plot_comparison(results, output_path):
    """Plot accuracy and timing separately so their scales stay readable."""
    display_names = {
        "KNN (k=5)": "KNN",
        "Custom Bagging": "Bagging",
        "Custom SAMME": "Boosting\n(SAMME)",
    }
    model_names = [display_names.get(result[0], result[0]) for result in results]
    colors = ["#4C78A8", "#59A14F", "#F58518"]
    metrics = [
        ("ความแม่นยำบนชุด Test", [result[1] for result in results], "Accuracy (0-1)", True),
        (
            "เวลา Train หลังเตรียม worker",
            [result[2] for result in results],
            "วินาที (เวลา setup แสดงแยกในผลลัพธ์)",
            False,
        ),
        ("เวลา Inference", [result[3] for result in results], "วินาที", False),
    ]

    thai_font_path = Path(r"C:\Windows\Fonts\tahoma.ttf")
    if thai_font_path.exists():
        from matplotlib import font_manager

        font_manager.fontManager.addfont(str(thai_font_path))
        plt.rcParams["font.family"] = font_manager.FontProperties(
            fname=str(thai_font_path)
        ).get_name()
    plt.rcParams["axes.unicode_minus"] = False

    # แยกกราฟเพื่อไม่ให้ Accuracy และเวลาที่คนละหน่วยถูกรวมไว้แกนเดียวกัน
    figure, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    for axis, (title, values, y_label, is_accuracy) in zip(axes, metrics):
        bars = axis.bar(model_names, values, color=colors, width=0.58)
        direction = "ค่ายิ่งสูงยิ่งดี" if is_accuracy else "ค่ายิ่งต่ำยิ่งดี"
        axis.set_title(f"{title}\n({direction})")
        axis.set_ylabel(y_label)
        axis.set_ylim(0, 1.05 if is_accuracy else max(values) * 1.3)
        axis.grid(axis="y", linestyle="--", alpha=0.35)
        axis.set_axisbelow(True)
        axis.bar_label(
            bars,
            labels=[
                f"{value:.2%}" if is_accuracy else f"{value:.4f} วินาที"
                for value in values
            ],
            padding=4,
        )

    figure.suptitle(
        "เปรียบเทียบ KNN, Custom Bagging และ Custom Boosting (SAMME) บน Iris",
        fontsize=14,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.90))
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def main(output_dir=None):
    features, labels, data_source = load_iris_data()
    features_train, features_test, labels_train, labels_test = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    n_jobs = -1
    bagging_model = CustomBaggingClassifier(
        n_estimators=N_ESTIMATORS,
        n_jobs=n_jobs,
        random_state=RANDOM_STATE,
    )
    setup_seconds, worker_count = bagging_model.warmup()
    # ใช้ KNN เป็น baseline โดยปรับสเกลก่อนวัดระยะทาง
    models = [
        (
            "KNN (k=5)",
            make_pipeline(
                StandardScaler(),
                KNeighborsClassifier(n_neighbors=5, weights="distance"),
            ),
        ),
        (
            "Custom Bagging",
            bagging_model,
        ),
        (
            "Custom SAMME",
            CustomSAMMEClassifier(
                n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE
            ),
        ),
    ]
    results = [
        _measure_model(
            name, model, features_train, labels_train, features_test, labels_test
        )
        for name, model in models
    ]

    print(f"\nแหล่งข้อมูล: {data_source}")
    print(f"จำนวน Base Learner: {N_ESTIMATORS}")
    print(f"ขนาด Train/Test: {len(features_train)}/{len(features_test)}")
    print(
        f"\n{'โมเดล':<24} {'Accuracy':>10} {'Train (วินาที)':>16} "
        f"{'Inference (วินาที)':>19}"
    )
    print("-" * 75)
    for name, accuracy, training_time, inference_time in results:
        print(
            f"{name:<24} {accuracy:>9.2%} {training_time:>16.6f} "
            f"{inference_time:>19.6f}"
        )

    _, bagging, boosting = results
    print(
        f"\nเตรียม Parallel worker: {setup_seconds:.4f} วินาที "
        f"({worker_count} workers; แยกจากเวลา Fit ของ Bagging)"
    )
    print(
        "หมายเหตุ: เวลา Train ของ Bagging ในตารางเป็นเวลา Fit หลัง worker พร้อมแล้ว "
        "ส่วนเวลาเตรียม worker แสดงแยกด้านบน"
    )
    print(
        f"เวลา Bagging ครั้งแรกเมื่อรวมการเตรียม worker: "
        f"{setup_seconds + bagging[2]:.4f} วินาที"
    )

    accuracy_delta = (bagging[1] - boosting[1]) * 100
    if accuracy_delta > 0:
        accuracy_summary = f"Bagging สูงกว่า {accuracy_delta:.2f} จุดเปอร์เซ็นต์"
    elif accuracy_delta < 0:
        accuracy_summary = f"Boosting สูงกว่า {-accuracy_delta:.2f} จุดเปอร์เซ็นต์"
    else:
        accuracy_summary = "ทั้งสองโมเดลมี Accuracy เท่ากัน"

    def faster_model(metric_index):
        bagging_time = bagging[metric_index]
        boosting_time = boosting[metric_index]
        if bagging_time == boosting_time:
            return "ใช้เวลาเท่ากัน"
        if bagging_time < boosting_time:
            faster, faster_time, slower_time = (
                "Bagging",
                bagging_time,
                boosting_time,
            )
        else:
            faster, faster_time, slower_time = (
                "Boosting",
                boosting_time,
                bagging_time,
            )
        percent_faster = (slower_time - faster_time) / slower_time * 100
        return f"{faster} เร็วกว่า {percent_faster:.1f}%"

    print("\nสรุปการเปรียบเทียบ:")
    print(f"- ความแม่นยำ Bagging เทียบ Boosting: {accuracy_summary}")
    print(f"- เวลา Train Bagging เทียบ Boosting: {faster_model(2)}")
    print(f"- เวลา Inference Bagging เทียบ Boosting: {faster_model(3)}")

    output_dir = Path(output_dir) if output_dir is not None else Path(__file__).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    graph_path = output_dir / "ensemble_comparison.png"
    plot_comparison(results, graph_path)
    print(f"\nบันทึกกราฟที่: {graph_path}")

    results_frame = pd.DataFrame(
        results,
        columns=("Model", "Accuracy", "Train time (s)", "Inference time (s)"),
    )
    results_path = output_dir / "ensemble_results.csv"
    results_frame.to_csv(results_path, index=False)
    print(f"บันทึกตารางที่: {results_path}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
