from pathlib import Path
import csv

import matplotlib
import numpy as np
from skimage.color import rgb2gray
from skimage.feature import hog
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# The course loader maps airplanes to 1 and automobiles to 0.
CLASS_NAMES = {1: "Airplane", 0: "Automobile"}
HOG_SETTINGS = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
}


# Join both classes and convert the loader's CHW tensors to HWC arrays.
def combine_classes(airplanes, automobiles, airplane_labels, automobile_labels):
    images = np.concatenate((airplanes.numpy(), automobiles.numpy()), axis=0)
    labels = np.concatenate((airplane_labels.numpy(), automobile_labels.numpy()))
    return images.transpose(0, 2, 3, 1), labels.ravel()


# Flatten RGB pixels and extract grayscale HOG descriptors.
def extract_features(images):
    pixels = images.reshape(len(images), -1)
    hog_features = np.array([hog(rgb2gray(image), **HOG_SETTINGS) for image in images])
    return {"Raw pixels": pixels, "HOG": hog_features}


# Build the three SVMs, four k-NN models and one Random Forest.
def create_classifiers():
    classifiers = {}
    for kernel in ("linear", "poly", "rbf"):
        classifiers[f"SVM ({kernel})"] = make_pipeline(
            StandardScaler(), SVC(kernel=kernel, degree=3, gamma="scale")
        )
    for k in (1, 3, 5, 7):
        classifiers[f"k-NN (k={k})"] = make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=k, algorithm="brute")
        )
    classifiers["Random Forest"] = RandomForestClassifier(n_estimators=100, random_state=42)
    return classifiers


# Tune SVM C on training folds and fit the final classifier on all training images.
def train_classifier(classifier, name, features, labels, folds):
    if name.startswith("SVM"):
        search = GridSearchCV(
            classifier, {"svc__C": [0.01, 0.1, 1, 10]}, cv=folds, scoring="accuracy"
        )
        search.fit(features, labels)
        return search.best_estimator_, search.best_score_, search.best_params_["svc__C"]
    scores = cross_val_score(classifier, features, labels, cv=folds, scoring="accuracy")
    return classifier.fit(features, labels), scores.mean(), ""


# Save representative training images beside their HOG visualizations.
def save_hog_examples(images, labels, output_dir):
    fig, axes = plt.subplots(2, 4, figsize=(9, 4), layout="constrained")
    for row, (label, name) in enumerate(CLASS_NAMES.items()):
        for example, index in enumerate(np.flatnonzero(labels == label)[:2]):
            original = images[index]
            _, hog_image = hog(rgb2gray(original), visualize=True, **HOG_SETTINGS)
            original_axis, hog_axis = axes[row, 2 * example:2 * example + 2]
            original_axis.imshow(original, interpolation="nearest")
            original_axis.set_title(name)
            hog_axis.imshow(hog_image, cmap="gray", interpolation="nearest")
            hog_axis.set_title("HOG")
            original_axis.set_axis_off()
            hog_axis.set_axis_off()
    fig.savefig(output_dir / "hog_examples.png", dpi=180)
    plt.close(fig)


# Plot the test accuracy of each classifier for both feature representations.
def save_accuracy_plot(results, output_dir):
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    names = list(dict.fromkeys(row["classifier"] for row in results))
    positions = np.arange(len(names))
    for feature, offset in (("Raw pixels", -0.19), ("HOG", 0.19)):
        accuracies = [100 * row["test_accuracy"] for row in results if row["feature"] == feature]
        bars = ax.bar(positions + offset, accuracies, width=0.38, label=feature)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.set_xticks(positions, names, rotation=25, ha="right")
    ax.set_ylim(0, 108)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_ylabel("Test accuracy (%)")
    ax.legend(loc="lower right")
    fig.savefig(output_dir / "accuracy_comparison.png", dpi=180)
    plt.close(fig)


# Show the test confusion matrix for the validation winner of each feature type.
def save_confusion_matrices(best_by_feature, predictions, test_labels, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
    for ax, (feature, name) in zip(axes, best_by_feature.items()):
        ConfusionMatrixDisplay.from_predictions(
            test_labels, predictions[(feature, name)], labels=list(CLASS_NAMES),
            display_labels=list(CLASS_NAMES.values()), cmap="Blues", colorbar=False, ax=ax
        )
        ax.set_title(f"{feature}: {name}")
    fig.savefig(output_dir / "confusion_matrices.png", dpi=180)
    plt.close(fig)


# Show actual test errors with the true label and both model predictions.
def save_error_examples(images, labels, best_by_feature, predictions, output_dir):
    raw_prediction = predictions[("Raw pixels", best_by_feature["Raw pixels"])]
    hog_prediction = predictions[("HOG", best_by_feature["HOG"])]
    mistakes = (raw_prediction != labels) | (hog_prediction != labels)
    fig, axes = plt.subplots(2, 4, figsize=(10, 6), layout="constrained")
    fig.suptitle(
        f"Raw pixels: {best_by_feature['Raw pixels']}   |   HOG: {best_by_feature['HOG']}"
    )
    for row, label in enumerate(CLASS_NAMES):
        indices = np.flatnonzero((labels == label) & mistakes)[:4]
        for ax in axes[row]:
            ax.set_axis_off()
        for ax, i in zip(axes[row], indices):
            ax.imshow(images[i], interpolation="nearest")
            ax.set_title(
                f"Test {i}: {CLASS_NAMES[label]}\n"
                f"Raw: {CLASS_NAMES[raw_prediction[i]]}\n"
                f"HOG: {CLASS_NAMES[hog_prediction[i]]}", fontsize=9
            )
    fig.savefig(output_dir / "misclassified_examples.png", dpi=180)
    plt.close(fig)


# Run the classifier comparison and save tables and report figures.
def main():
    from load_data import load_data

    dataset = load_data()
    train_images, train_labels = combine_classes(*dataset[:4])
    test_images, test_labels = combine_classes(*dataset[4:])
    for label in CLASS_NAMES:
        if np.count_nonzero(train_labels == label) != 200 or np.count_nonzero(test_labels == label) != 100:
            raise ValueError(f"Unexpected train/test counts for {CLASS_NAMES[label]}.")
    print(f"Training images: {len(train_labels)} | Test images: {len(test_labels)}")

    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    train_features = extract_features(train_images)
    test_features = extract_features(test_images)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    predictions = {}
    best_by_feature = {}

    for feature, train in train_features.items():
        test = test_features[feature]
        feature_results = []
        for name, classifier in create_classifiers().items():
            model, validation_accuracy, c_value = train_classifier(
                classifier, name, train, train_labels, folds
            )
            predicted = model.predict(test)
            predictions[(feature, name)] = predicted
            row = {
                "feature": feature,
                "classifier": name,
                "feature_count": train.shape[1],
                "svm_C": c_value,
                "validation_accuracy": validation_accuracy,
                "test_correct": int(np.count_nonzero(test_labels == predicted)),
                "test_accuracy": accuracy_score(test_labels, predicted),
                "support_airplanes": "",
                "support_automobiles": "",
                "support_total": "",
                "vector_reduction_percent": "",
            }
            if name.startswith("SVM"):
                svm = model.named_steps["svc"]
                support = dict(zip(svm.classes_, svm.n_support_))
                total = int(svm.n_support_.sum())
                row["support_airplanes"] = int(support[1])
                row["support_automobiles"] = int(support[0])
                row["support_total"] = total
                row["vector_reduction_percent"] = 100 * (len(train_labels) - total) / len(train_labels)
            feature_results.append(row)
            print(f"{feature:10s} {name:14s}  CV: {validation_accuracy:.2%}  Test: {row['test_accuracy']:.2%}")

        best = max(feature_results, key=lambda row: row["validation_accuracy"])
        best_by_feature[feature] = best["classifier"]
        results.extend(feature_results)

    with (output_dir / "classification_results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    with (output_dir / "test_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["feature", "classifier", "test_index", "true_label", "predicted_label"])
        for (feature, name), predicted in predictions.items():
            for i, (actual, prediction) in enumerate(zip(test_labels, predicted)):
                writer.writerow([feature, name, i, CLASS_NAMES[actual], CLASS_NAMES[prediction]])

    save_hog_examples(train_images, train_labels, output_dir)
    save_accuracy_plot(results, output_dir)
    save_confusion_matrices(best_by_feature, predictions, test_labels, output_dir)
    save_error_examples(test_images, test_labels, best_by_feature, predictions, output_dir)


if __name__ == "__main__":
    main()
