import argparse

from sklearn.neighbors import KNeighborsClassifier

from load_data import load_data
from preprocess_data import preprocess_data
from two_d2pca import TwoD2PCA
from two_dpca import TwoDPCA


def run_experiment(data_dir, threshold=0.95):
    (train_images, train_labels), (test_images, test_labels) = load_data(data_dir)
    if len(train_images) == 0 or len(test_images) == 0:
        raise ValueError("No ORL images found. Check that the data path contains per-person PGM directories.")

    train_images_centered, mean_image = preprocess_data(train_images)
    test_images_centered = test_images - mean_image

    train_images_centered = train_images_centered.reshape(-1, 60, 60)
    test_images_centered = test_images_centered.reshape(-1, 60, 60)

    two_dpca = TwoDPCA(threshold=threshold)
    two_dpca.fit(train_images_centered)
    train_projected_2dpca = two_dpca.transform(train_images_centered).reshape(len(train_images_centered), -1)
    test_projected_2dpca = two_dpca.transform(test_images_centered).reshape(len(test_images_centered), -1)

    two_d2pca = TwoD2PCA(threshold=threshold)
    two_d2pca.fit(train_images_centered)
    train_projected_2d2pca = two_d2pca.transform(train_images_centered).reshape(len(train_images_centered), -1)
    test_projected_2d2pca = two_d2pca.transform(test_images_centered).reshape(len(test_images_centered), -1)

    knn = KNeighborsClassifier(n_neighbors=1)

    knn.fit(train_projected_2dpca, train_labels)
    accuracy_2dpca = knn.score(test_projected_2dpca, test_labels)
    print(f"2DPCA Accuracy: {accuracy_2dpca * 100:.2f}%")

    knn.fit(train_projected_2d2pca, train_labels)
    accuracy_2d2pca = knn.score(test_projected_2d2pca, test_labels)
    print(f"(2D)^2PCA Accuracy: {accuracy_2d2pca * 100:.2f}%")


def main():
    parser = argparse.ArgumentParser(description="Run 2DPCA and (2D)^2PCA on ORL images.")
    parser.add_argument("data_dir", help="ORL dataset directory containing per-person PGM directories")
    parser.add_argument("--threshold", type=float, default=0.95, help="cumulative eigenvalue ratio in (0, 1]")
    args = parser.parse_args()
    if not 0 < args.threshold <= 1:
        parser.error("--threshold must be in (0, 1]")
    run_experiment(args.data_dir, args.threshold)


if __name__ == "__main__":
    main()
