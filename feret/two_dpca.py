import numpy as np

class TwoDPCA:
    def __init__(self, threshold=0.95):
        self.threshold = threshold
        self.projection_matrix = None

    def fit(self, images):
        image_shape = 60  # 硬编码图像尺寸为 60x60
        cov_matrix = np.zeros((image_shape, image_shape))
        for image in images:
            image = image.reshape(image_shape, image_shape)
            cov_matrix += np.dot(image.T, image)
        cov_matrix /= images.shape[0]

        eig_values, eig_vectors = np.linalg.eigh(cov_matrix)
        sorted_indices = np.argsort(eig_values)[::-1]
        eig_values = eig_values[sorted_indices]
        eig_vectors = eig_vectors[:, sorted_indices]

        # 根据累计贡献率确定特征向量的数量
        cumulative_sum = np.cumsum(eig_values)
        total_sum = cumulative_sum[-1]
        num_components = np.searchsorted(cumulative_sum / total_sum, self.threshold) + 1

        self.projection_matrix = eig_vectors[:, :num_components]

    def transform(self, images):
        image_shape = 60  # 硬编码图像尺寸为 60x60
        projected_images = []
        for image in images:
            image = image.reshape(image_shape, image_shape)
            projected_image = np.dot(image, self.projection_matrix)
            projected_images.append(projected_image.flatten())
        return np.array(projected_images)
