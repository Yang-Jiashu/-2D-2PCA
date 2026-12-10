import numpy as np

class TwoD2PCA:
    def __init__(self, threshold=0.95):
        self.threshold = threshold
        self.row_proj_matrix = None
        self.col_proj_matrix = None

    def fit(self, images):
        image_shape = 60
        row_cov_matrix = np.zeros((image_shape, image_shape))
        col_cov_matrix = np.zeros((image_shape, image_shape))

        for image in images:
            image = image.reshape(image_shape, image_shape)
            row_cov_matrix += np.dot(image.T, image)
            col_cov_matrix += np.dot(image, image.T)

        row_cov_matrix /= images.shape[0]
        col_cov_matrix /= images.shape[0]

        row_eig_values, row_eig_vectors = np.linalg.eigh(row_cov_matrix)
        col_eig_values, col_eig_vectors = np.linalg.eigh(col_cov_matrix)

        row_sorted_indices = np.argsort(row_eig_values)[::-1]
        col_sorted_indices = np.argsort(col_eig_values)[::-1]

        row_eig_values = row_eig_values[row_sorted_indices]
        col_eig_values = col_eig_values[col_sorted_indices]

        row_eig_vectors = row_eig_vectors[:, row_sorted_indices]
        col_eig_vectors = col_eig_vectors[:, col_sorted_indices]

        # 根据累计贡献率确定行和列方向的特征向量数量
        row_cumulative_sum = np.cumsum(row_eig_values)
        row_total_sum = row_cumulative_sum[-1]
        row_num_components = np.searchsorted(row_cumulative_sum / row_total_sum, self.threshold) + 1

        col_cumulative_sum = np.cumsum(col_eig_values)
        col_total_sum = col_cumulative_sum[-1]
        col_num_components = np.searchsorted(col_cumulative_sum / col_total_sum, self.threshold) + 1

        self.row_proj_matrix = row_eig_vectors[:, :row_num_components]
        self.col_proj_matrix = col_eig_vectors[:, :col_num_components]

    def transform(self, images):
        image_shape = 60
        projected_images = []
        for image in images:
            image = image.reshape(image_shape, image_shape)
            projected_image = np.dot(np.dot(self.col_proj_matrix.T, image), self.row_proj_matrix)
            projected_images.append(projected_image.flatten())
        return np.array(projected_images)
