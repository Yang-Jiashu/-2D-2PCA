import numpy as np

def preprocess_data(images):
    mean_image = np.mean(images, axis=0)
    images_centered = images - mean_image
    return images_centered, mean_image
