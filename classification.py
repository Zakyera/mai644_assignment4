from load_data import *
import matplotlib.pyplot as plt
import numpy as np

def show_grid(images, title="Image Grid"):

    sz = int(np.sqrt(len(images)).round())

    fig, axes = plt.subplots(sz, sz, figsize=(8, 8))
    fig.suptitle(title)
    for i, ax in enumerate(axes.flat):
        img = images[i].permute(1, 2, 0).numpy()  # Convert CHW to HWC
        ax.imshow(img)
        ax.axis('off')
    plt.tight_layout()
    plt.show()

### 0.LOAD DATA
# A portion of the CIFAR-10 dataset is loaded using torchvision
x1_train, x2_train, y1_train_labels, y2_train_labels, x1_test, x2_test, y1_test_labels, y2_test_labels = load_data()
#x1_train - airplane images for training [200,32,32,3]
#x2_train - automobile images for training [200,32,32,3]
#y1_train_labels - airplane train image labels [200,1]
#y2_train_labels - automobile train image labels [200,1]
#x1_test - airplane images for testing [100,32,32,3]
#x2_test - automobile images for testing [100,32,32,3]
#y1_test_labels - airplane test image labels [100,1]
#y2_test_labels - automobile test image labels [100,1]
print('Number of samples for training: %d for class 1 and %d for class 2'%(len(x1_train),len(x2_train)))
print('Number of samples for testing: %d for class 1 and %d for class 2'%(len(x1_test),len(x2_test)))

# Show grid for airplanes and automobiles
show_grid(x1_train[:196], title="Training Set - Airplanes")
show_grid(x2_train[:196], title="Training Set - Automobiles")

show_grid(x1_test, title="Testing Set - Airplanes")
show_grid(x2_test, title="Testing Set - Automobiles")

### 1.FEATURE EXTRACTION
# Extract feature vectors for both the training and testing images of each class and from two arrays of size (N,M)
# one for testing and one for training by concatenating the features of both classes.
# N - number of samples
# M - number of features
# Concatenate the labels for both classes and form two vectors (of size Nx1) for training and testing.
# Experiment with two feature types 1) Raw pixels: vectorize the RGB pixel values and 2) HoG: Extract the histogram of
# oriented gradient features using the hog function provided by scikit-image

# YOUR CODE GOES HERE

### 2. Classifier Training
# Use the support vector machine classifier and K-Nearest-Neibor function provided by scikit-learn to train classifiers
# Read the sci-kit documentation to understand what input they expect.
# For SVM: Experiment with different kernels: 'linear','poly','RBF'
# For K-NN: experiment with K=1,3,5, and 7

# YOUR CODE GOES HERE

### 3. Evaluate performance on Test Set

# YOUR CODE GOES HERE