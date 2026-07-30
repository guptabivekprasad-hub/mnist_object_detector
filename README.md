# 🎯 MNIST Object Detection and Classification with Custom CNN

An end-to-end computer vision project demonstrating how to build a multi-output Convolutional Neural Network (CNN) using TensorFlow's Functional API[cite: 1]. 

This model goes beyond simple classification by training a network to both identify a digit and predict its bounding box coordinates on a larger image canvas[cite: 1].

## 📌 Overview
Instead of relying on standard classification, this project implements a custom data generation pipeline to step into object detection[cite: 1]. 
* **The Data Process**: It takes standard 28x28 MNIST digits and places them randomly onto a larger 75x75 black canvas[cite: 1].
* **The Labels**: It generates normalized bounding box coordinates (values between 0.0 and 1.0) alongside the traditional class labels (0-9)[cite: 1].
* **The Model**: A custom CNN is trained to simultaneously output the digit's class and its localization coordinates[cite: 1].

## 🧠 Model Architecture
The network is built using the TensorFlow/Keras Functional API to support multiple simultaneous outputs[cite: 1]:
* **Input Layer**: Accepts `75x75x1` grayscale images[cite: 1].
* **Feature Extractor (Backbone)**: Three sets of `Conv2D` + `MaxPooling2D` layers (increasing from 32 to 128 filters) followed by a `Flatten` and a 128-neuron `Dense` layer[cite: 1].
* **Branch 1 (Classification Head)**: A 10-neuron `Dense` layer with a `softmax` activation to predict the digit class[cite: 1].
* **Branch 2 (Bounding Box Regression Head)**: A 4-neuron `Dense` layer with a `sigmoid` activation to predict the bounding box coordinates (`x_min, y_min, x_max, y_max`)[cite: 1].

## ⚙️ Compilation & Training
The model handles two different types of machine learning tasks simultaneously, requiring a specialized compilation step:
* **Classification Loss**: Uses `sparse_categorical_crossentropy` to measure classification accuracy[cite: 1].
* **Regression Loss**: Uses Mean Squared Error (`mse`) to measure bounding box localization accuracy[cite: 1].
* **Loss Weights**: The bounding box loss is weighted at `2.0`, while the classification loss is weighted at `1.0` to balance the network's learning priorities[cite: 1].
* **Training Details**: The model trains on 30,000 synthetic samples for 10 epochs using a batch size of 64[cite: 1].

## 🛠️ Tech Stack
* **Python 3**[cite: 1]
* **TensorFlow / Keras** (Model building and Functional API)[cite: 1]
* **TensorFlow Datasets (TFDS)** (Loading the base MNIST dataset)[cite: 1]
* **NumPy** (Data manipulation and synthetic canvas generation)[cite: 1]
* **Matplotlib** (Visualization with custom bounding box patches)[cite: 1]

## 🚀 How to Run
1. **Open the Notebook:** Upload the provided `.ipynb` file to Google Colab.
2. **Setup Hardware:** Ensure your runtime has a GPU enabled for faster training (`Runtime > Change runtime type`).
3. **Run the Code:** Execute the cells sequentially. The notebook will automatically download the MNIST dataset via TFDS, generate the synthetic images, build/train the model, and plot the predictions[cite: 1].

## 📈 Visualization
The final cell includes a custom plotting function using `matplotlib.patches.Rectangle` to visually evaluate the model's performance on the test data[cite: 1]. 
* **Green Boxes**: Ground Truth bounding boxes[cite: 1].
* **Red Boxes**: Model Predicted bounding boxes[cite: 1].
* **Titles**: Displays both the true label and predicted label, highlighting mismatches in red for easy debugging[cite: 1].
