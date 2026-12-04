import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Configuration
EPOCHS = 20
BATCH_SIZE = 64

os.makedirs("outputs", exist_ok=True)

# CIFAR-10 Dataset
(x_train, y_train), (x_test, y_test) = (
    tf.keras.datasets.cifar10.load_data()
)

class_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# Data Preprocessing
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

y_train = y_train.flatten()
y_test = y_test.flatten()

# Data Augmentation
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.10)
])

# CNN Model Architecture
model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(32, 32, 3)),

    data_augmentation,

    # Convolutional Layer 1
    tf.keras.layers.Conv2D(
        32, (3, 3), padding="same"
    ),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Activation("relu"),
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Convolutional Layer 2
    tf.keras.layers.Conv2D(
        64, (3, 3), padding="same"
    ),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Activation("relu"),
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Convolutional Layer 3
    tf.keras.layers.Conv2D(
        128, (3, 3), padding="same"
    ),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Activation("relu"),
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Fully Connected Layers
    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(128, activation="relu"),

    # Regularization
    tf.keras.layers.Dropout(0.4),

    # Output Layer
    tf.keras.layers.Dense(10, activation="softmax")
])

# Compile Model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Model Summary
model.summary()

# Early Stopping
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True,
    start_from_epoch=10
)

# Model Checkpoint
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    "outputs/best_model.keras",
    monitor="val_loss",
    save_best_only=True
)

# Train Model
history = model.fit(
    x_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.1,
    callbacks=[early_stopping, checkpoint]
)

# Evaluate Model
test_loss, test_accuracy = model.evaluate(
    x_test, y_test
)

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)

# Predictions
predictions = model.predict(x_test)

y_pred = np.argmax(predictions, axis=1)

# Classification Report
report = classification_report(
    y_test,
    y_pred,
    target_names=class_names,
    zero_division=0
)

print("\nClassification Report:")
print(report)

with open(
    "outputs/classification_report.txt",
    "w"
) as file:
    file.write(report)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

fig, ax = plt.subplots(figsize=(10, 10))

display.plot(
    ax=ax,
    xticks_rotation=45,
    colorbar=False
)

plt.title("CNN Confusion Matrix")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png")
plt.show()

# Accuracy Graph
plt.figure()

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.savefig("outputs/accuracy.png")
plt.show()

# Loss Graph
plt.figure()

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.savefig("outputs/loss.png")
plt.show()

# Save Final Model
model.save("outputs/final_cnn_model.keras")

print("\nCNN Image Classification Completed!")
