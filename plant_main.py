import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from tensorflow.keras import layers, models

data_dir = 'C:\\Documents\\plant_disease\\plant\\New Plant Diseases Dataset(Augmented)\\New Plant Diseases Dataset(Augmented)' # Replace with your actual path
batch_size = 32
img_height = 224 
img_width = 224

# 1. Load the training dataset
train_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir+'\\train',
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(img_height, img_width),
    batch_size=batch_size
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir+'\\valid',
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(img_height, img_width),
    batch_size=batch_size
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    'C:\\Documents\\plant_disease\\plant\\test', 
    shuffle=False, 
    image_size=(224, 224),
    batch_size=32
)

class_names = train_ds.class_names
num_classes = len(class_names)
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)


model = models.Sequential([
    # Input normalization
    layers.Rescaling(1./255, input_shape=(img_height, img_width, 3)),
    
    # Convolutional Layers
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D(),
    
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(),
    
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(num_classes, activation='softmax') 
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy', 
              metrics=['accuracy'])
epochs = 10
print("Dataset loaded successfully. Starting training...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs, batch_size=batch_size, verbose=1
)

print("Evaluating on test data...")
loss, accuracy = model.evaluate(test_ds)
print(f"Final Test Accuracy: {accuracy}")

# Confusion Matrix
y_pred_raw = model.predict(test_ds)
y_pred = np.argmax(y_pred_raw, axis=1)
y_true = np.concatenate([y for x, y in test_ds], axis=0)

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names)
plt.show()

