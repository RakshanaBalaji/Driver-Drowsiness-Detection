#!/usr/bin/env python
# coding: utf-8

# In[1]:


import tensorflow as tf
print(tf.__version__)


# In[2]:


exit()


# In[1]:


import warnings
warnings.filterwarnings('ignore')

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dropout, BatchNormalization
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

print("TensorFlow Version:", tf.__version__)


# In[6]:


train_path = r"D:\DS_ Driver Drowsiness Detection\Data\data\train"
val_path = r"D:\DS_ Driver Drowsiness Detection\Data\data\validation"
test_path = r"D:\DS_ Driver Drowsiness Detection\Data\data\test"


# In[7]:


IMG_SIZE = 224
BATCH_SIZE = 32


# In[8]:


train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    zoom_range=0.2,
    horizontal_flip=True
)

val_test_datagen = ImageDataGenerator(
    rescale=1./255
)


# In[9]:


train_data = train_datagen.flow_from_directory(
    train_path,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

val_data = val_test_datagen.flow_from_directory(
    val_path,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

test_data = val_test_datagen.flow_from_directory(
    test_path,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)


# In[10]:


print(train_data.class_indices)


# In[11]:


images, labels = next(train_data)

plt.figure(figsize=(12,8))

for i in range(9):
    plt.subplot(3,3,i+1)
    plt.imshow(images[i])
    plt.axis('off')

plt.tight_layout()
plt.show()


# In[12]:


cnn_model = Sequential([
    
    Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)),
    MaxPooling2D(2,2),
    BatchNormalization(),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    BatchNormalization(),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    BatchNormalization(),

    Flatten(),

    Dense(128, activation='relu'),
    Dropout(0.5),

    Dense(1, activation='sigmoid')
])


# In[14]:


import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'


# In[15]:


import tensorflow as tf


# In[16]:


cnn_model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)


# In[17]:


cnn_model.summary()


# In[18]:


history = cnn_model.fit(
    train_data,
    validation_data=val_data,
    epochs=10
)


# In[19]:


cnn_model.save(r"D:\DS_ Driver Drowsiness Detection\Models\cnn_model.keras")


# In[20]:


loss, accuracy = cnn_model.evaluate(test_data)

print("Test Accuracy:", accuracy)


# In[21]:


predictions = cnn_model.predict(test_data)

predicted_classes = (predictions > 0.5).astype(int)


# In[22]:


cm = confusion_matrix(
    test_data.classes,
    predicted_classes
)

print(cm)


# In[23]:


print(classification_report(
    test_data.classes,
    predicted_classes
))


# In[24]:


plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])

plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')

plt.legend(['Train', 'Validation'])

plt.show()


# In[25]:


plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])

plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')

plt.legend(['Train', 'Validation'])

plt.show()


# In[26]:


base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224,224,3)
)

base_model.trainable = False


# In[27]:


mobilenet_model = Sequential([
    
    base_model,

    tf.keras.layers.GlobalAveragePooling2D(),

    Dense(128, activation='relu'),
    Dropout(0.5),

    Dense(1, activation='sigmoid')
])


# In[28]:


mobilenet_model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)


# In[29]:


mobilenet_history = mobilenet_model.fit(
    train_data,
    validation_data=val_data,
    epochs=5
)


# In[30]:


mobilenet_model.save(
    r"D:\DS_ Driver Drowsiness Detection\Models\mobilenet_model.keras"
)


# In[31]:


def fatigue_stage(prediction):
    
    if prediction == 1:
        return "Alert"

    elif prediction == 0:
        return "Severe Fatigue"

    else:
        return "Mild Fatigue"


# In[32]:


fatigue_levels = []

for i in range(50):

    if i < 20:
        fatigue_levels.append(0)

    elif i < 35:
        fatigue_levels.append(1)

    else:
        fatigue_levels.append(2)

plt.figure(figsize=(10,5))

plt.plot(fatigue_levels)

plt.title("Driver Fatigue Progression Curve")

plt.xlabel("Time")
plt.ylabel("Fatigue Level")

plt.show()


# In[33]:


results_df = pd.DataFrame({
    "Actual": test_data.classes,
    "Predicted": predicted_classes.flatten()
})

results_df.to_csv(
    r"D:\DS_ Driver Drowsiness Detection\Outputs\reports\prediction_results.csv",
    index=False
)

print("CSV Saved Successfully")


# In[34]:


fatigue_levels = []

for i in range(50):

    if i < 20:
        fatigue_levels.append("Alert")

    elif i < 35:
        fatigue_levels.append("Mild Fatigue")

    else:
        fatigue_levels.append("Severe Fatigue")

fatigue_df = pd.DataFrame({
    "Time": range(1, 51),
    "Fatigue_Level": fatigue_levels
})

fatigue_df.to_csv(
    r"D:\DS_ Driver Drowsiness Detection\Outputs\reports\fatigue_progression.csv",
    index=False
)

print("Fatigue CSV Saved Successfully")


# In[35]:


plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])

plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')

plt.legend(['Train', 'Validation'])

plt.savefig(
    r"D:\DS_ Driver Drowsiness Detection\Outputs\plots\accuracy_plot.png"
)

plt.show()


# In[36]:


plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])

plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')

plt.legend(['Train', 'Validation'])

plt.savefig(
    r"D:\DS_ Driver Drowsiness Detection\Outputs\plots\loss_plot.png"
)

plt.show()


# In[37]:


import seaborn as sns

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig(
    r"D:\DS_ Driver Drowsiness Detection\Outputs\plots\confusion_matrix.png"
)

plt.show()


# In[38]:


plt.figure(figsize=(10,5))

plt.plot(fatigue_levels)

plt.title("Driver Fatigue Progression Curve")
plt.xlabel("Time")
plt.ylabel("Fatigue Level")

plt.savefig(
    r"D:\DS_ Driver Drowsiness Detection\Outputs\plots\fatigue_progression_curve.png"
)

plt.show()


# In[ ]:




