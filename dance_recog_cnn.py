# Python program to train a CNN on a dance posture dataset
import os
import numpy as np
import tensorflow as tf,keras
from keras import Input
from tensorflow.keras.utils import load_img, img_to_array, to_categorical
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout,GlobalAveragePooling2D
from tensorflow.keras.models import Sequential,Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import MobileNetV2

# Set parameters
img_width, img_height = 224, 224
batch_size = 32
epochs = 10
train_data_dir = 'data/train'
validation_data_dir = 'data/validation' 

pre_trained_model_name ='dance_posture_mobilenet_model.h5'
simple_cnn_trained_model_name ='dance_posture_cnn_model.h5'

def build_and_train_pt_model():
    train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
    )
    val_datagen = ImageDataGenerator(rescale=1./255)

    train_gen = train_datagen.flow_from_directory(
        train_data_dir,
        target_size=(img_width, img_height),
        batch_size=batch_size,
        class_mode='categorical'
    )
    val_gen = val_datagen.flow_from_directory(
        validation_data_dir,
        target_size=(img_width, img_height),
        batch_size=batch_size,
        class_mode='categorical'    
    )
    # --- Load Pretrained Model (MobileNetV2) ---
    base_model = MobileNetV2(
        weights='imagenet', 
        include_top=False,  # exclude the default classifier
        input_shape=(img_width, img_height, 3)
    )
    base_model.trainable = False  # freeze pretrained layers

    # --- Add Custom Layers ---
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    predictions = Dense(train_gen.num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=predictions)

    # --- Compile ---
    model.compile(optimizer=Adam(learning_rate=1e-4),
                loss='categorical_crossentropy',
                metrics=['accuracy'])

    # --- Train ---
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs
    )

    base_model.trainable = True
    for layer in base_model.layers[:-30]:  # keep earlier layers frozen
        layer.trainable = False

    model.compile(optimizer=Adam(learning_rate=1e-5),
                loss='categorical_crossentropy',
                metrics=['accuracy'])

    fine_tune_epochs = 3
    total_epochs = epochs + fine_tune_epochs

    history_fine = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=total_epochs,
        initial_epoch=history.epoch[-1]
    )
    model.save('dance_posture_mobilenet_model.h5')


def build_and_train_model():
    # Data augmentation and preprocessing
    train_datagen = ImageDataGenerator( 
        rescale=1./255,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True
    )
    validation_datagen = ImageDataGenerator(rescale=1./255)
    #Use sub-directory name to create labels
    train_generator = train_datagen.flow_from_directory(
        train_data_dir,
        target_size=(img_width, img_height),
        batch_size=batch_size,
        class_mode='categorical'
    )
    validation_generator = validation_datagen.flow_from_directory(
        validation_data_dir,    
        target_size=(img_width, img_height),
        batch_size=batch_size,  
        class_mode='categorical'
    )
    # Build the CNN model
    model = Sequential([
        Input(shape=(img_width, img_height, 3)),
        Conv2D(32, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(512, activation='relu'),
        Dropout(0.5),
        Dense(train_generator.num_classes, activation='softmax')
    ])
    #   model = Sequential()    
    #   model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(img_width, img_height, 3)))
    #   model.add(MaxPooling2D((2, 2))) 
    #   model.add(Conv2D(64, (3, 3), activation='relu'))
    #   model.add(MaxPooling2D((2, 2)))
    #   model.add(Conv2D(128, (3, 3), activation='relu'))   
    #   model.add(MaxPooling2D((2, 2)))
    #   model.add(Flatten())
    #   model.add(Dense(512, activation='relu'))
    #   model.add(Dropout(0.5))
    #   model.add(Dense(train_generator.num_classes, activation='softmax')) 
    # Compile the model
    model.compile(optimizer=Adam(), 
                loss='categorical_crossentropy', 
                metrics=['accuracy']) 
    # Train the model
    model.fit(
        train_generator,
        #steps_per_epoch=train_generator.samples // batch_size,
        epochs=epochs,
        validation_data=validation_generator
        #validation_steps=validation_generator.samples // batch_size
    )

    print(train_generator.class_indices)
    
    # Save the trained model.
    model.save('dance_posture_cnn_model.h5')


#function to read the trained model, apply the same on images under data/test folder and print the predicted labels
def test_trained_model(model_type='pretrained'):
    from tensorflow.keras.models import load_model
    
    if model_type=='simple_cnn':
        model = load_model('dance_posture_cnn_model.h5')
    else:
        model = load_model('dance_posture_mobilenet_model.h5')

    test_data_dir = 'data/test'
    #open a file to write the results
    f = open('results_mobilenet.txt', 'w')
    for img_name in os.listdir(test_data_dir):
        img_path = os.path.join(test_data_dir, img_name)
        img = load_img(img_path, target_size=(img_width, img_height))
        img_array = img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0) 
        prediction = model.predict(img_array)
        predicted_class = np.argmax(prediction, axis=1)
        print(f"Image: {img_name}, Predicted Class: {predicted_class[0]}")  
        f.write(f"{img_name},{predicted_class[0]}\n")
    f.close()

if __name__ == "__main__":
    #prompt user on which model type you want to test with: 'simple_cnn' or 'pretrained'
    input_model_type = input("Enter model type to test with ('simple_cnn' or 'pretrained'): ")
    if input_model_type not in ['simple_cnn', 'pretrained']:
        print("Invalid model type. Please enter 'simple_cnn' or 'pretrained'.")
        exit(1)
    test_trained_model(input_model_type)
    #uncomment below lines to train the models
    #build_and_train_model()
    #build_and_train_pt_model()
    