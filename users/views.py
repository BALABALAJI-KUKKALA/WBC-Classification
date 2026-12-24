
import os

from django.conf import settings
from django.shortcuts import render, redirect
from django.contrib import messages
from django.core.files.storage import FileSystemStorage

from .models import UserRegistrationModel
from PIL import Image


# WBC class names
class_names = [
    'EOSINOPHIL',
    'LYMPHOCYTE',
    'MONOCYTE',
    'NEUTROPHIL'
]


# ---------------------------------
# USER REGISTRATION
# ---------------------------------

def UserRegisterActions(request):

    if request.method == 'POST':

        name = request.POST['name']
        loginid = request.POST['loginid']
        password = request.POST['password']
        mobile = request.POST['mobile']
        email = request.POST['email']
        locality = request.POST['locality']
        address = request.POST['address']
        city = request.POST['city']
        state = request.POST['state']

        # Check existing email
        if UserRegistrationModel.objects.filter(email=email).exists():
            messages.error(
                request,
                "User already exists with this email"
            )
            return redirect('UserRegisterForm')

        # Check existing login ID
        if UserRegistrationModel.objects.filter(loginid=loginid).exists():
            messages.error(
                request,
                "Login ID already taken"
            )
            return redirect('UserRegisterForm')

        user = UserRegistrationModel(
            name=name,
            loginid=loginid,
            password=password,
            mobile=mobile,
            email=email,
            locality=locality,
            address=address,
            city=city,
            state=state,
            status='waiting'
        )

        user.save()

        messages.success(
            request,
            "Registration successful!"
        )

        return redirect('UserRegisterForm')

    return render(request, 'UserRegistrations.html')


# ---------------------------------
# USER LOGIN
# ---------------------------------

def UserLoginCheck(request):

    if request.method == "POST":

        loginid = request.POST.get('loginid')
        pswd = request.POST.get('pswd')

        try:

            check = UserRegistrationModel.objects.get(
                loginid=loginid,
                password=pswd
            )

            status = check.status

            if status == "activated":

                request.session['id'] = check.id
                request.session['loggeduser'] = check.name
                request.session['loginid'] = loginid
                request.session['email'] = check.email

                return render(
                    request,
                    'users/UserHomePage.html',
                    {}
                )

            else:

                messages.success(
                    request,
                    'Your Account Not at activated'
                )

                return render(request, 'UserLogin.html')

        except UserRegistrationModel.DoesNotExist:

            messages.error(
                request,
                'Invalid Login id and password'
            )

    return render(request, 'UserLogin.html', {})


# ---------------------------------
# USER HOME
# ---------------------------------

def UserHome(request):

    return render(
        request,
        'users/UserHomePage.html',
        {}
    )


# ---------------------------------
# INDEX PAGE
# ---------------------------------

def index(request):

    return render(request, "index.html")


# ---------------------------------
# MODEL TRAINING
# ---------------------------------

def training(request):

    # TensorFlow imports only when training is requested
    import numpy as np
    import tensorflow as tf
    import matplotlib.pyplot as plt

    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (
        Dense,
        Dropout,
        Flatten,
        BatchNormalization,
        Conv2D,
        MaxPooling2D
    )

    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from tensorflow.keras import backend as K

    img_width = 120
    img_height = 160

    train_data_dir = os.path.join(
        settings.BASE_DIR,
        'media',
        'main_dataset',
        'train'
    )

    test_data_dir = os.path.join(
        settings.BASE_DIR,
        'media',
        'main_dataset',
        'test'
    )

    nb_train_samples = 9957
    nb_validation_samples = 2487

    batch_size = 32
    epochs = 15

    if K.image_data_format() == 'channels_first':

        input_shape = (
            3,
            img_width,
            img_height
        )

    else:

        input_shape = (
            img_width,
            img_height,
            3
        )

    # Data augmentation
    train_datagen = ImageDataGenerator(
        rescale=1. / 255,
        shear_range=0.3,
        zoom_range=0.2,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True
    )

    test_datagen = ImageDataGenerator(
        rescale=1. / 255
    )

    # Training images
    train_batches = train_datagen.flow_from_directory(
        train_data_dir,
        target_size=(img_width, img_height),
        batch_size=batch_size,
        class_mode='categorical'
    )

    # Testing images
    test_batches = test_datagen.flow_from_directory(
        test_data_dir,
        target_size=(img_width, img_height),
        batch_size=batch_size,
        class_mode='categorical'
    )

    # CNN model architecture
    model = Sequential([

        BatchNormalization(input_shape=input_shape),

        Conv2D(
            32,
            (3, 3),
            padding='same',
            activation='relu'
        ),

        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        Conv2D(
            32,
            (3, 3),
            padding='same',
            activation='relu'
        ),

        MaxPooling2D(pool_size=(2, 2)),

        Conv2D(
            64,
            (3, 3),
            padding='same',
            activation='relu'
        ),

        MaxPooling2D(pool_size=(2, 2)),

        Conv2D(
            64,
            (3, 3),
            padding='same',
            activation='relu'
        ),

        MaxPooling2D(pool_size=(2, 2)),

        Conv2D(
            128,
            (3, 3),
            padding='same',
            activation='relu'
        ),

        MaxPooling2D(pool_size=(2, 2)),

        Conv2D(
            128,
            (3, 3),
            padding='same',
            activation='relu'
        ),

        MaxPooling2D(pool_size=(2, 2)),

        Flatten(),

        Dense(128, activation='relu'),
        Dense(64, activation='relu'),

        Dropout(0.5),

        Dense(4, activation='softmax')
    ])

    model.compile(
        loss='categorical_crossentropy',
        optimizer='rmsprop',
        metrics=['accuracy']
    )

    # Train model
    history = model.fit(
        train_batches,
        steps_per_epoch=nb_train_samples // batch_size,
        epochs=epochs,
        validation_data=test_batches,
        validation_steps=nb_validation_samples // batch_size,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=4
            )
        ]
    )

    # Save trained model
    model_path = os.path.join(
        settings.BASE_DIR,
        'multiclass.h5'
    )

    model.save(model_path)

    # Training results
    accs = history.history['accuracy']
    val_accs = history.history['val_accuracy']

    loss = history.history['loss']
    val_loss = history.history['val_loss']

    return render(
        request,
        'users/training.html',
        {
            'accuracy': accs,
            'val_accuracy': val_accs,
            'loss': loss,
            'val_loss': val_loss
        }
    )


# ---------------------------------
# WBC IMAGE PREDICTION
# ---------------------------------

def predictions(request):

    predicted_class = None
    file_url = None

    if request.method == 'POST' and request.FILES.get('image'):

        uploaded_file = request.FILES['image']

        fs = FileSystemStorage()

        filename = fs.save(
            uploaded_file.name,
            uploaded_file
        )

        file_url = fs.url(filename)

        img_path = os.path.join(
            fs.location,
            filename
        )

        try:

            # Read uploaded image
            img = Image.open(img_path).convert('RGB')

            # Resize image
            img = img.resize((160, 120))

            # Convert image into array
            import numpy as np

            img_array = np.array(img)

            # Basic image validation
            if np.std(img_array) < 20:

                predicted_class = (
                    "Invalid image. "
                    "Upload a proper blood cell image."
                )

            else:

                # Normalize image
                img_array = img_array / 255.0

                # Add batch dimension
                img_array = np.expand_dims(
                    img_array,
                    axis=0
                )

                # Import TensorFlow only for prediction
                from tensorflow.keras.models import load_model

                # Load saved CNN model
                model_path = os.path.join(
                    settings.BASE_DIR,
                    'multiclass.h5'
                )

                model = load_model(
                    model_path,
                    compile=False
                )

                # Predict WBC class
                prediction = model.predict(
                    img_array,
                    verbose=0
                )[0]

                confidence = np.max(prediction)

                class_index = np.argmax(prediction)

                # Difference between top two predictions
                sorted_preds = np.sort(prediction)

                margin = (
                    sorted_preds[-1] -
                    sorted_preds[-2]
                )

                # Prediction validation
                if confidence < 0.95 or margin < 0.50:

                    predicted_class = (
                        "Invalid image. "
                        "Please upload a valid blood cell image."
                    )

                else:

                    predicted_class = class_names[class_index]

        except Exception as e:

            print(
                "Prediction Error:",
                str(e)
            )

            predicted_class = (
                "Invalid file. Please upload an image."
            )

    return render(
        request,
        'users/detection.html',
        {
            'predicted_class': predicted_class,
            'image_url': file_url
        }
    )
