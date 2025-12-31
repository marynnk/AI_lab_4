import tensorflow as tf

training_scenarios = [
    {
        "name": "first_train",
        "epochs": 5,
        "label": "First train",
        "layers": [
            tf.keras.layers.Conv2D(32, (3, 3), input_shape=(28, 28, 1), activation='relu'),
            tf.keras.layers.MaxPool2D(),
            tf.keras.layers.Conv2D(64, (2, 2), activation='relu'),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dense(10, activation='softmax')
        ]
    },
    {
        "name": "train_with_dropout",
        "epochs": 10,
        "label": "Train with dropout",
        "layers": [
            tf.keras.layers.Conv2D(32, (3, 3), input_shape=(28, 28, 1), activation='relu'),
            tf.keras.layers.MaxPool2D(),
            tf.keras.layers.Conv2D(64, (2, 2), activation='relu'),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dropout(0.35),
            tf.keras.layers.Dense(10, activation='softmax')
        ]
    },
    {
        "name": "train_with_arch_and_iterations",
        "epochs": 20,
        "label": "Train with updated arch and iterations count",
        "layers": [
            tf.keras.layers.Conv2D(32, (5, 5), padding='same', input_shape=(28, 28, 1), activation='relu'),
            tf.keras.layers.Conv2D(32, (5, 5), padding='same', activation='relu'),
            tf.keras.layers.MaxPool2D(),
            tf.keras.layers.Conv2D(64, (2, 2), padding='same', activation='relu'),
            tf.keras.layers.Conv2D(64, (2, 2), padding='same', activation='relu'),
            tf.keras.layers.MaxPool2D(),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(256, activation='relu'),
            tf.keras.layers.Dropout(0.4),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dropout(0.35),
            tf.keras.layers.Dense(10, activation='softmax')
        ]
    },
    {
        "name": "deep_cnn_with_batchnorm",
        "epochs": 15,
        "label": "Deep CNN with BatchNormalization",
        "layers": [
            tf.keras.layers.Conv2D(32, (3, 3), padding='same', input_shape=(28, 28, 1), activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPool2D(),
            tf.keras.layers.Dropout(0.2),

            tf.keras.layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPool2D(),
            tf.keras.layers.Dropout(0.3),

            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.4),
            tf.keras.layers.Dense(10, activation='softmax')
        ]
    }
]
