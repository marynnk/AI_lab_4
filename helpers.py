import tensorflow as tf
import json
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

def preprocess_image(image):
    image = tf.reshape(image, [28, 28, 1])
    image = tf.image.per_image_standardization(image)
    return image

def visualize_dataset_item(x, y):
    print("Digit:", y)
    plt.imshow(x, cmap=plt.cm.gray)
    plt.axis('off')
    plt.show()


def show_history_charts(history_data, chart_name):
    plt.plot(history_data['loss'])
    plt.plot(history_data['val_loss'])
    plt.title(f'{chart_name} model loss')
    plt.ylabel('loss')
    plt.xlabel('epoch')
    plt.legend(['train', 'validation'], loc='upper left')
    plt.show()
    plt.plot(history_data['sparse_categorical_accuracy'])
    plt.plot(history_data['val_sparse_categorical_accuracy'])
    plt.title(f'{chart_name} model sparse categorical accuracy')
    plt.ylabel('accuracy')
    plt.xlabel('epoch')
    plt.legend(['train', 'validation'], loc='upper left')
    plt.ylim(0.9, 1)
    plt.show()


def show_error_matrix(cm, model_name):
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Real')
    plt.title(f'Error matrix {model_name}')
    plt.show()


def create_model_folder(model_name):
    path = Path(f"trained/{model_name}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_model_file_paths(model_name):
    model_folder = create_model_folder(model_name)
    model_path = Path(f'{model_folder}/model.keras')
    history_path = Path(f'{model_folder}/history.json')
    return model_path, history_path


def read_model_and_history(model_name):
    model_path, history_path = get_model_file_paths(model_name)
    return tf.keras.models.load_model(model_path), json.load(open(history_path))


def train_model_and_save(train_params, epochs, train_ds, val_ds, model_name):
    model_path, history_path = get_model_file_paths(model_name)
    print(f'\n--- Training model {model_name} ---')
    if model_path.exists() and history_path.exists():
        print(f'--- Model {model_name} already exists. Skipping training. ---')
        return

    model = tf.keras.models.Sequential(train_params)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['sparse_categorical_accuracy'])
    history = model.fit(train_ds, epochs=epochs, validation_data=val_ds)
    model.save(model_path)
    with open(history_path, 'w') as f:
        json.dump(history.history, f)
    print(f'--- Training complete. Saved model to {model_path} ---')

def get_training_ds(mnist_dataset):
    (train_images, train_labels), _ = mnist_dataset
    total_count = len(train_labels)
    images_dataset = tf.data.Dataset.from_tensor_slices(train_images)
    images_dataset = images_dataset.map(preprocess_image)
    labels_dataset = tf.data.Dataset.from_tensor_slices(train_labels)
    dataset = tf.data.Dataset.zip((images_dataset, labels_dataset))
    dataset = dataset.shuffle(buffer_size=1024)
    train_dataset = dataset.take(round(total_count * 0.8))
    val_dataset = dataset.skip(round(total_count * 0.8))
    train_dataset = train_dataset.batch(128, drop_remainder=False)
    train_dataset = train_dataset.prefetch(4)
    val_dataset = val_dataset.batch(1, drop_remainder=False)
    val_dataset = val_dataset.prefetch(4)
    return train_dataset, val_dataset

def train_models(mnist_dataset, training_scenarios):
    train_ds, val_ds = get_training_ds(mnist_dataset)
    for scenario in training_scenarios:
        train_model_and_save(scenario['layers'], scenario['epochs'], train_ds, val_ds, scenario['name'])