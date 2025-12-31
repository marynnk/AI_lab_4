import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import random
from sklearn.metrics import confusion_matrix
from training_scenarios import training_scenarios
from helpers import visualize_dataset_item, show_history_charts, read_model_and_history, preprocess_image, train_models, \
    show_error_matrix

mnist_dataset = tf.keras.datasets.mnist.load_data()
(train_images, train_labels), (test_images, test_labels) = mnist_dataset

print("Dataset content")
print(train_images.shape)
print(train_labels.shape)
print(test_images.shape)
print(test_labels.shape)

item_index = 0
visualize_dataset_item(train_images[item_index], train_labels[item_index])

plt.hist(train_labels, bins = 10)
plt.hist(test_labels, bins = 10)
plt.show()

print('\n\nStart models training')
train_models(mnist_dataset, training_scenarios)
print('\nModels training complete\n')


print('Load saved models')
print('Start model evaluation and charts')
for scenario in training_scenarios:
    print(f'\nModel: {scenario["label"]}')
    model, history = read_model_and_history(scenario['name'])
    show_history_charts(history, scenario['label'])
    print(f'Model: {scenario["label"]} chart built')

    print(f"Test model {scenario["label"]}")
    test_ds = tf.data.Dataset.from_tensor_slices((test_images, test_labels))
    test_ds = test_ds.map(lambda x, y: (preprocess_image(x), y))
    test_ds = test_ds.batch(128)

    results = model.evaluate(test_ds)
    print(f"Results for model {scenario['label']}:")
    print(f"Loss: {results[0]:.4f}")
    print(f"Accuracy: {results[1]:.2%}")

    predictions = model.predict(test_ds)

    indices = random.sample(range(len(test_images)), 5)

    for idx in indices:
        predicted_label = np.argmax(predictions[idx])
        actual_label = test_labels[idx]
        print(f"Example №{idx}: Real: {actual_label}, Predicted: {predicted_label}")

    y_pred_all = np.argmax(predictions, axis=1)
    cm = confusion_matrix(test_labels, y_pred_all)
    show_error_matrix(cm, scenario['label'])