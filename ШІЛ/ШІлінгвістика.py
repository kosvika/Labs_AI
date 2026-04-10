import tensorflow as tf
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models
import matplotlib
import numpy as np

matplotlib.use('TkAgg')

# 1: ЗАВАНТАЖЕННЯ ДАНИХ
print("Завантаження EMNIST (лише літери)...")
(ds_train_raw, ds_control_raw), ds_info = tfds.load(
    "emnist/byclass",
    split=["train[:10%]", "test[:10%]"],
    shuffle_files=True,
    as_supervised=True,
    with_info=True,
)


def is_letter(image, label):
    return label >= 10


def filter_and_preprocess(image, label):
    # Видаляємо цифри та перенумеровуємо класи: 10..61 -> 0..51
    new_label = label - 10
    # В EMNIST зображення орієнтовані нестандартно, виправляємо
    image = tf.transpose(tf.reshape(image, [28, 28]))
    image = tf.expand_dims(image, -1)
    image = tf.cast(image, tf.float32) / 255.0
    return image, new_label


# 2: ПІДГОТОВКА І РОЗБИТТЯ НА 3 ЧАСТИНИ
batch_size = 128
num_classes = 52
letters_only_map = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
# Тут задається буква, яку перевіряємо
TARGET_LETTER = "g"

train_letters_all = ds_train_raw.filter(is_letter).map(filter_and_preprocess)
control_letters = ds_control_raw.filter(is_letter).map(filter_and_preprocess)

train_total = int(
    train_letters_all.reduce(tf.constant(0, tf.int64), lambda x, _: x + 1).numpy()
)
control_count = int(
    control_letters.reduce(tf.constant(0, tf.int64), lambda x, _: x + 1).numpy()
)

# Робимо 2 частини з train: навчальна + тестова
test_count = max(1, int(train_total * 0.15))
train_count = max(1, train_total - test_count)

train_letters_all = train_letters_all.shuffle(10000, reshuffle_each_iteration=False)
test_letters = train_letters_all.take(test_count)
train_letters = train_letters_all.skip(test_count)

train_data = (
    train_letters.shuffle(10000).batch(batch_size).repeat().prefetch(tf.data.AUTOTUNE)
)
test_data = test_letters.batch(batch_size).prefetch(tf.data.AUTOTUNE)
control_data = control_letters.batch(batch_size).prefetch(tf.data.AUTOTUNE)

steps_per_epoch = max(1, (train_count + batch_size - 1) // batch_size)
test_steps = max(1, (test_count + batch_size - 1) // batch_size)
control_steps = max(1, (control_count + batch_size - 1) // batch_size)

print(f"Кількість класів: {num_classes} (A-Z, a-z)")
print(f"Навчальна вибірка: {train_count}")
print(f"Тестова вибірка: {test_count}")
print(f"Контрольна вибірка: {control_count}")

# 3: ПОБУДОВА НЕЙРОМЕРЕЖІ
model = models.Sequential(
    [
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ]
)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# 4: НАВЧАННЯ
print("\nНавчання нейромережі...")
class TestMetricsCallback(tf.keras.callbacks.Callback):
    def __init__(self, test_dataset, test_steps_count):
        super().__init__()
        self.test_dataset = test_dataset
        self.test_steps_count = test_steps_count

    def on_epoch_end(self, epoch, logs=None):
        test_loss_epoch, test_acc_epoch = self.model.evaluate(
            self.test_dataset, steps=self.test_steps_count, verbose=0
        )
        print(
            f"Кінець епохи {epoch + 1}: "
            f"Test loss = {test_loss_epoch:.4f}, Test accuracy = {test_acc_epoch:.4f}"
        )


test_metrics_callback = TestMetricsCallback(test_data, test_steps)
history = model.fit(
    train_data,
    epochs=5,
    steps_per_epoch=steps_per_epoch,
    validation_data=test_data,
    validation_steps=test_steps,
    callbacks=[test_metrics_callback],
)

# Підготовка осі епох для компактних графіків
epochs_range = range(1, len(history.history["accuracy"]) + 1)

# 5: ОЦІНКА ЯКОСТІ НА ТЕСТОВІЙ І КОНТРОЛЬНІЙ ВИБІРКАХ
print("\nОцінка на тестовій вибірці:")
test_loss, test_acc = model.evaluate(test_data, steps=test_steps, verbose=1)
print(f"Test loss: {test_loss:.4f} | Test accuracy: {test_acc:.4f}")

print("\nОцінка на контрольній вибірці:")
control_loss, control_acc = model.evaluate(control_data, steps=control_steps, verbose=1)
print(f"Control loss: {control_loss:.4f} | Control accuracy: {control_acc:.4f}")

# Компактні графіки в одному вікні (2x2)
labels = ["Test", "Control"]
fig, axs = plt.subplots(2, 2, figsize=(12, 8))

# 1) Accuracy по епохах
axs[0, 0].plot(epochs_range, history.history["accuracy"], marker="o", label="Train accuracy")
axs[0, 0].plot(
    epochs_range,
    history.history["val_accuracy"],
    marker="o",
    label="Validation(Test) accuracy",
)
axs[0, 0].set_title("Accuracy по епохах")
axs[0, 0].set_xlabel("Епоха")
axs[0, 0].set_ylabel("Accuracy")
axs[0, 0].grid(True, linestyle="--", alpha=0.4)
axs[0, 0].legend()

# 2) Loss по епохах
axs[0, 1].plot(epochs_range, history.history["loss"], marker="o", label="Train loss")
axs[0, 1].plot(
    epochs_range,
    history.history["val_loss"],
    marker="o",
    label="Validation(Test) loss",
)
axs[0, 1].set_title("Loss по епохах")
axs[0, 1].set_xlabel("Епоха")
axs[0, 1].set_ylabel("Loss")
axs[0, 1].grid(True, linestyle="--", alpha=0.4)
axs[0, 1].legend()

# 3) Accuracy test vs control
axs[1, 0].bar(labels, [test_acc, control_acc], color=["tab:blue", "tab:orange"])
axs[1, 0].set_ylim(0, 1)
axs[1, 0].set_title("Порівняння accuracy: тестова vs контрольна")
axs[1, 0].set_ylabel("Accuracy")

# 4) Loss test vs control
axs[1, 1].bar(labels, [test_loss, control_loss], color=["tab:blue", "tab:orange"])
axs[1, 1].set_title("Порівняння loss: тестова vs контрольна")
axs[1, 1].set_ylabel("Loss")

plt.tight_layout()
plt.show()

# 6: ВІЗУАЛЬНА ПЕРЕВІРКА ПРИКЛАДУ ЗА ЗАДАНОЮ БУКВОЮ
if TARGET_LETTER not in letters_only_map:
    raise ValueError(
        f"TARGET_LETTER='{TARGET_LETTER}' не підтримується. "
        f"Використовуй A-Z або a-z."
    )

target_label_id = letters_only_map.index(TARGET_LETTER)
found = False

for img, lbl in control_data.take(10):
    preds = model.predict(img, verbose=0)
    lbl_np = lbl.numpy()
    match_indices = np.where(lbl_np == target_label_id)[0]

    if len(match_indices) == 0:
        continue

    idx = int(match_indices[0])
    predicted_char = letters_only_map[np.argmax(preds[idx])]
    actual_char = letters_only_map[lbl_np[idx]]

    print(f"\nЗадана буква: {TARGET_LETTER}")
    print(f"Знайдено приклад з індексом у батчі: {idx}")
    print(f"Прогноз моделі: {predicted_char}")
    print(f"Реальний символ: {actual_char}")

    plt.imshow(img[idx].numpy().squeeze(), cmap="gray")
    plt.title(f"Задано: {TARGET_LETTER} | Прогноз: {predicted_char} | Реально: {actual_char}")
    plt.axis("off")
    plt.show()
    found = True
    break

if not found:
    print(
        f"У перевірених батчах контрольної вибірки не знайдено букву '{TARGET_LETTER}'. "
        "Запусти ще раз або збільш кількість батчів у control_data.take(...)."
    )