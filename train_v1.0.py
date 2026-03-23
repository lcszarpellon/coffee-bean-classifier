import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from keras import layers, regularizers
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "data", "Coffee_Bean.csv")
IMAGES_DIR = os.path.join(BASE_DIR, "data", "images")
MODEL_DIR = os.path.join(BASE_DIR, "models")
CLASS_NAMES = ["Dark", "Green", "Light", "Medium"]
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS_PHASE1 = 15
EPOCHS_PHASE2 = 30
LEARNING_RATE_PHASE1 = 1e-3
LEARNING_RATE_PHASE2 = 1e-5
UNFREEZE_FROM_LAYER = 100
DROPOUT_RATE = 0.4
SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)
os.makedirs(MODEL_DIR, exist_ok=True)


def load_data():
    df = pd.read_csv(CSV_PATH)
    df["filepaths"] = df["filepaths"].apply(lambda p: os.path.join(IMAGES_DIR, p.replace("\\", "/")))

    df_train_full = df[df["data set"] == "train"]
    df_test = df[df["data set"] == "test"]
    df_train, df_val = train_test_split(df_train_full, test_size=0.15, stratify=df_train_full["labels"], random_state=SEED)

    print(f"Treino: {len(df_train)} | Validacao: {len(df_val)} | Teste: {len(df_test)}")
    return df_train.reset_index(drop=True), df_val.reset_index(drop=True), df_test.reset_index(drop=True)


def preprocess(filepath, label, augment=False):
    img = tf.io.read_file(filepath)
    img = tf.image.decode_png(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)

    if augment:
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_flip_up_down(img)
        img = tf.image.random_brightness(img, 0.3)
        img = tf.image.random_contrast(img, 0.7, 1.3)
        img = tf.image.random_saturation(img, 0.7, 1.3)
        k = tf.random.uniform([], 0, 4, dtype=tf.int32)
        img = tf.image.rot90(img, k)

    img = tf.clip_by_value(img, 0.0, 255.0)
    img = keras.applications.mobilenet_v2.preprocess_input(img)
    return img, label


def make_dataset(df, augment=False, shuffle=True):
    label_map = {name: i for i, name in enumerate(CLASS_NAMES)}
    paths = df["filepaths"].values
    labels = df["labels"].map(label_map).values.astype(np.int32)

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(df), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(lambda fp, lb: preprocess(fp, lb, augment), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


def build_model():
    base = keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
    base.trainable = False

    inputs = keras.Input(shape=(224, 224, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(DROPOUT_RATE)(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(DROPOUT_RATE)(x)
    outputs = layers.Dense(4, activation="softmax")(x)

    return keras.Model(inputs, outputs)


def train():
    print("=" * 50)
    print("COFFEE BEAN CLASSIFIER - TREINAMENTO")
    print("=" * 50)

    df_train, df_val, df_test = load_data()
    train_ds = make_dataset(df_train, augment=True)
    val_ds = make_dataset(df_val, augment=False, shuffle=False)
    test_ds = make_dataset(df_test, augment=False, shuffle=False)

    model = build_model()

    callbacks = [
        keras.callbacks.ModelCheckpoint(os.path.join(MODEL_DIR, "best.keras"), monitor="val_accuracy", save_best_only=True, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=7, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7),
    ]

    # Fase 1
    print("\n--- FASE 1: Head Only ---")
    model.compile(optimizer=keras.optimizers.Adam(LEARNING_RATE_PHASE1), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    history1 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_PHASE1, callbacks=callbacks, verbose=1)

    # Fase 2
    print("\n--- FASE 2: Fine-Tuning ---")
    base = model.layers[1]
    base.trainable = True
    for layer in base.layers[:UNFREEZE_FROM_LAYER]:
        layer.trainable = False

    model.compile(optimizer=keras.optimizers.Adam(LEARNING_RATE_PHASE2), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    history2 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_PHASE1 + EPOCHS_PHASE2, initial_epoch=len(history1.history["loss"]), callbacks=callbacks, verbose=1)

    model.save(os.path.join(MODEL_DIR, "final.keras"))

    # Avaliacao
    print("\n--- AVALIACAO ---")
    results = model.evaluate(test_ds, verbose=1)
    metrics = dict(zip(model.metrics_names, results))
    acc = metrics.get("accuracy", metrics.get("acc", results[1] if len(results) > 1 else 0))
    print(f"\nAcuracia no teste: {acc*100:.1f}%")

    y_true, y_pred = [], []
    for imgs, lbls in test_ds:
        preds = model.predict(imgs, verbose=0)
        y_true.extend(lbls.numpy())
        y_pred.extend(np.argmax(preds, axis=1))

    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))

    # Matriz de confusao
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("Predito")
    plt.ylabel("Real")
    plt.title(f"Matriz de Confusao (Acc: {acc*100:.1f}%)")
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()

    print(f"\nModelo salvo em: {MODEL_DIR}")
    print("Concluido!")


if __name__ == "__main__":
    train()
