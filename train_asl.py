"""
ASL Hand Sign Classification - MobileNetV2 (TensorFlow/Keras)
Dataset: D:/Hand sign last/Train  (165k images, 28 classes)
Goal   : Val accuracy >= 95% per class, stop early if plateau 3 epochs
Output : asl_mobilenetv2_best.keras + class_indices.json
"""

import os, json, time
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"   # suppress TF info spam

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, mixed_precision

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR   = os.getenv("ASL_TRAIN_DIR", os.path.join(BASE_DIR, "Train"))
IMG_SIZE    = 224
BATCH_SIZE  = 32          # 32 is safer for 6 GB VRAM at 224×224
EPOCHS_HEAD = 5           # train only the head first
EPOCHS_FINE = 20          # then fine-tune
LR_HEAD     = 1e-3
LR_FINE     = 1e-4
VAL_SPLIT   = 0.15
TARGET_ACC  = 0.95        # stop when val_accuracy >= this
PATIENCE    = 3           # early-stop patience (no improvement)
SAVE_PATH   = os.path.join(BASE_DIR, "asl_mobilenetv2_best.keras")
IDX_PATH    = os.path.join(BASE_DIR, "class_indices.json")

# ── Mixed precision (fp16) for speed ─────────────────────────────────────────
policy = mixed_precision.Policy("mixed_float16")
mixed_precision.set_global_policy(policy)
print(f"Mixed precision policy: {policy.name}")

# ── GPU check ─────────────────────────────────────────────────────────────────
gpus = tf.config.list_physical_devices("GPU")
print(f"GPUs available: {gpus}")
if gpus:
    tf.config.experimental.set_memory_growth(gpus[0], True)

# ── Data loading ──────────────────────────────────────────────────────────────
print(f"\nLoading dataset from: {TRAIN_DIR}")
train_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=VAL_SPLIT,
    subset="training",
    seed=42,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="categorical",
)
val_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=VAL_SPLIT,
    subset="validation",
    seed=42,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="categorical",
)

class_names = train_ds.class_names
NUM_CLASSES = len(class_names)
print(f"Classes ({NUM_CLASSES}): {class_names}")

# Save class→index mapping
class_indices = {name: i for i, name in enumerate(class_names)}
with open(IDX_PATH, "w") as f:
    json.dump(class_indices, f, indent=2)
print(f"Class indices saved → {IDX_PATH}")

# ── Augmentation & preprocessing pipeline ─────────────────────────────────────
augment = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.15),           # ±15° (~20° in radians ≈ 0.35, keep mild)
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.2),
    layers.RandomBrightness(0.2),
], name="augmentation")

preprocess = keras.applications.mobilenet_v2.preprocess_input  # scales to [-1,1]

def prepare_train(images, labels):
    images = augment(images, training=True)
    images = preprocess(images)
    return images, labels

def prepare_val(images, labels):
    images = preprocess(images)
    return images, labels

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.map(prepare_train, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
val_ds   = val_ds.map(prepare_val,   num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)

# ── Model ─────────────────────────────────────────────────────────────────────
base_model = keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet",
)
base_model.trainable = False   # freeze for head-training phase

inputs  = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x       = base_model(inputs, training=False)
x       = layers.GlobalAveragePooling2D()(x)
x       = layers.Dropout(0.3)(x)
# output in float32 even with mixed precision
outputs = layers.Dense(NUM_CLASSES, activation="softmax", dtype="float32")(x)

model = keras.Model(inputs, outputs)
model.summary(line_length=90)

# ── Callbacks ─────────────────────────────────────────────────────────────────
class StopAt95(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        acc = logs.get("val_accuracy", 0)
        if acc >= TARGET_ACC:
            print(f"\n✅ Reached val_accuracy={acc:.4f} ≥ {TARGET_ACC}. Stopping!")
            self.model.stop_training = True

ckpt = keras.callbacks.ModelCheckpoint(
    SAVE_PATH, monitor="val_accuracy", save_best_only=True,
    mode="max", verbose=1
)
early = keras.callbacks.EarlyStopping(
    monitor="val_accuracy", patience=PATIENCE,
    mode="max", restore_best_weights=True, verbose=1
)
reduce_lr = keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1
)
stop95 = StopAt95()

# ── Phase 1: Train head only ───────────────────────────────────────────────────
print("\n" + "═"*60)
print("PHASE 1 — Training classifier head (base frozen)")
print("═"*60)

model.compile(
    optimizer=keras.optimizers.Adam(LR_HEAD),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

t0 = time.time()
hist1 = model.fit(
    train_ds,
    epochs=EPOCHS_HEAD,
    validation_data=val_ds,
    callbacks=[ckpt, stop95, reduce_lr],
    verbose=1,
)
print(f"Phase 1 done in {(time.time()-t0)/60:.1f} min")

# ── Phase 2: Fine-tune last ~30 layers of base ────────────────────────────────
if not getattr(model, "stop_training", False):
    print("\n" + "═"*60)
    print("PHASE 2 — Fine-tuning last 30 layers of MobileNetV2")
    print("═"*60)

    base_model.trainable = True
    # Freeze everything except the last 30 layers
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(LR_FINE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    t1 = time.time()
    hist2 = model.fit(
        train_ds,
        epochs=EPOCHS_FINE,
        validation_data=val_ds,
        callbacks=[ckpt, early, stop95, reduce_lr],
        verbose=1,
    )
    print(f"Phase 2 done in {(time.time()-t1)/60:.1f} min")

# ── Final report ──────────────────────────────────────────────────────────────
print("\n" + "═"*60)
print("TRAINING COMPLETE")
val_loss, val_acc = model.evaluate(val_ds, verbose=0)
print(f"Final  val_loss     : {val_loss:.4f}")
print(f"Final  val_accuracy : {val_acc:.4f} ({val_acc*100:.2f}%)")
print(f"Best model saved → {SAVE_PATH}")
print(f"Class indices   → {IDX_PATH}")
print("═"*60)
