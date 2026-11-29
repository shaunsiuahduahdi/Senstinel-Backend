import numpy as np, tensorflow as tf, tf_keras as keras
from quantizeml.models import quantize, QuantizationParams
from cnn2snn import convert

T = 32  # samples per window

# --- load CSV, cut into windows (no pandas) ---
d = np.genfromtxt("log.csv", delimiter=",", skip_header=1)  # t, sound, light, label
sig = np.clip(d[:, 1:3] / 4, 0, 255).astype(np.uint8)       # 0-1023 ADC -> 0-255
lab = d[:, 3].astype(int)
X = np.stack([sig[i:i+T] for i in range(0, len(sig)-T, T//2)])[..., None]  # (N,32,2,1)
y = np.array([lab[i+T-1] for i in range(0, len(sig)-T, T//2)])
idx = np.random.RandomState(0).permutation(len(X))
cut = int(len(X) * 0.8)
Xtr, ytr, Xte, yte = X[idx[:cut]], y[idx[:cut]], X[idx[cut:]], y[idx[cut:]]

# --- small float model ---
model = keras.models.Sequential([
    keras.layers.Input(shape=(T, 2, 1), dtype=tf.uint8),
    keras.layers.Rescaling(1. / 255),
    keras.layers.Conv2D(16, 3, strides=2, padding="same"),
    keras.layers.BatchNormalization(), keras.layers.ReLU(),
    keras.layers.Conv2D(32, 3, padding="same"),
    keras.layers.BatchNormalization(), keras.layers.ReLU(),
    keras.layers.Flatten(), keras.layers.Dense(7),
])
model.compile(loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              optimizer=keras.optimizers.Adam(1e-3), metrics=["accuracy"])
model.fit(Xtr, ytr, epochs=30, validation_split=0.1, verbose=2)
print("float accuracy:", model.evaluate(Xte, yte, verbose=0)[1])

# --- quantize to 8-bit, convert, run on the Akida simulator ---
q = quantize(model, qparams=QuantizationParams(input_weight_bits=8, weight_bits=8, activation_bits=8),
             samples=Xtr, num_samples=min(1024, len(Xtr)), batch_size=100, epochs=2)
akida_model = convert(q)
pred = akida_model.predict(Xte).reshape(len(Xte), -1).argmax(-1)
print("akida accuracy:", (pred == yte).mean())