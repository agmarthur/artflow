"""Rede convolucional no estilo TensorFlow/Keras."""
import artflow as af
from artflow import keras
from artflow.keras import layers

x, y, xt, yt = af.data.mnist(treino=3000, teste=1000)
x, xt = x[..., None].astype("float32") / 255, xt[..., None].astype("float32") / 255

af.manual_seed(0)
modelo = keras.Sequential([
    layers.Conv2D(16, 3, activation="relu", input_shape=(28, 28, 1)),
    layers.MaxPooling2D(2),
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(2),
    layers.Flatten(),
    layers.Dense(10, activation="softmax"),
])
modelo.summary()
modelo.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"], precision="int8")
modelo.fit(x, y, batch_size=64, epochs=2, validation_data=(xt, yt))
