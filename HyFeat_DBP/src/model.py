"""Proposed HyFeat-DBP deep neural network architecture."""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

def build_hyfeat_dnn(input_dim=400, hidden_units=(156, 128, 64, 32, 16, 8),
                     dropout_rate=0.40, l2_strength=0.001,
                     learning_rate=0.001):
    model = keras.Sequential(name="HyFeat-DBP-DNN")
    model.add(layers.Input(shape=(input_dim,), name="pca_feature_input"))
    for index, units in enumerate(hidden_units):
        model.add(layers.Dense(
            units,
            activation="relu",
            kernel_initializer="he_uniform",
            kernel_regularizer=regularizers.l2(l2_strength),
            name=f"dense_{index+1}_{units}",
        ))
        if index == 0:
            model.add(layers.Dropout(dropout_rate, name="dropout_after_first_dense"))
    model.add(layers.Dense(1, activation="sigmoid", name="dbp_probability"))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc"),
        ],
    )
    return model
