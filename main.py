import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import json
import os

celsius = np.array([-40, -10, 0, 8, 15, 22, 38], dtype=float)
fahrenheit = np.array([-40, 14, 32, 46, 59, 72, 100], dtype=float)

layer = tf.keras.layers.Dense(units=1, input_shape=[1])
model = tf.keras.Sequential([layer])

model.compile(
    optimizer=tf.keras.optimizers.Adam(0.1),
    loss='mean_squared_error'
)

def train_model():
    history = model.fit(celsius, fahrenheit, epochs=1000, verbose=False)

    with open("training_history.json", "w") as file:
        file.write(str(history.history["loss"]))

    model.save("model.keras")

    print('Model trained!')

def view_results():
    try:
        with open("training_history.json", "r") as file:
            losses = json.load(file)

        plt.xlabel("# Epoch")
        plt.ylabel("Loss")
        plt.plot(losses)
        plt.show()

        print(layer.get_weights())

    except FileNotFoundError:
        print("You must train the model first.")


def test_model(value):
    if not os.path.exists("model.keras"):
        print("You must train the model first.")
        return

    trained_model = tf.keras.models.load_model("model.keras")

    result = trained_model.predict(
        np.array([value], dtype=float),
        verbose=0
    )

    print(f"{value}°C is equivalent to {result[0][0]:.2f}°F")

if __name__ == "__main__":
    print("Choose an option:")
    print("#1: Train model.")
    print("#2: View results.")
    print("#3: Test model.")

    try:
        option = int(input("Option: "))

        if option == 1:
            train_model()
        elif option == 2:
            view_results()
        elif option == 3:
            value = int(input("Celsius: "))
            test_model(value)

        else:
            print("Invalid option")
    except ValueError:
        print("You must enter a valid number.")