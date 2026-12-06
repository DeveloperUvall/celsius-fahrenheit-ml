import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import json
import os

celsius = np.array([-40, -10, 0, 8, 15, 22, 38], dtype=float)
fahrenheit = np.array([-40, 14, 32, 46, 59, 72, 100], dtype=float)

capa = tf.keras.layers.Dense(units=1, input_shape=[1])
modelo = tf.keras.Sequential([capa])

modelo.compile(
    optimizer=tf.keras.optimizers.Adam(0.1),
    loss='mean_squared_error'
)

def entrenar_modelo():
    historial = modelo.fit(celsius, fahrenheit, epochs=1000, verbose=False)
    
    with open("historial.json", "w") as archivo:
        archivo.write(str(historial.history["loss"]))

    modelo.save("modelo.keras")

    print('modelo entrenado!')

def ver_resultado():
    try:
        with open("historial.json", "r") as archivo:
            perdidas = json.load(archivo)

        plt.xlabel("# Epoca")
        plt.ylabel("Magnitud de perdida")
        plt.plot(perdidas)
        plt.show()

        print(capa.get_weights())
        
    except FileNotFoundError:
        print("Primero debes entrenar el modelo.")


def probar_modelo(value):
    if not os.path.exists("modelo.keras"):
        print("Primero entrena el modelo.")
        return

    modelo_entrenado = tf.keras.models.load_model("modelo.keras")

    resultado = modelo_entrenado.predict(
        np.array([value], dtype=float),
        verbose=0
    )

    print(f"{value}°C equivalen a {resultado[0][0]:.2f}°F")

if __name__ == "__main__":
    print("Escoge una opcion:")
    print("#1: Entrenar modelo.")
    print("#2: Ver resultados.")
    print("#3: Probar modelo.")
          
    try:
        option = int(input("Opcion: "))
        
        if option == 1:
            entrenar_modelo()
        elif option == 2:
            ver_resultado()
        elif option == 3:
            value = int(input("Celsius: "))
            probar_modelo(value)

        else:
            print("Opcion no valida")
    except ValueError:
        print("Debes introducir un numero valido.")