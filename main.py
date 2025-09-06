import numpy as np
import random
import matplotlib as plt
import seaborn as sns
from sklearn.datasets import load_iris
from activation import ActivationFuncitons
from back import BackwardPropagation
from forward import ForwardPropagation
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

def upload_dataset():
    data = [] # Arreglo donde se va a guardar una lista para dividir datos
    iris = load_iris()
    X = iris.data.tolist()
    y = iris.target.tolist()

    for i in range(len(X[:100])): # Se limita a 100 porque Iris tiene 3 clases y al usar la sigmoide sale sezgado
        data.append((X[i], y[i]))

    return data

def split_data(data, sample_train, sample_test):
    random.shuffle(data) # Mezcla los datos
    train_size = int(len(data) * sample_train)
    train_data = data[:train_size] # Va del inicio hasta el índice del train_size

    validation_size = int(len(data) * (sample_test + sample_train)) # ebería tener solo 20 xd
    validation_data = data[train_size:validation_size]

    test_data = data[validation_size:] 

    X_train = np.array([d[0] for d in train_data]) # Datos dependientes para entrenamiento
    y_train = [d[1] for d in train_data] # Datos independientes para entrenamiento
    y_train = np.array(y_train).reshape(-1, 1) # Se cambia la dimensión para evitar errores
    X_val = np.array([d[0] for d in validation_data]) # Datos dependientes para prueba
    y_val = [d[1] for d in validation_data] # Datos independientes para prueba
    y_val = np.array(y_val).reshape(-1, 1)
    X_test = np.array([d[0] for d in test_data]) # Datos dependientes de validación
    y_test = [d[1] for d in test_data] # Datos independientes de validación
    y_test = np.array(y_test).reshape(-1, 1)

    return X_train, y_train, X_test, y_test, X_val, y_val

def mse_loss(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def accuracy(y_true, y_pred):
    preds = (y_pred > 0.5).astype(int)
    return np.mean(preds == y_true)

def training(x, y, activation, forward, backward, epochs, learning_rate):
    errors = []
    accur = []
    for epoch in range(epochs):
        output = forward.start(x, backward, activation)
        backward.update(x, y, forward, learning_rate, activation)

        error = mse_loss(y, output)
        accu = accuracy(y, output)
        errors.append(error)
        accur.append(accu)

        if epoch % 100 == 0:
            print(f"Época {epoch}, Error: {error:4f}, Accuracy: {accu:4f}")
    
    return errors, accur

def plot_confusion(y_true, y_pred, title="Matriz de Confusión"):
    # Convertir predicciones a 0/1 usando umbral 0.5
    preds = (y_pred > 0.5).astype(int)
    
    # Calcular matriz de confusión
    cm = confusion_matrix(y_true, preds)
    
    # Graficar con seaborn
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(title)
    plt.xlabel("Predicción")
    plt.ylabel("Clase real")
    plt.show()

def main():
    print("\n Realizado por: YAEL OCTAVIO PÉREZ MÉNDEZ A01799842\n")
    
    sample_train = 0.7 # Variable que controla el tamaño del dataset de entrenamiento
    sample_test = 0.2 # Variable que controla el tamaño del dataset de prueba

    data = upload_dataset()
    X_train, y_train, X_test, y_test, X_val, y_val = split_data(data, sample_train, sample_test)

    # Meter ruido a los datos para evitar el overfiting
    mask1 = np.random.binomial(1, 0.9, X_train.shape)
    mask2 = np.random.binomial(1, 0.9, X_val.shape)
    mask3 = np.random.binomial(1, 0.9, X_test.shape) 
    X_train_noisy = X_train * mask1
    X_val_noisy = X_val * mask2
    X_test_noisy = X_test * mask3

    # Inicializamos los objetos de cada clase
    activation = ActivationFuncitons()
    forward = ForwardPropagation()
    backward = BackwardPropagation(input_size= 4, hidden_size= 6, output_size=1)

    # Definición de entrenamiento con epocas
    epochs = 400
    learning_rate = 0.0005

    print("\nEntrenamiento dataset de entrenamiento:")
    error_train, accuracy_train = training(x=X_train_noisy, y=y_train, activation=activation, forward=forward, backward=backward, epochs=epochs, learning_rate=learning_rate)

    # Graficar Error entrenamiento
    plt.figure(figsize=(12,5))

    # Subplot 1: Error
    plt.subplot(1,2,1)
    plt.plot(error_train, label="Error (MSE)", color="red")
    plt.title("Evolución del Error durante el Entrenamiento")
    plt.xlabel("Épocas")
    plt.ylabel("Error")
    plt.legend()
    plt.grid(True)

    # Subplot 2: Accuracy
    plt.subplot(1,2,2)
    plt.plot(accuracy_train, label="Accuracy", color="blue")
    plt.title("Evolución de la Accuracy durante el Entrenamiento")
    plt.xlabel("Épocas")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    # Mostrar las gráficas
    plt.tight_layout()
    plt.show()

    print("\nEntrenamiento dataset de validación:")
    error_val, accuracy_val = training(x=X_val_noisy, y=y_val, activation=activation, forward=forward, backward=backward, epochs=epochs, learning_rate=learning_rate)

    # Graficar Error valiación
    plt.figure(figsize=(12,5))

    # Subplot 3: Error valdación
    plt.subplot(1,2,1)
    plt.plot(error_val, label="Error (MSE)", color="red")
    plt.title("Evolución del Error durante la validación")
    plt.xlabel("Épocas")
    plt.ylabel("Error")
    plt.legend()
    plt.grid(True)

    # Subplot 4: Accuracy validación
    plt.subplot(1,2,2)
    plt.plot(accuracy_val, label="Accuracy", color="blue")
    plt.title("Evolución de la Accuracy durante la validación")
    plt.xlabel("Épocas")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    # Mostrar las gráficas
    plt.tight_layout()
    plt.show()
    
    print("\nEntrenamiento dataset con test:")
    error_test, accuracy_test = training(x=X_test_noisy, y=y_test, activation=activation, forward=forward, backward=backward, epochs=epochs, learning_rate=learning_rate)

    # Graficar Error test
    plt.figure(figsize=(12,5))

    # Subplot 5: Error test
    plt.subplot(1,2,1)
    plt.plot(error_test, label="Error (MSE)", color="red")
    plt.title("Evolución del Error durante el test")
    plt.xlabel("Épocas")
    plt.ylabel("Error")
    plt.legend()
    plt.grid(True)

    # Subplot 6: Accuracy test
    plt.subplot(1,2,2)
    plt.plot(accuracy_test, label="Accuracy", color="blue")
    plt.title("Evolución de la Accuracy durante el test")
    plt.xlabel("Épocas")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    # Mostrar las gráficas
    plt.tight_layout()
    plt.show()

    # Salida final de entrenamiento
    y_train_pred = forward.start(X_train_noisy, backward, activation)
    y_val_pred = forward.start(X_val_noisy, backward, activation)
    y_test_pred = forward.start(X_test_noisy, backward, activation)

    # Graficar matrices de confusión
    plot_confusion(y_train, y_train_pred, "Train")
    plot_confusion(y_val, y_val_pred, "Validación")
    plot_confusion(y_test, y_test_pred, "Testing")

    # Gráficas conjuntas
    # Error
    plt.subplot(1, 2, 1)
    plt.plot(list(range(len(error_train))), error_train, label="Train Error", color="blue")
    plt.plot(list(range(len(error_val))), error_val, label="Val Error", color="green")
    plt.plot(list(range(len(error_test))), error_test, label="Test Error", color="red")
    plt.xlabel("Épocas")
    plt.ylabel("Error")
    plt.title("Evolución del Error")
    plt.legend()
    plt.grid(True)

    # Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(list(range(len(accuracy_train))), accuracy_train, label="Train Accuracy", color="blue")
    plt.plot(list(range(len(accuracy_val))), accuracy_val, label="Val Accuracy", color="green")
    plt.plot(list(range(len(accuracy_test))), accuracy_test, label="Test Accuracy", color="red")
    plt.xlabel("Épocas")
    plt.ylabel("Accuracy")
    plt.title("Evolución del Accuracy")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

main()