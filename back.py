import numpy as np
from activation import ActivationFuncitons

class BackwardPropagation():
    def __init__(self, input_size, hidden_size, output_size):
        self.W1 = np.random.randn(input_size, hidden_size)
        self.W2 = np.random.randn(hidden_size, output_size)
        self.b1 = np.zeros((1, hidden_size))
        self.b2 = np.zeros((1, output_size))

    def update(self, X, y, forwardP, learning_rate, activation):
        # Error en salida
        error_output = y - forwardP.output # Calculamos cuanto se equivocó la red
        output_change = error_output * activation.sigmoid_derivate(forwardP.output) # Calculamos la sensibilidad del error

        # Error en capa oculta
        error_hidden = np.dot(output_change, self.W2.T)
        delta_hidden = error_hidden * activation.sigmoid_derivate(forwardP.hidden)

        # Gradientes
        dW1 = np.dot(X.T, delta_hidden)
        dW2 = np.dot(forwardP.hidden.T, output_change)
        db1 = np.sum(delta_hidden, axis=0, keepdims=True)
        db2 = np.sum(output_change, axis=0, keepdims=True)

        # Actualizar los pesos
        self.W1 += learning_rate * dW1
        self.W2 += learning_rate * dW2
        self.b1 += learning_rate * db1
        self.b2 += learning_rate * db2