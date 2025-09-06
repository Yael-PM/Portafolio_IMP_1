import numpy as np

class ForwardPropagation():
    def __init__(self):
        self.hidden = None
        self.output = None

    def start(self, X, backP, activation_function):
        z1 = np.dot(X, backP.W1) + backP.b1
        self.hidden = activation_function.sigmoid(z1)
        
        z2 = np.dot(self.hidden, backP.W2) + backP.b2
        self.output = activation_function.sigmoid(z2)

        return self.output