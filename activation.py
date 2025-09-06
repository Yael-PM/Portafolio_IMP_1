import numpy as np

class ActivationFuncitons():
    def sigmoid(self, x): 
        return 1 / (1 + np.exp(-x))
    
    def sigmoid_derivate(self, x):
        return x * (1 - x)