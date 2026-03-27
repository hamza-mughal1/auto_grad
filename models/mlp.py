import random
from engine.auto_grad_engine import GradScalar
from visualizers.trace_visualizer import print_network, print_trace


class Neuron:
    def __init__(self, nin, activation="relu"):
        self.w = [GradScalar(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = GradScalar(random.uniform(-1, 1))
        self.activation = activation

    def __call__(self, x):
        out = sum((wi * xi for wi, xi in zip(self.w, x))) + self.b
        if self.activation == "relu":
            out = out.relu()
        elif self.activation == "sigmoid":
            out = out.sigmoid()
        elif self.activation == "tanh":
            out = out.tanh()
        elif self.activation == "linear":
            out = out
        else:
            raise ValueError(f"Activation function {self.activation} not supported")

        return out

    def parameters(self):
        return self.w + [self.b]

    def __repr__(self):
        return f"Neuron(w={self.w}, b={self.b})"    

    def __str__(self):
        return f"Neuron(w={self.w}, b={self.b})"


class Layer:
    def __init__(self, nin, nout, activation="relu"):
        self.neurons = [Neuron(nin, activation) for _ in range(nout)]

    def __call__(self, x):
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out

    def parameters(self):
        return [p for neuron in self.neurons for p in neuron.parameters()]

    def __repr__(self):
        return f"Layer(neurons={self.neurons})"

    def __str__(self):
        return f"Layer(neurons={self.neurons})"

class MLP:
    def __init__(self, nin, nh, nout, activation=[]):
        sz = [nin] + nh + [nout]
        self.layers = [Layer(sz[i], sz[i+1], activation[i]) for i in range(len(sz)-1)]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def __repr__(self):
        return f"MLP(layers={self.layers})"

    def __str__(self):
        return f"MLP(layers={self.layers})"

    def MSE(self, y_hat, y):
        return ((y_hat - y) ** 2)/2

    def cross_entropy(self, y_hat, y):
        eps = 1e-12
        te = GradScalar(eps)
        one = GradScalar(1.0)
        return -y * (y_hat + te).log() - (1 - y) * (one - y_hat + te).log()

    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0

    def train(self, x, y, epochs=100, learning_rate=0.1, loss_function="MSE"):
        for epoch in range(epochs):
            accumulated_loss = 0
            for i in range(len(x)):
                x_i = x[i]
                y_i = y[i]
                y_hat_i = self(x_i)
                self.zero_grad()
                if loss_function == "MSE":
                    loss = self.MSE(y_hat_i, y_i)
                elif loss_function == "cross_entropy":
                    loss = self.cross_entropy(y_hat_i, y_i)
                else:
                    raise ValueError(f"Loss function {loss_function} not supported")
                accumulated_loss += loss.data
                loss.backward()
                for p in self.parameters():
                    p.data -= learning_rate * p.grad

            print(f"Epoch {epoch} loss: {accumulated_loss / len(x)}")

        print_trace(loss)


    def predict(self, x):
        return [round(self(x_i).data, 0) for x_i in x]