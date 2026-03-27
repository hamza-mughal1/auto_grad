from __future__ import annotations
import math


class GradScalar():
    def __init__(self, data, _children=(), _op="", _label="") -> None:
        self.data = data
        self._children = set(_children)
        self._op = _op
        self._label = _label
        self.grad = 0.0
        self._backward = lambda: None

    def __repr__(self) -> str:
        return(f"Value(data={self.data}, children={self._children}, op={self._op}, label={self._label}, grad={self.grad})")

    def __str__(self) -> str:
        return(f"Value(data={self.data}, children={self._children}, op={self._op}, label={self._label}, grad={self.grad})")

    def __add__(self, other: "GradScalar" | int | float) -> "GradScalar":
        if isinstance(other, (int, float)):
            other = GradScalar(other, _label=f"other_{other}")

        out = GradScalar(self.data + other.data, (self, other), _op="+")

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        out._label = f"{self._label} + {other._label}"
        return out

    def __mul__(self, other: "GradScalar" | int | float) -> "GradScalar":
        if isinstance(other, (int, float)):
            other = GradScalar(other, _label=f"other_{other}")

        out = GradScalar(self.data * other.data, (self, other), _op="*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        out._label = f"{self._label} * {other._label}"
        return out

    def __pow__(self, other: "GradScalar" | int | float) -> "GradScalar":
        if not isinstance(other, (int, float)):
            raise ValueError("other must be an int or float")

        out = GradScalar(self.data**other, (self,), f'**{other}')

        def _backward():
            self.grad += (other * self.data**(other-1)) * out.grad

        out._label = f"{self._label} ** {other}"
        out._backward = _backward

        return out

    def relu(self) -> "GradScalar":
        out = GradScalar(max(0, self.data), (self,), _op="relu")
        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        out._label = f"relu({self._label})"
        return out

    def sigmoid(self) -> "GradScalar":
        out = GradScalar(1 / (1 + math.exp(-self.data)), (self,), _op="sigmoid")

        def _backward():
            self.grad += (out.data * (1 - out.data)) * out.grad

        out._backward = _backward
        out._label = f"sigmoid({self._label})"
        return out

    def tanh(self) -> "GradScalar":
        out = GradScalar(math.tanh(self.data), (self,), _op="tanh")

        def _backward():
            self.grad += (1 - out.data**2) * out.grad

        out._backward = _backward
        out._label = f"tanh({self._label})"
        return out

    def log(self) -> "GradScalar":
        out = GradScalar(math.log(self.data), (self,), _op="log")
        
        def _backward():
            self.grad += 1 / self.data * out.grad

        out._backward = _backward
        out._label = f"log({self._label})"
        return out

    def __neg__(self) -> "GradScalar":
        return self * -1

    def __sub__(self, other: "GradScalar" | int | float) -> "GradScalar":
        return self + (-other)

    def __radd__(self, other: "GradScalar" | int | float) -> "GradScalar":
        return self + other

    def __rmul__(self, other: "GradScalar" | int | float) -> "GradScalar":
        return self * other

    def __rsub__(self, other: "GradScalar" | int | float) -> "GradScalar":
        return other + (-self)

    def __truediv__(self, other: "GradScalar" | int | float) -> "GradScalar": 
        return self * other**-1

    def __rtruediv__(self, other: "GradScalar" | int | float) -> "GradScalar": 
        return other * self**-1

    def backward(self):
        topo = []
        
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        self.grad = 1
        for v in reversed(topo):
            v._backward()