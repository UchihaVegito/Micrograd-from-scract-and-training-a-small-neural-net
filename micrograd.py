import math

class Value:
    def __init__(self,data, _children=(), _op='', label=''):  #is a costructor , intializes the object , self here means "this particular object" and data is the value we pass
        self.data = data      # then self.data = data stores the value in the object and we can then use this object with .data.
        self.grad = 0.0 #zero here because it means basically no effect.
        self._backward = lambda: None  #this is just codifiying or automating the backward pass , which stores how do we chain outputs gradient to i puts gradient.
        self._prev = set(_children)
        self._op = _op
        self.label = label
    def __repr__(self):
        return f"Value(data={self.data})"  # basically fixes how the value is returned when the "Value function" is called , without this it would
                                        # returned as a "memory address" , but by using this it would be returned as Value(data=' ')

    def __add__ (self , other):# self here refers to a and other refers to b , always define functions like these with double underscore
        other = other if isinstance(other , Value) else Value(other)  #with this we can now operations like a+1 if we define a = Value(2.0)
        out = Value(self.data + other.data, (self ,other), '+')

        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        out._backward = _backward
        
        return out
    def __neg__(self): # -self
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __mul__(self, other):
        other = other if isinstance (other , Value) else Value(other)  # if other is not a value  then just wrap it in a value
        out = Value(self.data * other.data, (self, other), '*')

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward 
        
        return out
    #when we use '+' operator it calls a.__add__ internally
    # _op shows what created these values and children in the constructor shows which values were created.


    def __rmul__(self, other): # other * self 
        return self * other

    def __radd__(self, other):   # other + self
        return self + other

    def tanh(self):
        x = self.data
        t = (math.exp(2*x) - 1)/(math.exp(2*x) + 1)
        out = Value(t, (self, ), 'tanh')

        def _backward():
            self.grad += (1 - t**2) * out.grad
        out._backward = _backward
            
        return out

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        out = Value(self.data**other, (self, ) , f'**{other}')

        def _backward():
            self.grad += other* self.data**(other - 1) * out.grad
        out._backward = _backward

        return out

    def exp(self):
        x = self.data
        out = Value(math.exp(x) , (self, ), 'exp')

        def _backward():
            self.grad = out.data * out.grad
        out._backward = _backward

        return out

    def __truediv__(self, other): #self / other
        return self * other**-1

    def backward(self):
        
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        #reversed because we are going to go backwards from right to left
        self.grad += 1.0 # base case here
        for node in reversed(topo):
            node._backward()


