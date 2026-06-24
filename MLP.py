from micrograd import Value


import random
class Neuron:

    def __init__(self , nin): # the constructor takes in number of inputs that neuron takes given by nin
        self.w = [Value(random.uniform(-1,1)) for _ in range(nin)] #then its going to define some weight which will be between -1 and 1
        self.b = Value(random.uniform(-1,1)) # and define a bias which controls the overall trigger happiness of this neuron

    def __call__(self ,x ): # when we do a operation like n(x) a neuron calling x __call__ python calls this function internally
        # w * x + b , now what we are gonna do is take all the operations of w and multiply them with x , orderwise
        act = sum((wi * xi for wi,xi in zip(self.w , x)), self.b)
        # the zip up operator takes two iterators and creates new iterator that iterates over the tuples of the corresponding entries
        # then we are going to call this on the operation wi*xi for all wi's and xi's and sum them all and add them with the bias to get a raw activation
        # which we will then need to pass through a non-linearity or squashing function so , 
        out = act.tanh()
        return out
# to get parameters of the neural net in one place a list.
# and pyTorch has a parameters on every single n module and it does what exactly we are doing here and it just returns the parameter tensors for us as the parameter scalars
    
    def parameters(self):
        return self.w + [self.b]
#now we are going to define a layer of neurons , and this layer is nothing but a set of individual neurons calculated independently ,
# and they are not connected to each other but are connected to input , all of them

class Layer:

    def __init__(self , nin , nout): # how many nerurons do we want in our layer we take it through this "nout"
        self.neurons = [Neuron(nin) for _ in range(nout)] # we intialize completely indpendent neurons with this dimensionality

    def __call__(self , x):
        outs = [n(x) for n in self.neurons] #this function just evaluates neurons independently
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        #simplified version of code written below
        return [p for neuron in self.neurons for p in neuron.parameters()]
        #params = []
        #for neuron in self.neurons:  # we want neurons of parameters and we do params.extend 
         #   ps = neuron.parameters() # these are parameters of the neurons and we want to put them on top of params
         #   params.extend
        #return params

# now we are going to define a multi-layer preceptron where each layer feeds into each other sequentially

class MLP:

    def __init__(self, nin, nouts): # same as before , we take number of inputs and this time instead of just taking number of neurons for one singhle layer , we take list of number and this list defines the sizes of all the layers we want in out MLP
        sz = [nin] + nouts # here we put them all together
        self.layers = [Layer(sz[i] , sz[i+1]) for i in range(len(nouts))] #here we iterate over consecutive pairs of these sizes and create layer objects for them

    def __call__(self , x): # and here in the call function we just call the layers defined above sequentially
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
        


        
        
            