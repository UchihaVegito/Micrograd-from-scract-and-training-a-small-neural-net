# Micrograd from scratch

1. Built a micrograd from scratch and built a Multi-Layer Perceptron and trained the neural net , following the work of Andrej Karpathy's work and "Neural-networ : Zero to Hero" series on youtube.

2. The core technical ideas of this are:
The engine works by first running a forward pass that computes a value at every node from the input data and weights, then a backward pass that walks the graph in reverse topological order to compute each node's gradient via the chain rule.

3. MLP built on top of the engine, with configurable layer sizes, trained on a small 4-example toy dataset using gradient descent.

4. These gradients indicate how much each parameter contributed to the final output, which we use to nudge the parameters in the direction that reduces the loss , which is done by updating the parameters on a set learning rate and step size.


## Files
- `micrograd.py` — contains the Value class
- `MLP.py` — contains Neurons/MLP/Layers definitions 
- `training.py` — contains the training loop and update function
- `training_data.py` — example dataset
- `verify_with_pytorch.py` — contains the PyTorch version of the automatic micrograd
- `visulization.py` — to visualize the neural net as a graph


## Run
\`\`\`
python3 training.py
\`\`\`