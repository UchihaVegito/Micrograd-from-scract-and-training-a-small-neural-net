from MLP import Neuron , Layer , MLP

from training_data import xs,ys

n = MLP(3,[4 , 4 , 1])

# this cell is our forward pass 
# this for loop is to basically implement a training loop for a neural net so we don't have to do manual iterations

for k in range (20): # the value inside the range is the number steps for which we are training this neural net 
    # we will be taking a bunch of steps
    # we do forward pass and evaluate the loos
    ypred = [n(x) for x in xs] #using the neural net on these inputs
    #outcome of the neural net
    loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred)) # we are going to pair up ground truth with predicitons and this zip iterates over tuples of them and for each ygt and yout we are going to subtract them and square them
    

    # then we do backward 
    for p in n.parameters():
        p.grad = 0.0 
        # zero the grad before updating , because we know that the grad accumulates over time , so before we update we should be zeroing our grad , why?what will happen if i don't?
        #Because your backward() uses +=, and that += doesn't know the difference between "two paths in the same backward pass" and "two separate training steps." It just adds into whatever is already sitting in p.grad.   
    loss.backward()

    # then we do update which is gradeint descent
    for p in n.parameters():
        p.data += -0.05 * p.grad #here is the numerical value or the scalar value is the learnin rate 
        

    #now we should be able to train this , and print the current step (k) , the current loss , and 
    print (k , loss.data)
    
print("final predictions:", [round(n(x).data, 3) for x in xs])
print("targets:", ys)

    