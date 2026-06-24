import torch 
# tensors are bascially n-dimensonal arrays of scalar values # .double because that's how we are going to deal with floating numbers.
x1 = torch.Tensor([2.0]).double()                           ; x1.requires_grad = True  # we need to specifically define if they need gradients or not because they are leaf nodes and pyTorch generally tends to assume they do not need to get gradients.
x2 = torch.Tensor([0.0]).double()                           ; x2.requires_grad = True
w1 = torch.Tensor([-3.0]).double()                          ; w1.requires_grad = True
w2 = torch.Tensor([1.0]).double()                           ; w2.requires_grad = True
b = torch.Tensor([6.8813735870195432]).double()             ; b.requires_grad = True

n = x1*w1 + x2*w2 + b
o = torch.tanh(n)
#these tensors like micrograd have .data and .grad attributes 
# and we need to call it with .item because it takes the tensor of one-element and just strips out that one-element and returns it.
print (o.data.item())
o.backward()

print('___')
print('x2' , x2.grad.item())
print('w2' , w2.grad.item())
print('x1' , x1.grad.item())
print('w1' , w1.grad.item())

