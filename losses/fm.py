import torch

def interpolant(x_0, x_1, t):
    t = t.view(-1, 1, 1, 1)
    return t * (x_1 - x_0) + x_0
 
def dot_interpolant_t(x_0, x_1, t): 
    return x_1 - x_0

def flow_matching_loss(loss_func, velocitynet, x_0, x_1, y, t, hook=None):
    '''
    Inputs:
        velocitynet: velocity network
        x_1: samples from the true data distribution
        prior_to_posterior: whether the latent distribution is the prior or not
        hook: a function that takes the loss and labels as inputs

    Outputs:
        loss: the loss for training the velocity network

    '''
    x_t = interpolant(x_0, x_1, t)
    target = dot_interpolant_t(x_0, x_1, t)
    pred = velocitynet(torch.cat((x_t, y), dim=1), t)
    # target = target.view(target.shape[0], -1)
    # pred = pred.view(pred.shape[0], -1)
    #loss = 1 / 2. * ((pred - target) ** 2).sum(dim=-1) ** 2
    loss = loss_func(pred, target)

    if hook is not None:
        hook(loss, None)

    return loss  #.mean(dim=0)