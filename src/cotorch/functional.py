def log_softmax(x, dim):
    z = x - x.detach().max(dim, keepdim=True)
    return z - z.exp().sum(dim, keepdim=True).log()


def softmax(x, dim):
    return log_softmax(x, dim).exp()


def cross_entropy(logits, y):
    return -(log_softmax(logits, 1) * y).sum(1).mean()
