def softmax(x, dim):
    exps = x.exp()
    return exps / exps.sum(dim, keepdim=True)


def cross_entropy(logits, y):
    correct = (softmax(logits, 1) * y).sum(1)
    return -correct.log().mean()
