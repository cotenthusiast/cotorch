import cotorch as ct


class Adam:
    def __init__(self, weights, lr=0.001, eps=1e-8):
        self.weights = weights
        self.lr = lr
        self.eps = eps
        self.m = [ct.zeros(w.shape) for w in weights]
        self.v = [ct.zeros(w.shape) for w in weights]
        self.t = 1

    def step(self):
        # m = m * 0.9 + 0.1 * g
        # v = v * 0.999 + 0.001 * g**2
        #
        # ------- equivalent ----------
        # share = 0.1 / (1 - 0.9**t)
        # m = m + share * (g - m)
        # share = 0.001 / (1 - 0.999**t)
        # v = v + share * (g - v)

        for w, m, v in zip(self.weights, self.m, self.v, strict=True):
            m_share = 0.1 / (1 - 0.9**self.t)
            m -= m_share * (m - w.grad)
            v_share = 0.001 / (1 - 0.999**self.t)
            v -= v_share * (v - w.grad * w.grad)

            w -= self.lr * (m / (v.sqrt() + self.eps))

        self.t += 1

    def zero_grad(self):
        for w in self.weights:
            w.zero_grad()


class SGD:
    def __init__(self, weights, lr=0.01):
        self.weights = weights
        self.lr = lr

    def step(self):
        for w in self.weights:
            w -= self.lr * w.grad

    def zero_grad(self):

        for w in self.weights:
            w.zero_grad()
