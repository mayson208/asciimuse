"""What a script works out once for each size of letters."""


class kept:
    """Put @kept above plan(k): every size is worked out once, and the window can have it done ahead of time."""

    def __init__(self, make):
        self.make, self.plans, self.__doc__ = make, {}, make.__doc__

    def __call__(self, k):
        if k not in self.plans:
            self.plans[k] = self.make(k)
        return self.plans[k]
