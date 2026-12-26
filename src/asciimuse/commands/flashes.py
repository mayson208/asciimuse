"""Does a piece flash too fast? The usual rule for screens: no more than three flashes in a second, where a flash is a quarter of the
picture that gets clearly brighter and darker again, or the other way round."""
import numpy as np

STEP, AREA, MOST = .1, .25, 3                                 # how much brighter, over how much of the picture, how often in a second


class Flashes:
    """Give it the pictures one by one, each as brightness from 0 to 1."""

    def __init__(self, rate):
        self.rate, self.edge, self.way, self.turned = rate, None, None, []

    def see(self, a):
        a = np.asarray(a, float) ** 2.2                       # as much light as the screen gives
        if self.edge is None:
            self.edge, self.way = a.copy(), np.zeros(a.shape, int)
        dark = np.minimum(a, self.edge) < .8
        up, down = ((d >= STEP) & dark & (self.way != w) for d, w in ((a - self.edge, 1), (self.edge - a, -1)))
        self.turned.append((up.mean(), down.mean()))
        self.way = np.where(up, 1, np.where(down, -1, self.way))
        self.edge = np.where(up | down, a, np.where(self.way == 1, np.maximum(self.edge, a), np.where(self.way == -1, np.minimum(self.edge, a), self.edge)))

    def worst(self):
        """The most flashes in any one second, and when that second begins."""
        turned, wide = np.array(self.turned), max(round(self.rate * .1), 1)
        times = []
        for way in turned.T:
            much = np.convolve(way, np.ones(wide))[:len(way)]                    # what turned within a tenth of a second belongs together
            i = -wide * 2
            for j in np.flatnonzero(much >= AREA):
                if j - i > 1:
                    times.append(j / self.rate)
                i = j
        times.sort()
        return max(((sum(s <= t < s + 1 for t in times) / 2, s) for s in times), default=(0, 0.0))
