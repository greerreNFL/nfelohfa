from ..combiner import Combiner

import numpy


class Multiply(Combiner):
    '''
    Linear sum: hfa_adj = hfa_base + sum(raw adjs).
    Attributed cols are the raw cols unchanged.
    '''
    name = 'multiply'

    def attribute(self, adj_cols, hfa_base):
        ## delivered total is base plus every raw feature adj ##
        total = numpy.asarray(hfa_base, dtype=float).copy()
        for adj in adj_cols.values():
            total = total + numpy.asarray(adj, dtype=float)
        return dict(adj_cols), total
