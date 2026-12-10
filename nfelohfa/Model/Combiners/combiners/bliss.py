from ..combiner import Combiner

import numpy


class Bliss(Combiner):
    '''
    Per-sign Bliss independence (Sugeno saturation).

    Same-sign stacks diminish toward a ceiling instead of adding
    linearly. Positive stacks saturate at c_pos; negative at c_neg.
    A single active feature inside its ceiling is unchanged.

    Work happens in factor space (adj / hfa_base) and is converted
    back to point adjs before returning.
    '''
    name = 'bliss'

    def __init__(self, c_pos, c_neg):
        self.c_pos = float(c_pos)
        self.c_neg = float(c_neg)

    def attribute(self, adj_cols, hfa_base):
        keys = list(adj_cols.keys())
        base = numpy.asarray(hfa_base, dtype=float)
        if not keys:
            return {}, base.copy()
        ## convert point adjs to factors; games with base==0 get 0 ##
        mat = numpy.column_stack([
            numpy.divide(
                numpy.asarray(adj_cols[k], dtype=float), base,
                out=numpy.zeros(len(base), dtype=float),
                where=base != 0
            )
            for k in keys
        ])
        ## accumulate attributed factors across both sign branches ##
        credited = numpy.zeros_like(mat, dtype=float)
        for sign, ceiling in ((1.0, self.c_pos), (-1.0, self.c_neg)):
            ## keep only this sign's contributions as positive magnitudes ##
            mag = numpy.maximum(mat * sign, 0.0)
            ## unit saturations in [0, 1], then Bliss product ##
            ## F = C * (1 - prod(1 - min(|c_i|/C, 1))) ##
            u = numpy.minimum(mag / ceiling, 1.0)
            branch = ceiling * (1.0 - numpy.prod(1.0 - u, axis=1))
            ## attribute branch total back proportionally within the sign ##
            total = mag.sum(axis=1)
            scale = numpy.divide(
                branch, total,
                out=numpy.zeros_like(branch),
                where=total > 1e-12
            )
            credited = credited + (sign * mag * scale[:, None])
        ## convert attributed factors back to point adjs ##
        attributed = {
            k: credited[:, i] * base
            for i, k in enumerate(keys)
        }
        ## hfa_adj = base * (1 + F_eff) ##
        hfa_adj = base * (1.0 + credited.sum(axis=1))
        return attributed, hfa_adj
