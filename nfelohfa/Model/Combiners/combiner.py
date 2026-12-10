class Combiner:
    '''
    Rewrite per-feature adj columns and hfa_adj on a games frame.

    Subclasses implement attribute(). combine() reads the raw adj
    columns off the df, calls attribute(), and writes the result back.
    '''
    name = None

    def attribute(self, adj_cols, hfa_base):
        '''
        Turn raw point adjs + hfa_base into the delivered result.

        adj_cols: dict name -> array of raw point adjs
        hfa_base: array of base HFA
        returns: (attributed_cols, hfa_adj)
          attributed_cols — dict name -> array of attributed point adjs
          hfa_adj — array of delivered HFA
        attributed_cols sum to (hfa_adj - hfa_base) on every game.
        '''
        raise NotImplementedError

    def combine(self, df, feature_keys, base_col='hfa_base'):
        '''
        Read raw {key}_adj columns from df, attribute them, write back.
        Returns a new df with attributed {key}_adj cols and hfa_adj.
        '''
        ## pull raw adjs that AdjustedHFA already wrote ##
        adj_cols = {
            k: df['{0}_adj'.format(k)]
            for k in feature_keys
        }
        attributed_cols, hfa_adj = self.attribute(adj_cols, df[base_col])
        ## apply attributed cols and delivered hfa_adj onto the frame ##
        out = df.copy()
        for k, adj in attributed_cols.items():
            out['{0}_adj'.format(k)] = adj
        out['hfa_adj'] = hfa_adj
        return out
