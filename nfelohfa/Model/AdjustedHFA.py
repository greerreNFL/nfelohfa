import numpy

from .Features import FEATURES
from .Combiners import build_combiner


class AdjustedHFA:
    '''
    Class for applying features that adjust BaseHFA.
    Training lives on Optimizer.

    Each feature writes a raw {feature}_adj column. The Combiner
    then rewrites those columns and hfa_adj on the df.
    '''
    def __init__(self, games, features, combine):
        self.games = games.copy()
        self.features = features
        self.combiner = build_combiner(combine)

    def apply_features(self, df=None, features=None, round_output=False):
        '''
        Applies features to the base hfa value.
        Rounding is for saved estimates only. The optimizer must see
        unrounded values so SLSQP finite differences are non-zero.
        '''
        ## if no features are passed, use the ones passed on init
        ## this is done so other features can be passed
        ## to the func with teh optimizer
        if features is None:
            features=self.features
        if df is None:
            df=self.games
        df = df.copy()
        ## write raw point adj for every feature ##
        for k, v in features.items():
            feat = FEATURES[k](weight=v)
            df['{0}_adj'.format(k)] = feat.apply(df['hfa_base'], df[k])
        ## Combiner attributes cols and writes hfa_adj onto the df ##
        df = self.combiner.combine(df, list(features.keys()))
        ## if the field is neutral, remove the base, leaving only the adjs, which we
        ## hypothesize to still be relevant ##
        df['hfa_adj'] = numpy.where(
            df['location'] == 'Neutral',
            df['hfa_adj'] - df['hfa_base'],
            df['hfa_adj']
        )
        ## then also zero out the base for clarity ##
        df['hfa_base'] = numpy.where(
            df['location'] == 'Neutral',
            0,
            df['hfa_base']
        )
        if round_output:
            for k in features:
                df['{0}_adj'.format(k)] = df['{0}_adj'.format(k)].round(3)
            df['hfa_adj'] = df['hfa_adj'].round(3)
        ## return ##
        return df
