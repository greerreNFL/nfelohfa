from .combiners.bliss import Bliss
from .combiners.multiply import Multiply

COMBINERS = {
    'multiply': Multiply,
    'bliss': Bliss,
}


def build_combiner(combine):
    '''
    Build a Combiner from {"mode", "args?"}.
    '''
    kwargs = combine['args'] if 'args' in combine else {}
    return COMBINERS[combine['mode']](**kwargs)
