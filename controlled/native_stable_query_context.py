"""A fixed universal stabilizer: do not amplify small context activations.

Non-affine LayerNorm with eps=1 maps z to (z-mean(z))/sqrt(1+var(z)).
It preserves zero input and has no dataset-dependent rule or new parameter.
This is a contingency hypothesis, not evidence of an improvement.
"""
from controlled.native_query_context import NativeQueryContextClassifier

class NativeStableQueryContextClassifier(NativeQueryContextClassifier):
    variant='stable_query8'
    def __init__(self,params,relation2id):
        super().__init__(params,relation2id)
        self.node_context_projection[1].eps=1.0
        self.architecture_version='native_preserved_stable_query8_support_context_v1'
        self.context_normalization='eight_query_statistics_centered_divide_sqrt_one_plus_variance_v1'
