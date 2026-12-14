"""Reuse the frozen official domain-local utilities without changing their math.

NormUpsample projects in_ch -> out_ch, concatenates its own out_ch-wide skip,
then projects 2*out_ch -> out_ch. Separate HV and I instances use separate widths.
The reference utilities are provided by the bundled HVI-CIDNet net package.
"""
from net.transformer_utils import LayerNorm, NormDownsample, NormUpsample
from net.LCA import IEL

__all__ = ['LayerNorm', 'NormDownsample', 'NormUpsample', 'IEL']
