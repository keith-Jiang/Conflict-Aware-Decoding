"""Decoding methods used in the main experiments."""

from .base import DecodingMethod
from .greedy import GreedyDecoding
from .greedy_no_ctx import GreedyNoCtxDecoding
from .cad import CADDecoding
from .adacad import AdaCADDecoding
from .coiecd import COIECDDecoding
from .cocoa import CoCoADecoding
from .simple_interp import SimpleInterpDecoding
from .grd import GRDDecoding
from .emd import EMDDecoding

METHODS = {cls.name: cls for cls in (
    GreedyNoCtxDecoding, GreedyDecoding, CADDecoding, AdaCADDecoding,
    COIECDDecoding, CoCoADecoding, SimpleInterpDecoding, GRDDecoding, EMDDecoding,
)}
