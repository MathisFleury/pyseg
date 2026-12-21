"""San Francisco, Apple's typeface, for the logo and the overview (macOS only).

SFNS.ttf is a variable font and matplotlib draws only its default instance, so
cut a static one per weight with fontTools.
"""
import os
import tempfile

from matplotlib.font_manager import FontProperties


def sf(weight=400):
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont
    path = os.path.join(tempfile.gettempdir(), f"pyseg_sf_static_{weight}.ttf")
    if not os.path.exists(path):
        font = TTFont("/System/Library/Fonts/SFNS.ttf")
        axes = {a.axisTag: a.defaultValue for a in font["fvar"].axes}   # pin every axis
        instantiateVariableFont(font, {**axes, "wght": weight}).save(path)
    return FontProperties(fname=path)
