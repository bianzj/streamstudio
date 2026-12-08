# -*- coding: utf-8 -*-
"""土壤质地分级与水分常数（体积含水量），作物分支与 WOFOST 对照共用。"""

SOIL_TEXTURES = {
    "medium": {"SMW": 0.10, "SMFCF": 0.32, "SM0": 0.43, "CRAIRC": 0.075},
    "coarse": {"SMW": 0.04, "SMFCF": 0.19, "SM0": 0.39, "CRAIRC": 0.090},
    "medium-fine": {"SMW": 0.10, "SMFCF": 0.35, "SM0": 0.45, "CRAIRC": 0.075},
    "fine": {"SMW": 0.16, "SMFCF": 0.35, "SM0": 0.45, "CRAIRC": 0.075},
    "very-fine": {"SMW": 0.22, "SMFCF": 0.35, "SM0": 0.45, "CRAIRC": 0.075},
    "peat": {"SMW": 0.13, "SMFCF": 0.522, "SM0": 0.73, "CRAIRC": 0.100},
}
