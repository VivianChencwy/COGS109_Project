"""
Constants for AVO (Active Visual Oddball) dataset specifically
"""

#######################
# Event Constants for AVO Dataset
#######################

# Response event codes to remove for AVO dataset
RESPONSE_EVENTS_AVO = [6, 7, 201, 202]  # MNE-mapped: [6, 7], Original: [201, 202]

# Oddball event codes for AVO dataset (these are the correct codes for ds005863)
ODDBALL_EVENTS_AVO = [11, 22, 33, 44, 55]  # Original oddball event codes for AVO dataset

# Event mapping
EVENT_MAPPING = {0: "standard", 1: "oddball"}

#######################
# Data Processing Constants
#######################

# Normalization epsilon for numerical stability
NORMALIZATION_EPSILON = 1e-7

