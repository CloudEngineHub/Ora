"""The stations' named joint poses, one definition for the sim and the real stations (playground Home / Zero Joint).

Canonical q14: (6 arm joints + gripper) x 2, left then right, radians; gripper 0 = open."""

import numpy as np

# Home (one click): where a run starts. A sim reset puts the arms here; the real station ramps to it.
HOME_Q = np.array([-0.20656902, 0.47283894, 0.99431604, -0.7043946, -0.30842298, -0.32864118, 0.0,
                   0.20160982, 0.39005876, 1.1182956, -0.8726253, 0.13332571, 0.42629892, 0.0])
# Zero Joint (double click): every joint at 0, the parked pose.
ZERO_Q = np.zeros(14)
