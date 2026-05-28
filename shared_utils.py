# -------------------------------------------------
# IMPORTS
# -------------------------------------------------

from enum import Enum

# -------------------------------------------------
# ENUMS
# -------------------------------------------------

class TestDimensionality(Enum):
    One = 1
    Multi = 2
    Bin = 3


class OnedimensionalTest(Enum):
    KS = 1
    AD = 2


class MultidimensionalTest(Enum):
    MMD = 0
    FR = 1
    Energy = 2
    C2ST_NN = 3
    AutoML = 4
    FastKCI = 5
    LSDD = 6
    D3 = 7
    KNN = 8
    SmoothKNN = 9
    KFN = 10
    halfKFN = 11
    KFN_ours_5 = 12
    KFN_ours_10 = 13
    KFN_ours_20 = 14
    # KFN = 7
    # halfKNN = 8

def MultidimensionalTest_name(name):
    if name == "halfKFN":
        name = "Half-KFN with permutation"
    elif name == "KFN_ours_5":
        name = "Half-KFN with bootstrap (M=5)"
    elif name == "KFN_ours_10":
        name = "Half-KFN with bootstrap (M=10)"
    elif name == "KFN_ours_20":
        name = "Half-KFN with bootstrap (M=20)"
    elif name == "C2ST_NN":
        name = "C2ST-NN"
    else:
        name = name
    return name
        # MMD = "MMD"
        # FR = "FR"
        # Energy = "Energy"
        # KNN = "KNN"
        # SmoothKNN = "SmoothKNN"
        # halfKFN = "Half-KFN with permutation"
        #
        # KFN = 8
        # KFN_ours = "Half-KFN with bootstrap"
        # halfKNN = 7


def MultidimensionalTest_name_ours(name):
    if name == "halfKFN":
        name = "Ours$^1$"
    elif name == "KFN_ours_5":
        name = "Ours$^2$"
    elif name == "KFN_ours_10":
        name = "Ours$^3$"
    elif name == "KFN_ours_20":
        name = "Ours$^4$"
    elif name == "C2ST_NN":
        name = "C2ST-NN"
    else:
        name = name
    return name
        # MMD = "MMD"
        # FR = "FR"
        # Energy = "Energy"
        # KNN = "KNN"
        # SmoothKNN = "SmoothKNN"
        # halfKFN = "Half-KFN with permutation"
        #
        # KFN = 8
        # KFN_ours = "Half-KFN with bootstrap"
        # halfKNN = 7

class DimensionalityReduction(Enum):
    NoRed = 0
    PCA = 1
    SRP = 2
    UAE = 3
    TAE = 4
    BBSDs = 5
    BBSDh = 6
    Classif = 7
    simulation = 8
