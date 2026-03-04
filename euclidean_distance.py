# -*- coding: utf-8 -*-
"""
Created on Fri Feb  6 11:56:14 2026

@author: Poornima
"""

from scipy.spatial.distance import euclidean, cityblock

p1 = [2,3]
p2 = [5,7]

print("Euclidean:", euclidean(p1, p2))
print("Manhattan:", cityblock(p1, p2))