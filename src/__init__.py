"""
ArXiv Word Cloud Evolution
==========================

A system for analyzing and visualizing the evolution of research terminology
in Computer Vision (cs.CV) and Robotics (cs.RO) papers from ArXiv.

Modules:
    - data_collection: ArXiv API fetching, citation data, sampling
    - preprocessing: Text cleaning, tokenization, n-gram extraction
    - analysis: TF-IDF, burst detection, entropy, composite scoring
    - visualization: Word cloud generation, JSON export
    - utils: Logging, caching, time window management
"""

__version__ = "1.0.0"
__author__ = "Owen"
