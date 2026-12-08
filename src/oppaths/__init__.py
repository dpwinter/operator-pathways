"""oppaths: mechanistic interpretability of quantum models through operator pathways.

Reference implementation of the framework of "Mechanistic Interpretability of Quantum Models through Operator
Pathways": Pauli-space Heisenberg generators, harmonic feature extraction, feature-conditioned costates, generator-
resolved operator currents and exact first-entry / backward-loop-erased operator pathways.
"""
from .costate import FeatureDynamics, TimeGrid, costate, propagate
from .features import HarmonicProjector, real_sph_harm, response, sample_dataset
from .models import SpinRingModel, load_model
from .pathways import (class_pathway_value, class_pathways, combine_mirror, first_entry, generator_split,
                       joint_first_entry_final_class, operator_pathways, refine_class_pathway, resolve_generators)
from .pauli import PauliBasis, restricted

__version__ = "1.0.0"

__all__ = ["PauliBasis", "restricted", "HarmonicProjector", "real_sph_harm", "response", "sample_dataset",
           "SpinRingModel", "load_model", "FeatureDynamics", "TimeGrid", "costate", "propagate", "first_entry",
           "operator_pathways", "class_pathways", "generator_split", "resolve_generators", "combine_mirror",
           "class_pathway_value", "refine_class_pathway", "joint_first_entry_final_class"]
