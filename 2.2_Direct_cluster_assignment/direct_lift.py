import numpy as np

def direct_lift(source_labels,target_labels,F,G):
    """Copy standard coarse dual potentials to original cluster members."""
    return F[source_labels],G[target_labels]
