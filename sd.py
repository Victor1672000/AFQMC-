import numpy as np
import jw
from itertools import combinations

class SlaterState:
    """
    Slater determinant state.
    """

    def __init__(self, slater_matrix: np.array): #initialise
        self.No = slater_matrix.shape[0] #number
        self.Ne = slater_matrix.shape[1]
        self.Mat = slater_matrix #array

    @classmethod
    def from_list(cls, num_orbitals, occ_list):
        '''Construct a Slater determinant state from fock state occupation list'''
        slater_matrix = np.zeros([num_orbitals,len(occ_list)])
        for i in range(len(occ_list)):
            slater_matrix[occ_list[i],i] = 1

        return cls(slater_matrix)

    def __repr__(self):
        return f"SlaterState:\n{self.Mat}"

    def project(self, projected_orbitals:list):
        # for i in projected_orbitals:
        self.Mat[projected_orbitals,:] = 0 #project into subspace
        return
    
    def to_fci(self):
        """
        Given an (n_e x n_o) Slater-determinant matrix sd_mat, 
        return a dict mapping each occupation tuple -> its CI weight.
        """
        weights = {}
        state_vec = np.zeros(2**self.No)
        occs = combinations(range(self.No), self.Ne)
        for occ in occs:
            submat = self.Mat[occ,:]          # pick columns for this occupation
            weights[occ] = np.linalg.det(submat)
            state_vec = state_vec + weights[occ]*jw.fock_state(self.No,occ)
            
        return state_vec

def apply_oper(oper, slater_state): #apply operator on SD
    newMat = oper @ slater_state.Mat
    return SlaterState(newMat)

def num_oper(num_orb, i): #numbering operator
    li = np.zeros((num_orb,num_orb))
    li[i,i] = 1
    return li
