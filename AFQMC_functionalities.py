import numpy as np
from numpy.linalg import eigvals
import h5py
from scipy.linalg import qr
from scipy.sparse.linalg import expm_multiply
from scipy.linalg import expm
from scipy.sparse.linalg import eigs
import itertools
import matplotlib.pyplot as plt
from scipy.sparse import diags
from sd import * 
from jw import *
from scipy.sparse import csc_matrix
from scipy.sparse import identity
from scipy.sparse import kron
import timeit
import tracemalloc


def import_Hamiltonian(path_to_hamiltonian,path_to_isometry):
    with h5py.File(path_to_hamiltonian, "r") as f:
    # List all groups
        print("Keys:", list(f.keys()))
        V_nuc=f['enuc']*np.eye(2)
        V_e=np.asarray(f['eri'])
        kin_e=np.asarray(f['hkin'])
        kin_nuc=np.asarray(f['hnuc'])
        state= np.asarray(f['phi']) #real space representation of two orbitals on a grid 
    f.close()
    U = np.asarray(np.load(path_to_isometry))
    return V_nuc, V_e, kin_e, kin_nuc, U



def eri_diag(Isometry, eri,kin_e,kin_nuc,tol=1e-13):
    U = Isometry
    no,m = U.shape #shape 2x3
    rcond = tol
    MV = eri.reshape(no*no,no*no) #reshape of eri 4x4
    B = np.einsum('ix,jx->ijx', U, U) #isometry 2x2x3 U_ijx
    MB = B.reshape(no**2,m) #4x3
    Binv = np.linalg.pinv(MB,rcond=rcond) #inverse of B 3x4
    W = Binv@MV@conjmat(Binv) #diagonal eri 3x3
    T = Binv@(kin_e.flatten()) #kinetic terms 
    P = Binv@(kin_nuc.flatten()) 
    errV = np.linalg.norm(MB @ W @ conjmat(MB) - MV)/np.linalg.norm(MV)
    print("Error eri=",errV)
    return W,T,P

def qmc_exact_spin(dim,kin_e,kin_nuc,V_e,occ_list,dtau):  
    kin=kin_e+kin_nuc 
    Hamiltonian= ham(dim, kin, V_e)
    psi =fock_state(2*dim,occ_list) 
    psi_evolved = expm_multiply( - dtau * Hamiltonian, psi)
    return psi_evolved

def afqmc_kinetic(h,dtau):
    kin= csc_matrix(h)
    kinetic_evolution= expm(- 0.5* dtau* kin)
    return kinetic_evolution


def Prop_V(W, dtau):
    W_ = W.copy()
    W_[np.diag_indices_from(W_)] = 0
    row_sums = W_.sum(axis=1)/2
    prop_V=np.exp(-dtau * row_sums)
    return prop_V

def HS_transform(W,dim,dtau,fields=None):
    gamma = np.arccosh(np.exp(dtau*0.5*W))
    N=[num_oper(dim,i) for i in range(dim)]
    pairs = np.triu_indices(dim, k=1) # only alpha < beta
    pairs = np.column_stack((pairs))
    V_ab= Prop_V(W, dtau)
    propagators = []
    if fields==None:
        fields= len(pairs)
    
    for assignment in itertools.product([1, -1], repeat=fields): #equivalent to nested for loop (x,y) for x in A for y in B
        prop = np.eye(dim)
        for (alpha, beta), x in zip(pairs, assignment):
            prop =  expm(x*gamma[alpha][beta] * (N[alpha]-N[beta])) @prop 
        propagators.append(V_ab*prop)
    return propagators


def AFQMC_spinless(psi_trial_spinless, U, dtau, propagators,h):    
    propagated_states=[]
    for prop in propagators:
        prop_trans= afqmc_kinetic(h,dtau) @ U  @ prop  @ conjmat(U) @ afqmc_kinetic(h,dtau)
        state= apply_oper(prop_trans, psi_trial_spinless).to_fci()/len(propagators)
        propagated_states.append(state)
    return sum(propagated_states)


def eval_error(psi_exact,psi_afqmc):
    err= np.linalg.norm(psi_exact-psi_afqmc)
    print(err)
    return err


def HS_transform_spin(dim,W,dtau,fields=None):
    dim_spin=2*dim
    gamma= np.arccosh(np.exp(dtau*0.5*W))
    W_spin = np.kron(np.ones((2,2)), W)
    gamma_spin = np.kron(np.ones((2,2)),gamma)
    dim_new=np.shape(W_spin)[0]
    N=[csc_matrix(num_oper(dim_new,i)) for i in range(dim_new)]
    pairs = np.triu_indices(dim_new, k=1) # only alpha < beta
    pairs = np.column_stack((pairs))
    V_ab= Prop_V(W_spin, dtau)
    T= identity(dim_new, format='csc')
    propagators = []
    if fields==None:
        fields= len(pairs)
    for assignment in itertools.product([1, -1], repeat=fields): 
        prop = 0
        for (alpha, beta), x in zip(pairs, assignment):
            T= x*gamma_spin[alpha][beta] * (N[alpha]-N[beta])
            prop =  expm_multiply(T ,prop) 
        propagators.append(V_ab * np.diag(prop))

    return propagators

def HS_transform_spin_2(dim,W,dtau,fields=None):
    dim_spin=2*dim
    W_spin = np.kron(np.ones((2,2)), W)
    dim_new=np.shape(W_spin)[0]
    gamma= np.arccosh(np.exp(dtau*0.5*W))
    gamma_spin = np.kron(np.ones((2,2)),gamma)
    N=[np.diag(num_oper(dim_new,i)) for i in range(dim_new)]
    pairs = np.triu_indices(dim_new, k=1) # only alpha < beta
    pairs = np.column_stack((pairs))
    V_ab= Prop_V(W_spin, dtau)
    propagators = []
    if fields==None:
        fields= len(pairs)
    for assignment in itertools.product([1, -1], repeat=fields): 
        prop = identity(dim_new, format='csc')
        T=0
        for (alpha, beta), x in zip(pairs, assignment):
            T += x*gamma_spin[alpha][beta] * (N[alpha]-N[beta]) #compute exponent as a sum 
        prop =  np.exp(T) 
        propagators.append(V_ab * prop) #the propagators are saved as vectors
    return propagators


def AFQMC_spin(psi_trial_spin, U, dtau, propagators,h):    
    U_spin = np.kron(np.eye(2), U)
    kin_spin = kron(identity(2, format='csc'), afqmc_kinetic(h,dtau))
    propagated_states=[]
    for prop in propagators:
        prop_trans= kin_spin @ U_spin  @ prop  @ conjmat(U_spin) @ kin_spin
        state= apply_oper(prop_trans, psi_trial_spin).to_fci()/len(propagators)
        propagated_states.append(state)
    return sum(propagated_states)

def AFQMC_spin_2(psi_trial_spin, U, dtau, propagators,h):    
    U_spin = np.kron(np.eye(2), U)
    kin_spin = kron(identity(2, format='csc'), afqmc_kinetic(h,dtau))
    propagated_states=[]
    buffer=0
    for prop in propagators:
        buffer= apply_oper(kin_spin, psi_trial_spin)
        buffer= apply_oper(conjmat(U_spin), buffer)
        buffer= apply_oper(np.diag(prop), buffer)
        buffer= apply_oper(U_spin , buffer)
        buffer= apply_oper(kin_spin , buffer)
        state=  buffer.to_fci()/len(propagators)
        propagated_states.append(state)
    return sum(propagated_states)


def trotter_error(time_range,dim,kin_e,kin_nuc,eri,occ_list,U,psi_trial_spin,tol=1e-13 ):
    error_list=[]
    psi_exact=0
    psi_afqmc=0
    h= kin_e+kin_nuc
    W= eri_diag(U, tol,eri,kin_e,kin_nuc)
    for dtau in time_range:
        propagators=HS_transform_spin(dim,W,dtau) 
        psi_exact=qmc_exact_spin(dim,kin_e,kin_nuc,eri,occ_list,dtau)
        psi_afqmc=AFQMC_spin(psi_trial_spin, U, dtau, propagators,h) 
        err=eval_error(psi_exact, psi_afqmc)
        error_list.append(err)
    return error_list




#Testing implementation using H2 molecule
V_nuc, V_e, kin_e, kin_nuc, U=import_Hamiltonian("C:/Users/Victor Chen/Documents/Unizeug/Fopra MPQ/AFQMC/H_2 data/H2_hamiltonian.hdf5","C:/Users/Victor Chen/Documents/Unizeug/Fopra MPQ/AFQMC/H_2 data/H2_isometry.npy")
W,T,P= eri_diag(U, V_e,kin_e,kin_nuc)
dtau=0.1
dim=2
psi_exact= qmc_exact_spin(dim,kin_e,kin_nuc,V_e,[0,2],dtau)
#comparison between the two implementations
prop_1=HS_transform_spin(dim,W,dtau,fields=4)
prop_2=HS_transform_spin_2(dim,W,dtau)

psi_trial_spin= SlaterState.from_list(4,[0,2])
psi_afqmc_1=AFQMC_spin(psi_trial_spin, U, dtau, prop_1,kin_e+kin_nuc)
psi_afqmc_2=AFQMC_spin_2(psi_trial_spin, U, dtau, prop_2,kin_e+kin_nuc)

print(psi_afqmc_2)

print("Error implementation 1:",eval_error(psi_exact,psi_afqmc_1))
print("Error implementation 2:",eval_error(psi_exact,psi_afqmc_2))
#confirmation that the trotter error is quadratic
error_list=[]
time_range=np.arange(0.01, 0.1, 0.01)
print(time_range)
for dtau in time_range:
    psi_exact= qmc_exact_spin(dim,kin_e,kin_nuc,V_e,[0,2],dtau)
    prop_2=HS_transform_spin_2(dim,W,dtau)
    psi_afqmc= AFQMC_spin_2(psi_trial_spin, U, dtau, prop_2,kin_e+kin_nuc)
    error=eval_error(psi_exact,psi_afqmc)
    error_list.append(error)

plt.plot(time_range,error_list)
plt.show()

plt.plot(time_range,error_list)
plt.xscale("log")
plt.yscale("log")
plt.show()


#comparison of speed
time1 = timeit.timeit(lambda: HS_transform_spin(dim,W,dtau,fields=3), number=100)
print("Execution time 1:", time1, "seconds")

time2 = timeit.timeit(lambda: HS_transform_spin_2(dim,W,dtau,fields=3), number=100)
print("Execution time 2:", time2, "seconds")


#comparing memory usage

tracemalloc.start()
prop_1=HS_transform_spin(dim,W,dtau,fields=4)
psi_afqmc_1=AFQMC_spin(psi_trial_spin, U, dtau, prop_1,kin_e+kin_nuc)
current, peak = tracemalloc.get_traced_memory()
print(f"Current memory usage: {current / 10**6:.2f} MB")
print(f"Peak memory usage: {peak / 10**6:.2f} MB")
tracemalloc.stop()



tracemalloc.start()
prop_2=HS_transform_spin_2(dim,W,dtau,fields=4)
psi_afqmc_2=AFQMC_spin_2(psi_trial_spin, U, dtau, prop_2,kin_e+kin_nuc)
current, peak = tracemalloc.get_traced_memory()
print(f"Current memory usage: {current / 10**6:.2f} MB")
print(f"Peak memory usage: {peak / 10**6:.2f} MB")
tracemalloc.stop()


