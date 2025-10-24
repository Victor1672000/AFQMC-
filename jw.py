import numpy as np
import scipy.sparse as sp
#initialise matrices
ID = sp.csr_matrix([[1.,0],[0.,1]]) #identity
SZ = sp.csr_matrix([[1.,0],[0.,-1]]) #pauli matrix
AN = sp.csr_matrix([[0.,1],[0.,0.]]) #annihilator
CR = sp.csr_matrix([[0.,0],[1.,0.]]) #creator
NU = sp.csr_matrix([[0.,0],[0.,1.]]) 

#jordan wigner transformations
def conjmat(M): #conjugates a matrix
    return np.conjugate(M.T)

def Sj(L,j,S,jw): #L and j are number, S is a matrix and jw is a boolean
    full = S
    for i in range(L-j-1):
        full = sp.kron(ID,full) #kronecker product between identity and matrix S
    if jw:
        for i in range(j):
            full = sp.kron(full,SZ)
    else:
        for i in range(j):
            full = sp.kron(full,ID)        
    return full

def fock_state(no, occ_list): #creation of Fockstates which are not necessarily SD
    occ = 0 #occupation number
    
    for i in occ_list:
        occ = occ + (1 << i)
    state_vec = np.zeros(2**no)
    state_vec[occ] = 1 #has dimension 2^no
    return state_vec

def ham_nospin( no, hcore, eri ): #hamiltonian no spin
    nq = no 

    a=[] #list of annihilators
    adag=[] #list of a dagger
    for i in range(nq):
        a.append(Sj(nq,i,AN,True))
        adag.append(Sj(nq,i,CR,True)) #appending second quantisation operators

    ham = sp.dok_matrix((2**nq,2**nq)) #initialise hamiltonian matrix

    V = eri #electron repulsion integral
    T = hcore #one body hamiltonian

    for i in range(no): #one body term
        for j in range(no):
            ham += T[i,j] * adag[i] @ a[j]

    for i in range(no):
        for j in range(no):
            for k in range(no):
                for l in range(no):
                    ham +=  V[i,j,k,l] / 2 * adag[i] @ adag[k] @ a[l] @ a[j]  #two body term
    
    return ham

def ham_nospin_hubbard( no, hcore, nn ): #hubbard model hamiltonian with no spin
    nq = no #no= number orbitals, nq=number qubits

    a=[]
    adag=[]
    for i in range(nq):
        a.append(Sj(nq,i,AN,True))
        adag.append(Sj(nq,i,CR,True))

    ham = sp.dok_matrix((2**nq,2**nq))

    V = nn
    T = hcore

    for i in range(no):
        for j in range(no):
            ham += T[i,j] * adag[i] @ a[j]

    for i in range(no):
        for j in range(no):
            ham +=  V[i,j] * adag[i] @ a[i] @ adag[j] @ a[j]  #sum only runs over nearest neighbour coulom interactions are only considered for same site elements
    
    return ham


def ham_nospin_diag_fast( no, T, M, U, W ): #diagonal hamiltonian
    nq = no #number of qubits and orbitals
    a=[]
    for i in range(nq):
        a.append(Sj(nq,i,AN,True))

    ham = sp.dok_matrix((2**nq,2**nq),np.complex128)
    for i in range(no):
        for j in range(no):
            ham += T[i,j] * conjmat(a[i]) @ a[j]

    anew = [sp.dok_matrix((2**nq,2**nq),np.complex128)]*M #transformed operator
    for alpha in range(M):
        for i in range(no):
            anew[alpha] += U[i,alpha] * a[i] #unitary transformation

    for alpha in range(M):
        for beta in range(M):
            ham += W[alpha,beta]/2 * conjmat(anew[alpha])  @ conjmat(anew[beta]) @ anew[beta] @ anew[alpha] #hamiltonian in new basis
            
    return ham

def ham_nospin_diag( no, T, M, U, W ):
    nq = M #number of qubits is M
    a=[]
    for i in range(nq):
        a.append(Sj(nq,i,AN,True))

    ham = sp.dok_matrix((2**nq,2**nq),np.complex128)
    for i in range(no):
        for j in range(no):
            ham += T[i,j] * conjmat(a[i]) @ a[j]

    # anew = [sp.dok_matrix((2**nq,2**nq),np.complex128)]*M*2
    # for alpha in range(M):
    #     for i in range(nq):
    #         anew[alpha] += U[i,alpha] * a[i]

    # for alpha in range(M):
    #     for beta in range(M):
    #         ham += W[alpha,beta]/2 * conjmat(anew[alpha])  @ conjmat(anew[beta]) @ anew[beta] @ anew[alpha]

    nopnew = [sp.dok_matrix((2**nq,2**nq),np.complex128)]*M*2
    for alpha in range(M):
        a1 = sp.dok_matrix((2**nq,2**nq),np.complex128)
        for i in range(nq):
            a1 += U[i,alpha] * a[i]
        nopnew[alpha] = conjmat(a1)@a1

    for alpha in range(M):
        for beta in range(M):
            if beta != alpha:
                ham += W[alpha,beta]/2 * nopnew[alpha] @ nopnew[beta]

    return ham

def ham( no, T, V ):
    nq = no * 2 # number of qubits, spin considered

    a=[]
    for i in range(nq):
        a.append(Sj(nq,i,AN,True))

    ham = sp.dok_matrix((2**nq,2**nq))
    for i in range(no): #for both spins
        for j in range(no):
            ham += T[i,j] * conjmat(a[i]) @ a[j]
            ham += T[i,j] * conjmat(a[i+no]) @ a[j+no]

    for i in range(no): #for two different spins
        for j in range(no):
            for k in range(no):
                for l in range(no):
                    ham +=  V[i,j,k,l] / 2 * conjmat(a[i])  @ conjmat(a[k]) @ a[l] @ a[j]
                    ham +=  V[i,j,k,l] / 2 * conjmat(a[i])  @ conjmat(a[k+no]) @ a[l+no] @ a[j]
                    ham +=  V[i,j,k,l] / 2 * conjmat(a[i+no])  @ conjmat(a[k]) @ a[l] @ a[j+no]
                    ham +=  V[i,j,k,l] / 2 * conjmat(a[i+no])  @ conjmat(a[k+no]) @ a[l+no] @ a[j+no]

    return ham

def ham_diag( no, T, M, U, W ): #diagonal form with spin
    hnq = M
    nq = hnq * 2 # number of qubits, spin considered
    a=[]
    for i in range(nq):
        a.append(Sj(nq,i,AN,True))

    ham = sp.dok_matrix((2**nq,2**nq),np.complex128)
    for i in range(no):
        for j in range(no):
            ham += T[i,j] * conjmat(a[i]) @ a[j]
            ham += T[i,j] * conjmat(a[i+hnq]) @ a[j+hnq]

    # anew = [sp.dok_matrix((2**nq,2**nq),np.complex128)]*M*2
    # for alpha in range(M):
    #     for i in range(hnq):
    #         anew[alpha] += U[i,alpha] * a[i]
    #         anew[alpha+M] += U[i,alpha] * a[i+hnq]

    # for alpha in range(M):
    #     for beta in range(M):
    #         ham += W[alpha,beta]/2 * conjmat(anew[alpha])  @ conjmat(anew[beta]) @ anew[beta] @ anew[alpha]
    #         ham += W[alpha,beta]/2 * conjmat(anew[alpha])  @ conjmat(anew[beta+M]) @ anew[beta+M] @ anew[alpha]
    #         ham += W[alpha,beta]/2 * conjmat(anew[alpha+M])  @ conjmat(anew[beta]) @ anew[beta] @ anew[alpha+M]
    #         ham += W[alpha,beta]/2 * conjmat(anew[alpha+M])  @ conjmat(anew[beta+M]) @ anew[beta+M] @ anew[alpha+M]


    nopnew = [sp.dok_matrix((2**nq,2**nq),np.complex128)]*M*2
    for alpha in range(M):
        a1 = sp.dok_matrix((2**nq,2**nq),np.complex128)
        a2 = sp.dok_matrix((2**nq,2**nq),np.complex128)
        for i in range(hnq):
            a1 += U[i,alpha] * a[i] #unitary transform
            a2 += U[i,alpha] * a[i+hnq]
        nopnew[alpha] = conjmat(a1)@a1
        nopnew[alpha+M] = conjmat(a2)@a2

    for alpha in range(M):
        for beta in range(M):
            ham += W[alpha,beta]/2 * nopnew[alpha] @ nopnew[beta+M]
            ham += W[alpha,beta]/2 * nopnew[alpha+M] @ nopnew[beta]
            if beta != alpha:
                ham += W[alpha,beta]/2 * nopnew[alpha] @ nopnew[beta]
                ham += W[alpha,beta]/2 * nopnew[alpha+M] @ nopnew[beta+M]

    return ham

def ham_diag_fast( no, T, M, U, W ):
    hnq = no
    nq = hnq * 2 # number of qubits, spin considered
    a=[]
    for i in range(nq):
        a.append(Sj(nq,i,AN,True))

    ham = sp.dok_matrix((2**nq,2**nq),np.complex128)
    for i in range(no):
        for j in range(no):
            ham += T[i,j] * conjmat(a[i]) @ a[j]
            ham += T[i,j] * conjmat(a[i+hnq]) @ a[j+hnq]

    anew = [sp.dok_matrix((2**nq,2**nq),np.complex128)]*M*2
    for alpha in range(M):
        for i in range(no):
            anew[alpha] += U[i,alpha] * a[i]
            anew[alpha+M] += U[i,alpha] * a[i+no]

    for alpha in range(M):
        for beta in range(M):
            ham += W[alpha,beta]/2 * conjmat(anew[alpha])  @ conjmat(anew[beta]) @ anew[beta] @ anew[alpha]
            ham += W[alpha,beta]/2 * conjmat(anew[alpha])  @ conjmat(anew[beta+M]) @ anew[beta+M] @ anew[alpha]
            ham += W[alpha,beta]/2 * conjmat(anew[alpha+M])  @ conjmat(anew[beta]) @ anew[beta] @ anew[alpha+M]
            ham += W[alpha,beta]/2 * conjmat(anew[alpha+M])  @ conjmat(anew[beta+M]) @ anew[beta+M] @ anew[alpha+M]

    return ham

def HilbertSpace_updown(M,no):
    hil_sp_up = np.arange(2**no) 
    hil_sp_down = np.arange(2**no) * 2**M
    hil_sp = np.add.outer(hil_sp_down,hil_sp_up) #outer sum of two matrices 
    return (hil_sp.flatten()) #1D array


def sector(nq,N_particle): #hilbert space sector
    index_list = []
    for index in range(2**nq):
        if bin(index).count('1')  == N_particle: #compares bitstring to particle numbers
            index_list.append(index)

    return index_list


# def jw_ham1( no, hcore, eri ):
#     nq = no * 2 # number of qubits, spin considered

#     a=[]
#     adag=[]
#     for i in range(nq):
#         a.append(Sj(nq,i,AN,True))
#         adag.append(Sj(nq,i,CR,True))

#     ham = sp.dok_matrix((2**nq,2**nq))

#     V = eri
#     T = hcore - np.einsum("ijjk -> ik", V) /2

#     for i in range(no):
#         for j in range(no):
#             ham += T[i,j] * adag[i] @ a[j]
#             ham += T[i,j] * adag[no+i] @ a[no+j]

#     for i in range(no):
#         for j in range(no):
#             for k in range(no):
#                 for l in range(no):
#                     ham +=  V[i,j,k,l] / 2 * adag[i] @ a[j]  @ adag[l] @ a[k]  
#                     ham +=  V[i,j,k,l] / 2 * adag[i] @ a[j]  @ adag[no+l] @ a[no+k]  
#                     ham +=  V[i,j,k,l] / 2 * adag[no+i] @ a[no+j]  @ adag[l] @ a[k]  
#                     ham +=  V[i,j,k,l] / 2 * adag[no+i] @ a[no+j]  @ adag[no+l] @ a[no+k]
    
#     return ham

