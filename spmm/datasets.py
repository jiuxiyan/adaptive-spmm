"""Controlled inputs. Calibration and test families have different generators."""
import numpy as np
from scipy import sparse as sp
from .cpu_backend import canonical


def random_rows(lengths,n,seed):
    rng=np.random.default_rng(seed)
    p=np.r_[0,np.cumsum(lengths)]
    a=rng.standard_normal(p[-1]).astype('f')
    j=rng.integers(n,size=p[-1])
    return canonical(sp.csr_matrix((a,j,p),shape=(len(lengths),n)))


def calibration():
    # Random columns, an artificial long-row distribution, dense group coupling.
    yield 'cal_random', random_rows(np.full(6144,22),6144,71)
    lengths=np.full(6200,4)
    lengths[::80]=1100
    lengths[1::80]=0
    yield 'cal_hubs', random_rows(lengths,6200,72)
    base=random_rows(np.full(1536,8),1536,73)
    yield 'cal_clumps', canonical(sp.kron(base,np.random.default_rng(74).standard_normal((4,4)),format='csr'))
    yield 'cal_tiny', random_rows(np.full(360,7),360,75)


def grid(side):
    # Finite difference operator with upwind advection and Dirichlet boundary.
    J=sp.eye(side,format='csr')
    L=sp.diags([-1.4,2.4,-1],[-1,0,1],shape=(side,side))
    D=sp.diags([-1,2,-1],[-1,0,1],shape=(side,side))
    return canonical(sp.kron(J,L,format='csr')+sp.kron(D,J,format='csr'))


def elastic(side):
    # Four coupled unknowns per site, non-symmetric stencil including diagonals.
    T=sp.diags([1,1,1],[-1,0,1],shape=(side,side))
    G=sp.kron(T,T,format='csr')
    H=np.array([[1,.21,-.07,.11],[.18,1,.19,.13],[.1,.17,1,-.09],[.05,-.04,.22,1]])
    return canonical(sp.kron(10*sp.eye(side*side)-G,H,format='csr'))


def tests(public=True):
    yield 'upwind',grid(106)
    yield 'coupled4',elastic(56)
    # A power-law graph with both local and long edges, including empty rows.
    rng=np.random.default_rng(125)
    n=12000
    lengths=np.minimum(2400,rng.zipf(1.63,n))
    lengths[::10]=0
    yield 'zipf', random_rows(lengths,n,225)
    if public:
        from . import public_data
        for name in PUBLIC:
            yield name,canonical(public_data.load(name))


PUBLIC=['bcsstk17','bcsstk14','sherman3','sherman5','1138_bus','bar','local_dg','cora','ca-GrQc','illc1850','carex20']
