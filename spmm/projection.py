"""Equation (3.12) with U=AV, multiple RHS, explicit true-residual checks.

The solution-space correction is V(AV)^+ A applied to the error. In residual
space W W^+ is orthogonal. These two projectors need not coincide.
"""
import numpy as np
import scipy.linalg as la
from scipy.sparse.linalg import spilu
from .experiment import clock, ms
from .policy import prepare


def _least_squares(xp,W,R):
    # Pseudoinverse cutoff relative to the FP32 operation. Never form W.T @ W.
    if xp is np:
        return la.lstsq(W,R,cond=1e-7,lapack_driver='gelsy',check_finite=True)[:3:2]
    Y,_,rank,_=xp.linalg.lstsq(W,R,rcond=1e-7)
    return Y,int(rank)


def _product(xp,L,H):
    if xp is np:
        return np.dot(L,H)
    return L @ H


def correction(xp,X,R,V,W):
    """W must be the already computed A@V. No repeated multiply or inverse."""
    W=W.astype(xp.float64,copy=False)
    V=V.astype(xp.float64,copy=False)
    Y,rank=_least_squares(xp,W,R)
    return X+_product(xp,V,Y),R-_product(xp,W,Y),rank


def projection_step(A,F,X0,V,backend,method='adaptive'):
    """Direct version for any user-supplied subspace, including q != rhs."""
    from .cpu_backend import canonical
    a=canonical(A)
    X0=np.asarray(X0,dtype='d')
    F=np.asarray(F,dtype='d')
    V=backend.array(V)
    if X0.ndim!=2 or V.ndim!=2 or V.shape[0]!=a.shape[1] or V.shape[1]<1 or X0.shape[0]!=a.shape[1] or F.shape!=(a.shape[0],X0.shape[1]):
        raise ValueError('inconsistent A,F,X0,V')
    R=F-a.astype('d')@X0
    choice,apply=prepare(backend,a,V.shape[1],method,1)
    W=apply(V)
    X,Rnew,rank=correction(backend.xp,backend.xp.asarray(X0),backend.xp.asarray(R),V,W)
    return backend.host(X),backend.host(Rnew),int(rank),choice


def _col_norm(xp,M):
    if xp is np:
        return np.sqrt(np.einsum('ij,ij->j',M,M))
    return xp.linalg.norm(M,axis=0)


def _setup_pc(A,kind,backend,ilu_params):
    xp=backend.xp
    if kind=='jacobi':
        d=A.diagonal().astype(np.float64)
        if np.any(d==0):
            raise ValueError('Jacobi requires nonzero diagonal')
        inv=xp.asarray((1./d)[:,None])
        return lambda r:inv*r
    if kind=='ilu':
        # SuperLU ILU is on the host even in CUDA mode. Transfers are timed.
        ilu=spilu(A.tocsc(),drop_tol=ilu_params[0],fill_factor=ilu_params[1])
        return lambda r:xp.asarray(ilu.solve(backend.host(r)),order='C')
    if kind=='identity':
        return lambda r:r
    raise ValueError(kind)


def solve(A,F,backend,method='adaptive',preconditioner='jacobi',tol=1e-5,maxiter=160,
          reuse_hint=16,refresh=12,trace=False,ilu_params=(1.e-9,20.)):
    """Repeated minimum-residual block projection. All columns share one subspace.

    A is immutable, canonical FP32 CSR. F is a host matrix; X0=0. Use the same
    preconditioner and tolerance for all backends. True residuals use FP64 host
    CSR at restart/termination, also in CUDA mode. Total includes these checks.
    """
    if (A.shape[0]!=A.shape[1] or F.ndim!=2 or F.shape[0]!=A.shape[0] or
            F.shape[1]<1 or tol<=0 or maxiter<1 or refresh<1 or not np.isfinite(F).all()):
        raise ValueError('invalid system or stopping rule')
    backend.sync()
    start=clock()
    xp=backend.xp
    s=F.shape[1]
    A64=A.astype(np.float64)
    F=np.ascontiguousarray(F,dtype='d')
    pc=_setup_pc(A64,preconditioner,backend,ilu_params)
    R=xp.asarray(F)
    X=xp.zeros_like(R)
    denom=_col_norm(np,F)
    denom[denom==0]=1.
    scale=xp.asarray(denom)
    backend.sync()
    t=clock()
    choice,apply=prepare(backend,A,s,method,reuse_hint)
    backend.sync()
    prep=ms(t)
    av=0.; checks=0.; calls=0; steps=0; hist=[]
    min_rank=s
    errors=_col_norm(np,F)/denom
    x_host=np.zeros_like(F)
    if errors.max()>tol:
        for step in range(1,maxiter+1):
            V=backend.array(pc(R))
            backend.sync()
            tick=clock()
            W=apply(V)
            backend.sync()
            av+=ms(tick)
            calls+=1
            X,R,rank=correction(xp,X,R,V,W)
            steps=step
            min_rank=min(min_rank,int(rank))
            estimate=float(xp.max(_col_norm(xp,R)/scale))
            if not np.isfinite(estimate):
                raise ArithmeticError('non-finite residual')
            measure=step%refresh==0 or estimate<=tol or step==maxiter or rank==0
            if measure:
                tick=clock()
                x_host=backend.host(X)
                true=F-A64@x_host
                errors=_col_norm(np,true)/denom
                if not np.isfinite(errors).all():
                    raise ArithmeticError('non-finite true residual')
                R=xp.asarray(true)
                backend.sync()
                checks+=ms(tick)
            if trace:
                hist.append([step,estimate,float(errors.max()) if measure else None])
            if measure and (errors.max()<=tol or rank==0):
                break
    backend.sync()
    total=ms(start)
    return x_host,dict(chosen=choice,calls=calls,steps=steps,rank_min=min_rank,
                       prepare_ms=prep,av_ms=av,verify_ms=checks,total_ms=total,
                       residual=float(errors.max()),residuals=errors.tolist(),
                       ok=bool(errors.max()<=tol),history=hist)
