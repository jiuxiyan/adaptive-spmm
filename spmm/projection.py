"""Equation (3.12) with U=AV, multiple RHS, explicit true-residual checks.

The solution-space correction is V(AV)^+ A applied to the error. In residual
space W W^+ is orthogonal. These two projectors need not coincide.
"""
import numpy as np
import scipy.linalg as la
from scipy.sparse.linalg import spilu
from .experiment import clock, ms
from .policy import prepare


_RCOND = 1e-7
_LS_MODES = (None, 'svd', 'qr', 'hybrid', 'guarded')
_EPS64 = np.finfo(np.float64).eps


def _qr_fit(xp, W, R, *, host_small=False):
    """FP64 reduced QR, then SVD on the small triangular factor.

    For W=QT with orthonormal columns in Q, W and T have identical singular
    values. ||R-WY||_F^2 differs from ||Q.T@R-TY||_F^2 by a constant.
    In hybrid mode the GPU retains W, R and Q. Transfer [T | Q.T@R] together
    for a host LAPACK solve and return only Y. For q > 1 columns and s RHS,
    the two FP64 transfers cost 8*q*(q+s) and 8*q*s bytes per full-rank step.
    Return None for a full SVD retry if the fast path cannot certify full rank.
    """
    m, q = W.shape
    if m < q:
        return None
    if q == 1:
        norm = float(xp.linalg.norm(W))
        if norm == 0:
            return xp.zeros((1, R.shape[1]), dtype=xp.float64), 0
        if not np.isfinite(norm):
            return None
        return _product(xp, (W / norm).T, R) / norm, 1
    Q, T = xp.linalg.qr(W, mode='reduced')
    H = _product(xp, Q.T, R)
    if host_small:
        packed = xp.concatenate((T, H), axis=1)
        if xp is not np:
            packed = xp.asnumpy(packed)
        if not np.isfinite(packed).all():
            return None
        T, H = packed[:, :q], packed[:, q:]
    small = np if host_small else xp
    Y, _, rank, sigma = small.linalg.lstsq(T, H, rcond=_RCOND)
    # Near the truncation boundary use the original tall matrix to decide.
    # The guard only decides whether to retry, never whether to discard a mode.
    guard = _RCOND + 8 * np.finfo(np.float64).eps * m
    if int(rank) != q or not bool((sigma[-1] > guard*sigma[0]) & small.isfinite(Y).all()):
        return None
    if host_small and xp is not np:
        Y = xp.asarray(Y, order='C')
    return Y, q


def _guarded_fit(xp, W, R, work=None):
    """Use a small FP64 Cholesky solve only on reliably well-conditioned blocks.

    A rejected block returns None to retry the original tall SVD, with the
    original singular-value threshold. No rank truncation uses the Gram matrix.
    The roundoff model assumes ordinary finite FP64 dot products.
    """
    m, q = W.shape
    if m < q:
        return None
    if q == 1:
        return _qr_fit(xp, W, R)
    # Avoid forming a second tall [W | R] matrix. Only the products cross PCIe.
    if work is None:
        blocks = xp.concatenate((_product(xp, W.T, W), _product(xp, W.T, R)), axis=1)
    else:
        # R7: each output is contiguous. Allocate once per solve, with
        # q == number of RHS. Preserve the two FP64 products and all guards.
        xp.matmul(W.T, W, out=work[0])
        xp.matmul(W.T, R, out=work[1])
        blocks = work
    if xp is not np:
        blocks = xp.asnumpy(blocks)
    if not np.isfinite(blocks).all():
        return None
    G, H = (blocks[:, :q], blocks[:, q:]) if work is None else blocks
    G = .5 * (G + G.T)
    eig = np.linalg.eigvalsh(G)
    # ||fl(W^T W)-W^T W||_2 <= gamma_m ||W||_F^2.
    # Pad for the small eigensolve and estimate ||W||_F^2 from tr(G).
    u = (m + 8*q)*_EPS64
    if u >= .25:
        return None
    gamma = u/(1.-u)
    radius = gamma*np.trace(G)/(1.-gamma)
    lo, hi = eig[0]-radius, eig[-1]+radius
    if not (np.isfinite(eig).all() and 0 < radius <= _RCOND*lo
            and lo > max(1.e-4, _RCOND**2)*hi):
        return None
    factor = la.cho_factor(G, lower=True, check_finite=False)
    Y = la.cho_solve(factor, H, check_finite=False)
    if not np.isfinite(Y).all():
        return None

    # Per-column checks, including the errors from forming G and H. For a
    # column r, ||fl(W^T r)|| <= (1+gamma)||W||_F ||r||. This gives a
    # conservative orthogonality test without another pass over tall R.
    err = _col_norm(np, np.dot(G, Y)-H)
    yn, hn = _col_norm(np, Y), _col_norm(np, H)
    tol = 64*q*_EPS64*(hi*yn+hn)
    if not (np.isfinite(tol).all() and np.all(err <= tol)
            and np.all((1.+gamma)*(err+radius*yn) <= (_RCOND-gamma)*hn)):
        return None
    if xp is not np:
        Y = xp.asarray(Y, order='C')
    return Y, q


def _least_squares(xp, W, R, mode=None, stats=None, work=None):
    # Leave the original CPU GELSY and CUDA lstsq baselines unchanged.
    if mode not in _LS_MODES:
        raise ValueError('ls_mode must be None, svd, qr, hybrid or guarded')
    if mode == 'guarded':
        W = W.astype(xp.float64, copy=False)
        R = R.astype(xp.float64, copy=False)
    if mode in ('qr', 'hybrid', 'guarded'):
        try:
            if mode == 'guarded':
                with np.errstate(over='raise', invalid='raise', divide='raise', under='raise'):
                    fit = _guarded_fit(xp, W, R, work)
            else:
                fit = _qr_fit(xp, W, R, host_small=mode == 'hybrid')
        except (np.linalg.LinAlgError, FloatingPointError, RuntimeError):
            fit = None
        if fit is not None:
            return fit
        if stats is not None:
            stats['ls_fallbacks'] += 1
    if mode is None and xp is np:
        return la.lstsq(W,R,cond=_RCOND,lapack_driver='gelsy',check_finite=True)[:3:2]
    Y,_,rank,_=xp.linalg.lstsq(W,R,rcond=_RCOND)
    return Y,int(rank)


def _product(xp,L,H):
    if xp is np:
        return np.dot(L,H)
    return L @ H


def correction(xp,X,R,V,W,ls_mode=None,*,stats=None,profile_sync=None,profile_update=False,
               fused=None,work=None,inplace=False):
    """W must be the already computed A@V. No repeated multiply or inverse.

    fused (R6 application ablation) receives the fitted Y and applies both
    updates of the step in place to X and R, which are then the two halves of
    one array. The fit itself is unchanged."""
    W=W.astype(xp.float64,copy=False)
    V=V.astype(xp.float64,copy=False)
    if profile_sync is not None:
        profile_sync()
        start=clock()
    Y,rank=_least_squares(xp,W,R,ls_mode,stats,work)
    if profile_sync is not None:
        profile_sync()
        stats['ls_ms']+=ms(start)
    if stats is not None:
        stats['rank_last']=int(rank)
    if profile_update:
        start=clock()
    if inplace:
        if xp is np:
            X += V @ Y
            R -= W @ Y
        else:
            # beta=1 keeps X,R separate. No stacked copy of [V; -W].
            Y=xp.ascontiguousarray(Y)
            _accumulate(xp,X,xp.ascontiguousarray(V),Y)
            _accumulate(xp,R,xp.ascontiguousarray(W),Y,alpha=-1.)
    elif fused is None:
        X,R=X+_product(xp,V,Y),R-_product(xp,W,Y)
    else:
        fused(Y)
    if profile_update:
        # Opt-in diagnostic (R5): the FP64 update, separate from the fit.
        profile_sync()
        stats['update_ms']+=ms(start)
    return X,R,rank


def projection_step(A,F,X0,V,backend,method='adaptive',ls_mode=None):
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
    X,Rnew,rank=correction(backend.xp,backend.xp.asarray(X0),backend.xp.asarray(R),V,W,ls_mode)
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


def _device_csr(xp,A64):
    """The same FP64 CSR as the host true-residual product, on the device."""
    import cupyx.scipy.sparse as sparse
    return sparse.csr_matrix((xp.asarray(A64.data),xp.asarray(A64.indices),xp.asarray(A64.indptr)),
                             shape=A64.shape)


def _accumulate(xp,G,U,Y,*,alpha=1.):
    """One FP64 GEMM adds alpha*U@Y to G in place (cuBLAS beta=1). Row-major G
    (r x s) is the column-major matrix G^T (s x r) = Y^T U^T, with Y read as
    column-major s x q and U as column-major q x r."""
    import ctypes
    from cupy.cuda import cublas
    if not (G.flags.c_contiguous and U.flags.c_contiguous):
        raise ValueError('fused update needs contiguous arrays')
    Y=xp.ascontiguousarray(Y)
    r,s=G.shape
    q=Y.shape[0]
    scale=ctypes.c_double(alpha)
    one=ctypes.c_double(1.0)
    handle=xp.cuda.get_cublas_handle()
    cublas.setStream(handle,xp.cuda.get_current_stream().ptr)
    cublas.dgemm(handle,0,0,s,r,q,ctypes.addressof(scale),Y.data.ptr,s,U.data.ptr,q,
                 ctypes.addressof(one),G.data.ptr,s)


def solve(A,F,backend,method='adaptive',preconditioner='jacobi',tol=1e-5,maxiter=160,
          reuse_hint=16,refresh=12,trace=False,ilu_params=(1.e-9,20.),
          ls_mode=None,profile_ls=False,profile_parts=False,
          residual='host',update='separate',mirror=False,reuse_gram=False,report_copies=False):
    """Repeated minimum-residual block projection. All columns share one subspace.

    A is immutable, canonical FP32 CSR. F is a host matrix; X0=0. Use the same
    preconditioner and tolerance for all backends. True residuals use FP64 host
    CSR at restart/termination, also in CUDA mode. Total includes these checks.

    ls_mode=None retains the original CPU/GPU defaults and record format.
    Pass 'svd', 'qr', 'hybrid' or 'guarded' to compare FP64 algorithms.
    'guarded' uses small normal equations only after checking conditioning and
    roundoff risk. Rejected steps retry the entire FP64 least-squares fit.
    The mixed paths include small-problem transfers and CPU solve in both
    elapsed time and the optional least-squares diagnostic.
    profile_ls adds diagnostic synchronization around the least-squares fit
    only (excluding casts and updates). Keep it off for production timings.
    profile_parts (R5, needs profile_ls) additionally reports the preconditioner
    (pc_ms, no extra synchronization) and the FP64 update (update_ms, one extra
    synchronization per step) in the same diagnostic rounds.

    R6 application ablation, off by default and never used by the formal solver
    table. residual='device' evaluates the true residual with the same FP64 CSR
    on the device; the build of that copy, the transfers and the final host
    solution are inside the total. A norm within a relative 1e-9 of the
    tolerance, or a non-finite one, is recomputed on the host and counted.
    update='fused' keeps X and R as the halves of one array and applies both
    updates with one GEMM. mirror (untimed, diagnostics only) also evaluates
    every device residual on the host and reports the largest difference.

    R7 opt-ins: update='inplace' does separate beta=1 FP64 GEMMs on CUDA.
    reuse_gram packs guarded products in a workspace owned by this solve.
    Both options leave the rank tests and tall-SVD fallback unchanged.
    report_copies adds the number of full X transfers, excluding ILU vectors.
    """
    if ls_mode not in _LS_MODES:
        raise ValueError('ls_mode must be None, svd, qr, hybrid or guarded')
    if residual not in ('host','device') or update not in ('separate','fused','inplace'):
        raise ValueError('residual must be host or device, update separate, fused or inplace')
    if reuse_gram and ls_mode!='guarded':
        raise ValueError('reuse_gram requires guarded least squares')
    if (A.shape[0]!=A.shape[1] or F.ndim!=2 or F.shape[0]!=A.shape[0] or
            F.shape[1]<1 or tol<=0 or maxiter<1 or refresh<1 or not np.isfinite(F).all()):
        raise ValueError('invalid system or stopping rule')
    backend.sync()
    start=clock()
    xp=backend.xp
    m,s=A.shape[0],F.shape[1]
    A64=A.astype(np.float64)
    F=np.ascontiguousarray(F,dtype='d')
    pc=_setup_pc(A64,preconditioner,backend,ilu_params)
    on_device=residual=='device' and xp is not np
    A64d=_device_csr(xp,A64) if on_device else None
    Fd=xp.asarray(F)
    fused=update=='fused' and xp is not np
    inplace=update=='inplace'
    work=xp.empty((2,s,s),dtype=xp.float64) if reuse_gram and s>1 else None
    if fused:
        # G = [X; R]: both halves stay contiguous row blocks.
        G=xp.zeros((2*m,s),dtype=xp.float64)
        X,R=G[:m],G[m:]
        xp.copyto(R,Fd)
        U=xp.empty((2*m,s),dtype=xp.float64)
        apply_fused=lambda Y:_accumulate(xp,G,U,xp.asarray(Y,dtype=xp.float64))
    else:
        # Fd must stay immutable for all later true residual checks.
        R=Fd.copy() if inplace else Fd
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
    stats=None
    parts=profile_ls and profile_parts
    if ls_mode is not None or profile_ls:
        default='gelsy' if xp is np else 'svd'
        stats=dict(ls_mode=ls_mode or default,ls_fallbacks=0,rank_last=0)
        if profile_ls:
            stats['ls_ms']=0.
        if parts:
            stats['pc_ms']=0.
            stats['update_ms']=0.
    errors=_col_norm(np,F)/denom
    x_host=np.zeros_like(F) if errors.max()<=tol else None
    x_copies=0
    device_checks=0;host_fallbacks=0;fallback_ms=0.;mirror_max=0.
    if errors.max()>tol:
        for step in range(1,maxiter+1):
            if parts:
                tick=clock()
            V=backend.array(pc(R))
            if fused:
                # The preconditioned residual is the FP32 upper half of U.
                xp.copyto(U[:m],V)
            backend.sync()
            if parts:
                stats['pc_ms']+=ms(tick)
            tick=clock()
            W=apply(V)
            backend.sync()
            av+=ms(tick)
            calls+=1
            if fused:
                xp.multiply(W,-1.,out=U[m:],casting='unsafe')
            X,R,rank=correction(xp,X,R,V,W,ls_mode,stats=stats,
                                 profile_sync=backend.sync if profile_ls else None,
                                 profile_update=parts,fused=apply_fused if fused else None,
                                 work=work,inplace=inplace)
            # Never reuse a host solution from an earlier refresh.
            x_host=None
            steps=step
            min_rank=min(min_rank,int(rank))
            estimate=float(xp.max(_col_norm(xp,R)/scale))
            if not np.isfinite(estimate):
                raise ArithmeticError('non-finite residual')
            measure=step%refresh==0 or estimate<=tol or step==maxiter or rank==0
            if measure:
                tick=clock()
                if on_device:
                    true=Fd-A64d@X
                    errors=_col_norm(xp,true)/scale
                    peak=float(xp.max(errors))
                    device_checks+=1
                    if mirror:
                        x_host=backend.host(X)
                        x_copies+=1
                        checked=F-A64@x_host
                        difference=float(np.abs(checked-backend.host(true)).max()/
                                         max(float(np.abs(F).max()),1e-300))
                        if not np.isfinite(difference):
                            raise ArithmeticError('non-finite residual mirror')
                        mirror_max=max(mirror_max,difference)
                    # Keep the stopping decision of the host norm at its boundary.
                    if not np.isfinite(peak) or abs(peak-tol)<=1e-9*tol:
                        fallback_start=clock()
                        if x_host is None:
                            x_host=backend.host(X)
                            x_copies+=1
                            checked=F-A64@x_host
                        errors=_col_norm(np,checked)/denom
                        fallback_ms+=ms(fallback_start)
                        true=checked
                        host_fallbacks+=1
                else:
                    x_host=backend.host(X)
                    x_copies+=1
                    true=F-A64@x_host
                    errors=_col_norm(np,true)/denom
                if not np.isfinite(errors).all():
                    raise ArithmeticError('non-finite true residual')
                if fused:
                    xp.copyto(G[m:],xp.asarray(true))
                else:
                    # true is a host array after a host check: upload it first
                    # (cupy.ascontiguousarray refuses a numpy argument).
                    R=xp.ascontiguousarray(xp.asarray(true)) if inplace else xp.asarray(true)
                backend.sync()
                checks+=ms(tick)
            if trace:
                hist.append([step,estimate,float(errors.max()) if measure else None])
            if measure and (errors.max()<=tol or rank==0):
                break
    # A final host check, mirror or fallback already returned this exact X.
    # Keep the device-only final transfer inside the measured time.
    if x_host is None:
        x_host=backend.host(X)
        x_copies+=1
    backend.sync()
    total=ms(start)
    extra={}
    if on_device or report_copies:
        extra=dict(device_checks=device_checks,host_fallbacks=host_fallbacks,fallback_ms=fallback_ms)
        if mirror:
            extra['mirror_max_diff']=mirror_max
    if report_copies:
        extra['solution_copies']=x_copies
    return x_host,dict(chosen=choice,calls=calls,steps=steps,rank_min=min_rank,
                       prepare_ms=prep,av_ms=av,verify_ms=checks,total_ms=total,
                       residual=float(errors.max()),residuals=errors.tolist(),
                       ok=bool(errors.max()<=tol),history=hist,**(stats or {}),**extra)
