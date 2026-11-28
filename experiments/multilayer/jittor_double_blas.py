"""CPU double-precision BLAS for Jittor's differentiable CLIP operations."""
import ctypes
from pathlib import Path
import os

import jittor as jt
import numpy as np


def _library():
    # The reference environment's NumPy wheel ships OpenBLAS with the ILP64 interface.
    candidates = [Path(os.environ['KEEP_OPENBLAS'])] if 'KEEP_OPENBLAS' in os.environ else []
    candidates += sorted((Path(np.__file__).resolve().parents[1] / 'numpy.libs').glob('*openblas*.so*'))
    for path in candidates:
        library = ctypes.CDLL(str(path))
        for symbol, integer in [('cblas_dgemm64_', 'int64_t'), ('scipy_cblas_dgemm64_', 'int64_t'),
                                ('cblas_dgemm', 'int'), ('scipy_cblas_dgemm', 'int')]:
            if hasattr(library, symbol):
                return str(path), symbol, integer
    raise RuntimeError('KEEP_OPENBLAS must point at a BLAS shared library exposing cblas_dgemm')


_BLAS = None


def gesvd(matrix):
    """Thin SVD using the QR iteration driver in the NumPy wheel's OpenBLAS."""
    libpath, _, width = _library()
    library = ctypes.CDLL(libpath)
    integer = ctypes.c_int64 if width == 'int64_t' else ctypes.c_int
    suffix = '64_' if width == 'int64_t' else ''
    candidates = ['LAPACKE_dgesvd' + suffix, 'scipy_LAPACKE_dgesvd' + suffix]
    driver = next((getattr(library, key) for key in candidates if hasattr(library, key)), None)
    if driver is None:
        from scipy.linalg import svd
        return svd(matrix, full_matrices=False, lapack_driver='gesvd')
    ptr = ctypes.POINTER(ctypes.c_double)
    driver.argtypes = [ctypes.c_int, ctypes.c_char, ctypes.c_char, integer, integer,
                       ptr, integer, ptr, ptr, integer, ptr, integer, ptr]
    driver.restype = integer
    a = np.array(matrix, dtype=np.float64, order='F', copy=True)
    m, n = a.shape
    k = min(m, n)
    u = np.empty((m, k), dtype=np.float64, order='F')
    s = np.empty(k, dtype=np.float64)
    vh = np.empty((k, n), dtype=np.float64, order='F')
    work = np.empty(max(k-1,1), dtype=np.float64)
    ap, sp, up, vhp, wp = (v.ctypes.data_as(ptr) for v in (a,s,u,vh,work))
    status = driver(102,b'S',b'S',m,n,ap,m,sp,up,m,vhp,k,wp)
    if status:
        raise np.linalg.LinAlgError(f'GESVD returned status {status}')
    return u,s,vh


def raw(a, b, ta=False, tb=False):
    global _BLAS
    if _BLAS is None:
        _BLAS = _library()
    lib, symbol, integer = _BLAS
    if a.ndim != b.ndim or a.ndim not in (2, 3):
        raise ValueError('Double GEMM expects two matrices or two matching matrix batches')
    m, k = (a.shape[-1],a.shape[-2]) if ta else (a.shape[-2],a.shape[-1])
    l, n = (b.shape[-1],b.shape[-2]) if tb else (b.shape[-2],b.shape[-1])
    if k != l or (a.ndim==3 and a.shape[0] != b.shape[0]):
        raise ValueError(f'Incompatible double GEMM shapes {a.shape} and {b.shape}')
    shape = (m,n) if a.ndim==2 else (a.shape[0],m,n)
    src = f"""
        using BlasInt = {integer};
        using Gemm = void(*)(int,int,int,BlasInt,BlasInt,BlasInt,double,const double*,BlasInt,const double*,BlasInt,double,double*,BlasInt);
        static void* lib=dlopen("{lib}", RTLD_LAZY | RTLD_LOCAL);
        static Gemm multiply = (Gemm)dlsym(lib, "{symbol}");
        CHECK(multiply != nullptr);
        int nd=in0->shape.size();
        BlasInt ar=in0->shape[nd-2], ac=in0->shape[nd-1], br=in1->shape[nd-2], bc=in1->shape[nd-1];
        BlasInt rows={'ac' if ta else 'ar'}, cols={'br' if tb else 'bc'}, inner={'ar' if ta else 'ac'};
        int batch=(nd==3) ? in0->shape[0] : 1;
        for(int i=0; i<batch; ++i)
            multiply(101,{112 if ta else 111},{112 if tb else 111},rows,cols,inner,
                     1.,in0_p+i*ar*ac,ac,in1_p+i*br*bc,bc,0.,out0_p+i*rows*cols,cols);
    """
    return jt.code(shape, 'float64', [a,b], cpu_header='#include <dlfcn.h>\n#include <stdint.h>\n', cpu_src=src)


class Gemm(jt.Function):
    def execute(self, a, b, ta, tb):
        self.a, self.b, self.ta, self.tb = a, b, ta, tb
        return raw(a,b,ta,tb)

    def grad(self, incoming):
        da = None
        db = None
        if self.input_mask[0] >= 0:
            da = raw(incoming,self.b,False,not self.tb)
            if self.ta: da = da.transpose(-1,-2)
        if self.input_mask[1] >= 0:
            db = raw(self.a,incoming,not self.ta,False)
            if self.tb: db = db.transpose(-1,-2)
        return da, db, None, None


def mm(a,b,ta=False,tb=False):
    return Gemm.apply(a,b,ta,tb)


def linear(x,w,bias=None):
    scores = mm(x.reshape(-1,x.shape[-1]),w,False,True).reshape(*x.shape[:-1],w.shape[0])
    return scores if bias is None else scores+bias

