#!/usr/bin/env python3
"""Direct integer-interval certificate of frozen scRDA Phi and discrete roots.

Source: cpp scrda-cert-data f1fa833cb, scrda_cert_inputs; exact definitions
in layerA/NOTE.md. NO peer certificate/generator or floating FFT is imported.
The raw-polynomial reconstruction is the independent audit in this repository.
Lean: none yet for this finite interval algorithm. Structural root reasoning:
CDFT/CellRdaContinuation.lean. Mathematical regression: sympy/scrda_interval_dft.py.

Run: python3 tools/certify_scrda_phi.py /absolute/path/scrda_cert_inputs/full
  --points asc_01,asc_25,asc_50,desc_25 --output /tmp/scrda_phi_trial.json
Omit --points for all 100. Expected: each point PASS. Engine inputs are read-only.
Only integers, rational intervals and overflow-checked NumPy int64 arithmetic
enter the bounds. Floats ONLY parse frozen IEEE inputs / exactly rescale dyadics.
No FFTW/libm/norm-error assumptions C1-C5. Not continuum-model accuracy,
optimizer convergence, a second implicit derivative, or changed inputs.
"""
import argparse
from fractions import Fraction as Q
from hashlib import sha256
import json
from math import factorial, frexp
from pathlib import Path
import numpy as np
import audit_scrda_polynomials as audit

BITS = 54
LIMB = 27
S = 1 << BITS
B = 1 << LIMB
I64 = (1 << 63) - 1


def ceilq(q):
    return -((-q.numerator) // q.denominator)


def pi_interval():
    """Machin identity, alternating arctan series, exact rational enclosure."""
    def atan_inv(n):
        a = sum((Q((-1)**k, (2*k+1)*n**(2*k+1)) for k in range(100)), Q(0))
        return a, a + Q(1, 201*n**201)
    a, b = atan_inv(5), atan_inv(239)
    lo,hi=16*a[0]-4*b[1],16*a[1]-4*b[0]
    # Keep small rational denominators throughout subsequent Taylor powers.
    den=10**60
    return Q((lo*den).__floor__(),den),Q(ceilq(hi*den),den)


def trig_bounds(x, dx):
    """Degree 79 Taylor at rational x; |sin'|, |cos'| <= 1."""
    den=1<<96
    rounded=Q((x*den).__floor__(),den)
    dx+=abs(x-rounded);x=rounded
    e = abs(x)**80 / factorial(80) + dx
    c = sum(((-1)**k*x**(2*k)/factorial(2*k) for k in range(40)), Q(0))
    s = sum(((-1)**k*x**(2*k+1)/factorial(2*k+1) for k in range(40)), Q(0))
    return (c-e, c+e), (s-e, s+e)


def phases(n):
    plo, phi = pi_interval(); mid, rad = (plo+phi)/2, (phi-plo)/2
    cs, ss = [], []
    for j in range(n):
        if 4*j % n == 0:
            c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][4*j//n]
            cs.append(c*S); ss.append(s*S); continue
        m = j if j <= n//2 else j-n
        cb, sb = trig_bounds(2*m*mid/n, 2*abs(m)*rad/n)
        vals = []
        for lo, hi in (cb, sb):
            low, high = (lo*S).__floor__(), ceilq(hi*S)
            assert high-low <= 1
            vals.append(low)
        cs.append(vals[0]); ss.append(vals[1])
    ij = np.arange(n)[:, None]*np.arange(n)[None, :] % n
    # Forward transform has negative imaginary phase.
    return np.array(cs, dtype=np.int64)[ij], -np.array(ss, dtype=np.int64)[ij]


def limbs(a):
    # Signed high limb: valid also for exactly +/-S and negative values.
    return (a % B, a // B)


def fixed_product(a, b, dot=False):
    """floor each of four limb products / S, then add (error <= 4 units).

    Every individual multiplication, dot-product, shift and accumulated sum
    is guarded by an integer overflow bound BEFORE executing it.
    """
    aa, bb = limbs(a), limbs(b)
    out = None; total_bound = 0
    for i, x in enumerate(aa):
        for j, y in enumerate(bb):
            mx, my = int(np.abs(x).max()), int(np.abs(y).max())
            bound = mx*my*(x.shape[-1] if dot else 1)
            shift = LIMB*(i+j)-BITS
            term_bound = bound*(1 << shift) if shift >= 0 else (bound >> -shift)+1
            total_bound += term_bound
            assert max(bound, term_bound, total_bound) < I64
            t = x @ y.T if dot else x*y
            t = t*(1 << shift) if shift >= 0 else t // (1 << -shift)
            out = t if out is None else out+t
    return out


def normalized_dft(real, phase):
    """Each axis divides by n; true normalized transform stays within radius R/S.

    Phase component radius 1, input radius R, input magnitude M:
    complex-product error per normalized axis <= 2R+(2M+2R)/S.
    Two four-term products plus final floor add <=9 units.
    """
    co, si = phase; imag = np.zeros_like(real); radius = 1
    for axis in range(3):
        r, z = np.moveaxis(real, axis, -1), np.moveaxis(imag, axis, -1)
        n = r.shape[-1]; mag = max(int(np.abs(r).max()), int(np.abs(z).max()))
        assert 2*n*mag+20 < I64  # complex addition/subtraction after limb sums
        ar = fixed_product(r, co, True)-fixed_product(z, si, True)
        ai = fixed_product(r, si, True)+fixed_product(z, co, True)
        real = np.moveaxis(ar//n, -1, axis)
        imag = np.moveaxis(ai//n, -1, axis)
        radius = 2*radius + ceilq(Q(2*mag+2*radius, S)) + 9
    return real, imag, radius


def sinc_grid(n):
    plo, phi = pi_interval(); mid, rad = (plo+phi)/2, (phi-plo)/2
    cs, rs = [], []
    for j in range(n):
        m = min(j, n-j)
        if m == 0:
            cs.append(S); rs.append(0); continue
        sn = trig_bounds(m*mid/n, m*rad/n)[1]
        lo, hi = sn[0]/(m*phi/n), sn[1]/(m*plo/n)
        c = (lo*S).__floor__(); r = ceilq(hi*S)-c
        assert 0 <= c <= S and r <= 1
        cs.append(c); rs.append(r)
    f = np.ones((n,n,n), dtype=np.int64)*S; radf = 0
    for axis in range(3):
        shape = [1]*3; shape[axis] = n
        c = np.array(cs, dtype=np.int64).reshape(shape)
        r = max(rs)
        # |f|<=1 exactly; center |f_c|<=1+radf/S.
        radf = radf+r+ceilq(Q(radf*r, S))+4
        f = fixed_product(f, c)
    return f, radf


def class_sums(transforms, factors, mapping, ncls):
    """Enclose sum of sinc products Re(conj(D_i)D_j) per radial class.
    D here is normalized DFT of rho / 2**exponent, zero mode removed exactly.
    """
    f, rf = factors
    result = []
    for i,j in [(0,0),(0,1),(1,1)]:
        r,z,R = transforms[i]; a,b,T = transforms[j]
        M=max(int(np.abs(r).max()),int(np.abs(a).max()),int(np.abs(z).max()),int(np.abs(b).max()))
        assert 2*ceilq(Q(M*M,S))+20 < I64
        c = fixed_product(r,a)+fixed_product(z,b)
        # R,T are common component radii. Formula is exact up to ceiling.
        assert max(R,T)*4*M+2*R*T+S < I64
        numer = T*(np.abs(r)+np.abs(z))+R*(np.abs(a)+np.abs(b))
        rad = (numer+2*R*T+S-1)//S+8
        # Product with shape factor. Its exact value is in [0,1].
        maxrad=int(rad.max()); mc=int(np.abs(c).max()); mf=int(np.abs(f).max())
        assert maxrad*mf+rf*mc+maxrad*rf+S < I64
        rad = (rad*mf+rf*np.abs(c)+maxrad*rf+S-1)//S+4
        c = fixed_product(c,f)
        c[0,0,0]=0; rad[0,0,0]=0
        assert c.size*max(int(np.abs(c).max()),int(rad.max())) < I64
        centers=np.zeros(ncls,dtype=np.int64); radii=np.zeros(ncls,dtype=np.int64)
        np.add.at(centers,mapping.ravel(),c.ravel()); np.add.at(radii,mapping.ravel(),rad.ravel())
        result.append((centers,radii))
    return result


def dyadic_dot(hexes, center, rad):
    assert len(hexes)==len(center)==len(rad)
    vals=[Q(float.fromhex(h)) for h in hexes]; den=max(v.denominator for v in vals)
    weights=[v.numerator*(den//v.denominator) for v in vals]
    return (Q(sum(w*int(c) for w,c in zip(weights,center)),den),
            Q(sum(abs(w)*int(r) for w,r in zip(weights,rad)),den))


class Interval:
    def __init__(self,lo,hi=None): self.lo,self.hi=Q(lo),Q(lo if hi is None else hi); assert self.lo<=self.hi
    def __add__(a,b):
        b=interval(b);return Interval(a.lo+b.lo,a.hi+b.hi)
    __radd__=__add__
    def __neg__(a):return Interval(-a.hi,-a.lo)
    def __sub__(a,b):return a+-interval(b)
    def __rsub__(a,b):return interval(b)+-a
    def __mul__(a,b):
        b=interval(b);v=[x*y for x in (a.lo,a.hi) for y in (b.lo,b.hi)];return Interval(min(v),max(v))
    __rmul__=__mul__
    def __truediv__(a,b):
        b=interval(b);assert not b.lo<=0<=b.hi;return a*Interval(1/b.hi,1/b.lo)
    def absmax(a):return max(abs(a.lo),abs(a.hi))


def interval(a):return a if isinstance(a,Interval) else Interval(a)


def poly(a,t):
    out=Interval(0)
    for c in reversed(a):out=out*t+c
    return out


def root_certificate(pkg,p,phi):
    """Independent exact ray reconstruction; interval IVT + monotonicity.
    Includes exact adjacent jets, not merely overlapping coefficient boxes.
    """
    rawpath=pkg.parent/'runs/export'/p['point_id']/('raw_'+p['point_id']+'.json')
    raw=json.loads(rawpath.read_text()); assert sha256(rawpath.read_bytes()).hexdigest()==p['provenance']['export_run']['raw_export_sha256']
    assert raw['window']['tensor'] and not p['a_cell_sums']['masked']
    sums,nc=audit.exact_profile_sums(Path(p['provenance']['profile']['path']))
    h=Q(float.fromhex(raw['grid']['cell_measure'])); N=h*sum(sums); c=sum(sums)/nc
    assert N==Q(p['a_cell_sums']['N_exact']['decimal']) and N>0
    assert [h*s for s in sums]==[Q(d['decimal']) for d in p['a_cell_sums']['Ns_exact']]
    assert h==Q(float.fromhex(p['a_cell_sums']['cell_measure']['hex']))
    u=[s/sum(sums) for s in sums]; nodes=[list(map(audit.ieee,a['nodes'])) for a in raw['window']['axes']]
    cb=p['certification_bracket']; a,b=[Q(cb[k]['exact']) for k in ('a','b')]
    xe=Q(float.fromhex(p['d_root']['rhohat_final']['hex'])); assert 0<a<=xe<=b
    pieces=[]; prev=None
    for pc in cb['pieces']:
        l,r=map(Q,pc['t_range_exact']);mid=(l+r)/2
        assert l<r and (l==a if prev is None else l==prev[0])
        assert all(not l<x/u[d]<r for d in range(2) for x in nodes[d])
        axes=[audit.hermite_axis(nodes[d],u[d],mid)[0] for d in range(2)]
        lam=[audit.mul(axes[0][i],axes[1][j]) for j in range(5) for i in range(5)]
        f,cells,sh,slo,shi=audit.spline_ray(raw['tail_table'],u,mid)
        assert all(slo[d]<a*u[d]<b*u[d]<shi[d] for d in range(2))
        assert all(not l<(slo[d]+k*sh[d])/u[d]<r for d in range(2) for k in range(raw['tail_table']['nodes'][d]))
        if prev:
            assert audit.jets_agree(prev[1],f,l,2)
            assert all(audit.jets_agree(v,w,l,1) for v,w in zip(prev[2],lam))
        L=[Q(0)]
        for w,ph in zip(lam,phi):L=audit.add(L,audit.scale(w,(ph.lo+ph.hi)/2))
        pieces.append((l,r,f,lam,L));prev=r,f,lam
    assert prev[0]==b
    def ev(piece,t):
        _,_,f,lam,coeff=piece
        ps=poly([-f[0],0]+[(k-1)*f[k] for k in range(2,7)],t)/(t*t)
        ps2=poly([2*f[0],0,0]+[(k-1)*(k-2)*f[k] for k in range(3,7)],t)/(t*t*t)
        # Combine the central polynomial BEFORE interval evaluation. This
        # preserves cancellation between the 25 almost equal kernel tables.
        err=sum((poly(w,t).absmax()*(ph.hi-ph.lo)/2 for w,ph in zip(lam,phi)),Q(0))
        derr=sum((poly(audit.derivative(w),t).absmax()*(ph.hi-ph.lo)/2 for w,ph in zip(lam,phi)),Q(0))
        L=poly(coeff,t)+Interval(-err,err)
        dL=poly(audit.derivative(coeff),t)+Interval(-derr,derr)
        return t-c-L/(2*N*ps), 1-(dL*ps-L*ps2)/(2*N*ps*ps),ps
    ga,gb=ev(pieces[0],Interval(a))[0],ev(pieces[-1],Interval(b))[0]
    assert ga.hi<0<gb.lo, ('endpoint signs',float(ga.hi),float(gb.lo))
    eta=None; d=None; subdivisions=0
    for piece in pieces:
        stack=[(piece[0],piece[1],0)]
        while stack:
            l,r,depth=stack.pop()
            try:
                _,gx,ps=ev(piece,Interval(l,r)); good=gx.lo>0 and not ps.lo<=0<=ps.hi
            except AssertionError:good=False
            if good:
                eta=gx.lo if eta is None else min(eta,gx.lo)
                pd=min(abs(ps.lo),abs(ps.hi));d=pd if d is None else min(d,pd);subdivisions+=1
            else:
                assert depth<30, 'unresolved Jacobian'
                mid=(l+r)/2;stack.extend([(l,mid,depth+1),(mid,r,depth+1)])
    piece=next(pc for pc in pieces if pc[0]<=xe<=pc[1])
    residual=ev(piece,Interval(xe))[0].absmax(); error=residual/eta
    return dict(PASS=True,eta_lower_exact=str(eta),psi1_abs_lower_exact=str(d),
                root_error_abs_upper_exact=str(error),root_error_rel_upper_exact=str(error/xe),
                root_error_rel_upper_display=scientific_up(error/xe),pieces=len(pieces),subdivisions=subdivisions)


def scientific_up(x):
    # Display is never the basis for any bound; directed rational decimal.
    if x==0:return '0'
    e=len(str(x.numerator))-len(str(x.denominator))
    while Q(10)**e>x:e-=1
    m=ceilq(x*Q(10)**(7-e))
    return f'{m}e{e-7:+d}'


def certify_point(pkg,pid,phase,factors):
    p=json.loads((pkg/'points'/f'{pid}.json').read_text());assert p['point_id']==pid
    prof=Path(p['provenance']['profile']['path']);raw=prof.read_bytes()
    assert sha256(raw).hexdigest()==p['provenance']['profile']['sha256']
    toks=raw.split();nx,ny,nz,ns=map(int,toks[:4]);assert (nx,ny,nz,ns)==(52,52,52,2)
    rho=np.array(toks[4:],dtype=np.float64).reshape(2,nx,ny,nz)
    assert np.isfinite(rho).all() and (rho>=0).all() and rho.max()>0
    exponent=frexp(float(rho.max()))[1]
    # A power of two rescaling, upward only; exact dyadic values, no arithmetic
    # error except the subsequent known floor <1. No norm is evaluated.
    assert BITS-exponent>=0
    scaled=np.ldexp(rho,BITS-exponent)
    assert np.isfinite(scaled).all() and np.max(scaled)<=S
    transforms=[normalized_dft(np.floor(r).astype(np.int64),phase) for r in scaled]
    for r,z,R in transforms:r[0,0,0]=0;z[0,0,0]=0
    tab0=json.loads((pkg/'tables'/Path(p['b_Phi']['tables'][0]).name).read_text())
    kpath=pkg/'tables'/Path(tab0['kclasses_ref']).name;kclasses=json.loads(kpath.read_text())
    assert [kclasses['grid'][k] for k in ('nx','ny','nz')]==[nx,ny,nz]
    keys=kclasses['keys'];assert len(keys)%3==0 and all(keys[i]==-1 for i in range(len(keys)) if i%3)
    keys=keys[::3];assert len(set(keys))==len(keys)
    kv=np.minimum(np.arange(nx),nx-np.arange(nx))**2
    norm2=kv[:,None,None]+kv[None,:,None]+kv[None,None,:]
    lookup={k:i for i,k in enumerate(keys)}
    mapping=np.array([lookup[int(k)] for k in norm2.ravel()],dtype=np.int64).reshape(norm2.shape)
    cs=class_sums(transforms,factors,mapping,len(keys))
    phis=[];dphis=[];inputhashes={str(kpath.relative_to(pkg)):sha256(kpath.read_bytes()).hexdigest()}
    h=Q(float.fromhex(p['a_cell_sums']['cell_measure']['hex']));scale=h*nx**3*Q(2)**(2*exponent)/S
    assert len(p['b_Phi']['tables'])==len(p['b_Phi']['Phi_engine']['hex'])==25
    for tref,phex in zip(p['b_Phi']['tables'],p['b_Phi']['Phi_engine']['hex']):
        tp=pkg/'tables'/Path(tref).name;tab=json.loads(tp.read_text())
        assert tab['kclasses_ref']==tab0['kclasses_ref'] and len(tab['values'])==4
        inputhashes[str(tp.relative_to(pkg))]=sha256(tp.read_bytes()).hexdigest()
        sums=[dyadic_dot(tab['values'][k]['hex'],*cs[j]) for k,j in [(0,0),(1,1),(2,1),(3,2)]]
        center=sum(v[0] for v in sums)*scale; radius=sum(v[1] for v in sums)*scale
        ph=Interval(center-radius,center+radius);phis.append(ph)
        dphis.append((ph-Q(float.fromhex(phex))).absmax())
    assert len(phis)==25
    roots=root_certificate(pkg,p,phis)
    rel=max(d/abs(Q(float.fromhex(v))) for d,v in zip(dphis,p['b_Phi']['Phi_engine']['hex']))
    return dict(point=pid,profile_sha256=sha256(raw).hexdigest(),point_sha256=sha256((pkg/'points'/f'{pid}.json').read_bytes()).hexdigest(),
                table_sha256=inputhashes,scale_exponent=exponent,dft_component_radii=[r[2] for r in transforms],
                phi_intervals_exact=[[str(v.lo),str(v.hi)] for v in phis],dPhi_abs_upper_exact=list(map(str,dphis)),
                dPhi_relative_to_engine_upper_exact=str(rel),**roots)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('package',type=Path);ap.add_argument('--points');ap.add_argument('--output',type=Path)
    args=ap.parse_args();pkg=args.package.resolve();ids=args.points.split(',') if args.points else json.loads((pkg/'manifest.json').read_text())['trial_points']
    assert len(ids)==len(set(ids)) and all((pkg/'points'/f'{p}.json').is_file() for p in ids)
    manifest=pkg.parent/'layerA/full/full_package_checksums.sha256'
    entries=manifest.read_text().splitlines();assert len(entries)==3003
    for entry in entries:
        expected,name=entry.split(None,1)
        assert sha256((pkg/name).read_bytes()).hexdigest()==expected, name
    phase=phases(52);factors=sinc_grid(52);out=[]
    print('Certified roots of unity and sinc factors ready',flush=True)
    for pid in ids:
        r=certify_point(pkg,pid,phase,factors);out.append(r)
        print(f'{pid}: direct interval Phi + unique root, relative error <= {r["root_error_rel_upper_display"]} PASS',flush=True)
        if args.output:args.output.write_text(json.dumps(dict(package=str(pkg),script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
            audit_script_sha256=sha256(Path(audit.__file__).read_bytes()).hexdigest(),manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
            verified_manifest_entries=len(entries),bits=BITS,results=out,PASS=len(out)==len(ids)),indent=2)+'\n')
    print(f'{len(out)} points PASS; no FFTW/libm/C1-C5 assumptions',flush=True)


if __name__=='__main__':main()
