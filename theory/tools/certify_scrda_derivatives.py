#!/usr/bin/env python3
"""Local scRDA reduced gradient/Hessian certificates with varying composition.

Run: python3 tools/certify_scrda_derivatives.py --points asc_25 --output /tmp/jets.json
Omit --points for all 100 frozen points. Requires the original read-only package.
Uses the already certified direct-Phi intervals and root-error bounds; no FFT is
rerun and no floating derivative or peer-generated ray coefficient is imported.
Coordinates p=(N_CH4,N_CO2,Phi_0,...,Phi_24), V/nodes/kernels/table fixed.
Lean: CellRdaImplicit and CellRdaEnergyChain; SymPy: scrda_reduced_derivative_jets.py.
"""
import argparse
import gzip
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import audit_scrda_polynomials as audit
from certify_scrda_phi import Interval

DATA=Path(__file__).resolve().parent/'data'
SCALE=1<<192

class I(Interval):
    """Outward-rounded dyadic rational interval after every operation."""
    def __init__(self,lo,hi=None):
        if isinstance(lo,Interval):lo,hi=lo.lo,lo.hi
        lo,hi=Q(lo),Q(lo if hi is None else hi)
        super().__init__(Q((lo*SCALE).__floor__(),SCALE),Q(-((-hi*SCALE).__floor__()),SCALE))
    def __add__(a,b):
        b=ival(b);return I(a.lo+b.lo,a.hi+b.hi)
    __radd__=__add__
    def __neg__(a):return I(-a.hi,-a.lo)
    def __sub__(a,b):return a+-ival(b)
    def __rsub__(a,b):return ival(b)+-a
    def __mul__(a,b):
        b=ival(b);v=[x*y for x in (a.lo,a.hi) for y in (b.lo,b.hi)];return I(min(v),max(v))
    __rmul__=__mul__
    def __truediv__(a,b):
        b=ival(b);assert not b.lo<=0<=b.hi
        return a*I(1/b.hi,1/b.lo)
    def __rtruediv__(a,b):return ival(b)/a
    def __pow__(a,k):
        assert isinstance(k,int) and k>=0
        out=I(1)
        for _ in range(k):out=out*a
        return out
    def bounds(a):return [str(a.lo),str(a.hi)]

def ival(a):return a if isinstance(a,I) else I(a)

class Jet:
    """Value, gradient and actual mixed Hessian in (N0,N1,t)."""
    def __init__(self,v,g=None,h=None):
        self.v=ival(v);self.g=g if g is not None else [I(0) for _ in range(3)]
        self.h=h if h is not None else [[I(0) for _ in range(3)] for _ in range(3)]
    @staticmethod
    def variable(v,k):
        out=Jet(v);out.g[k]=I(1);return out
    def __add__(a,b):
        b=jet(b);return Jet(a.v+b.v,[a.g[i]+b.g[i] for i in range(3)],
                           [[a.h[i][j]+b.h[i][j] for j in range(3)] for i in range(3)])
    __radd__=__add__
    def __neg__(a):return Jet(-a.v,[-v for v in a.g],[[-v for v in row] for row in a.h])
    def __sub__(a,b):return a+-jet(b)
    def __rsub__(a,b):return jet(b)+-a
    def __mul__(a,b):
        b=jet(b);return Jet(a.v*b.v,[a.g[i]*b.v+a.v*b.g[i] for i in range(3)],
          [[a.h[i][j]*b.v+a.g[i]*b.g[j]+a.g[j]*b.g[i]+a.v*b.h[i][j]
            for j in range(3)] for i in range(3)])
    __rmul__=__mul__
    def inverse(a):
        v=I(1)/a.v;d=-v*v;dd=2*v*v*v
        return Jet(v,[d*g for g in a.g],[[d*a.h[i][j]+dd*a.g[i]*a.g[j]
                    for j in range(3)] for i in range(3)])
    def __truediv__(a,b):return a*jet(b).inverse()
    def __rtruediv__(a,b):return jet(b)*a.inverse()

def jet(x):return x if isinstance(x,Jet) else Jet(x)

def polynomial(c,x):
    out=Jet(0)
    for v in reversed(c):out=out*x+v
    return out

def tensor(c,x,y):return polynomial([polynomial(row,y) for row in c],x)

def tensor_coeff(table,sigma):
    n=table['nodes'];lo=list(map(audit.ieee,table['lo']));hi=list(map(audit.ieee,table['hi']))
    h=[Q((float(hi[d])-float(lo[d]))/(n[d]-1)) for d in range(2)]
    cells=[max(0,min(n[d]-2,(sigma[d]-lo[d])//h[d])) for d in range(2)]
    basis=[[Q(1,6),Q(-1,2),Q(1,2),Q(-1,6)], [Q(2,3),0,-1,Q(1,2)],
           [Q(1,6),Q(1,2),Q(1,2),Q(-1,2)], [0,0,0,Q(1,6)]]
    b=[[audit.compose(v,[-lo[d]/h[d]-cells[d],1/h[d]]) for v in basis] for d in range(2)]
    co=list(map(audit.ieee,table['coef']));f=[[Q(0)]*4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            f[i][j]=sum(co[(cells[0]+a)*(n[1]+2)+cells[1]+bidx]*b[0][a][i]*b[1][bidx][j]
                          for a in range(4) for bidx in range(4))
    M=list(map(audit.ieee,table['mf_moment']))
    f[2][0]+=M[0]/2;f[1][1]+=(M[1]+M[2])/2;f[0][2]+=M[3]/2
    return f,cells,h,lo

def certify(rec,pkg):
    pid=rec['point'];pp=pkg/'points'/f'{pid}.json';p=json.loads(pp.read_text())
    assert sha256(pp.read_bytes()).hexdigest()==rec['point_sha256']
    rp=pkg.parent/'runs/export'/pid/f'raw_{pid}.json';raw=json.loads(rp.read_text())
    assert sha256(rp.read_bytes()).hexdigest()==p['provenance']['export_run']['raw_export_sha256']
    Ns=[Q(v['decimal']) for v in p['a_cell_sums']['Ns_exact']];N=sum(Ns)
    assert N==Q(p['a_cell_sums']['N_exact']['decimal']) and all(v>0 for v in Ns)
    V=Q(p['a_cell_sums']['V_exact']['decimal']);u=[v/N for v in Ns]
    xe=audit.ieee(p['d_root']['rhohat_final']['hex']);err=Q(rec['root_error_abs_upper_exact'])
    left,right=xe-err,xe+err;assert 0<left<right
    assert Q(p['certification_bracket']['a']['exact'])<=left<right<=Q(p['certification_bracket']['b']['exact'])
    nodes=[list(map(audit.ieee,a['nodes'])) for a in raw['window']['axes']]
    f,cells,h,lo=tensor_coeff(raw['tail_table'],[v*xe for v in u])
    cuts=[x/u[d] for d in range(2) for x in nodes[d]]
    cuts +=[(lo[d]+k*h[d])/u[d] for d in range(2) for k in range(raw['tail_table']['nodes'][d])]
    intersections=[c for c in cuts if left<=c<=right]
    if intersections:
        joints=[]
        for d in range(2):
            for k in range(1,4):
                knot=nodes[d][k]
                if not left<=knot/u[d]<=right:continue
                ll=audit.hermite_axis(nodes[d],Q(1),(nodes[d][k-1]+knot)/2)[0]
                rr=audit.hermite_axis(nodes[d],Q(1),(knot+nodes[d][k+1])/2)[0]
                assert all(audit.jets_agree(a,b,knot,1) for a,b in zip(ll,rr))
                jump=[audit.value(audit.derivative(audit.derivative(audit.add(b,audit.scale(a,-1)))),knot)
                      for a,b in zip(ll,rr)]
                joints.append(dict(axis=d,knot_index=k,ray_location_exact=str(knot/u[d]),
                    cardinal_second_derivative_jumps_exact=list(map(str,jump)),C2_axis=all(v==0 for v in jump)))
        return dict(point=pid,point_sha256=rec['point_sha256'],
          raw_sha256=sha256(rp.read_bytes()).hexdigest(),
          status='knot_intersection_unresolved',
          root_interval_exact=list(map(str,(left,right))),
          intersecting_knots_exact=list(map(str,intersections)),
          exact_window_joint_audit=joints,
          reason='Direct-Phi root enclosure meets a knot; no single C2 piece certified',
          derivatives_certified=False,classification_PASS=True)
    assert all(nodes[d][0]<u[d]*left<u[d]*right<nodes[d][-1] for d in range(2))
    margin=min(min(abs(c-left),abs(c-right)) for c in cuts)
    ns=[Jet.variable(Ns[i],i) for i in range(2)];t=Jet.variable(I(left,right),2)
    mass=ns[0]+ns[1];uu=[v/mass for v in ns];sigma=[v*t for v in uu]
    F=tensor(f,*sigma)
    fx=tensor([[i*f[i][j] for j in range(4)] for i in range(1,4)],*sigma)
    fy=tensor([[j*f[i][j] for j in range(1,4)] for i in range(4)],*sigma)
    psi1=(t*(uu[0]*fx+uu[1]*fy)-F)/(t*t)
    assert not psi1.v.lo<=0<=psi1.v.hi
    axes=[audit.hermite_axis(nodes[d],Q(1),u[d]*xe)[0] for d in range(2)]
    axisjets=[[polynomial(c,sigma[d]) for c in axes[d]] for d in range(2)]
    lam=[axisjets[0][i]*axisjets[1][j] for j in range(5) for i in range(5)]
    q=[v/(2*mass*psi1) for v in lam]
    phi=[I(Q(v[0]),Q(v[1])) for v in rec['phi_intervals_exact']]
    G=t-mass/V-sum((qk*ph for qk,ph in zip(q,phi)),Jet(0))
    gt=G.g[2];assert gt.lo>0,(pid,'Jacobian',gt.bounds())
    gp=G.g[:2]+[-v.v for v in q];gpt=[G.h[i][2] for i in range(2)]+[-v.g[2] for v in q]
    rg=[-v/gt for v in gp]
    def gab(i,j):
        if i<2 and j<2:return G.h[i][j]
        if i>=2 and j>=2:return I(0)
        return -q[max(i,j)-2].g[min(i,j)]
    rh=[[I(0) for _ in gp] for _ in gp]
    for i in range(27):
        for j in range(i,27):
            rh[i][j]=-(gab(i,j)+gpt[i]*rg[j]+gpt[j]*rg[i]+G.h[2][2]*rg[i]*rg[j])/gt
            rh[j][i]=rh[i][j]
    E=mass*F/t
    def ei(i):return E.g[i] if i<2 else I(0)
    def eit(i):return E.h[i][2] if i<2 else I(0)
    eg=[ei(i)+E.g[2]*rg[i] for i in range(27)]
    eh=[[I(0) for _ in gp] for _ in gp]
    for i in range(27):
        for j in range(i,27):
            base=E.h[i][j] if i<2 and j<2 else I(0)
            eh[i][j]=base+eit(i)*rg[j]+eit(j)*rg[i]+E.h[2][2]*rg[i]*rg[j]+E.g[2]*rh[i][j]
            eh[j][i]=eh[i][j]
    assert all(rh[i][j].bounds()==rh[j][i].bounds() and eh[i][j].bounds()==eh[j][i].bounds()
               for i in range(27) for j in range(27))
    return dict(point=pid,status='regular_local_C2',point_sha256=rec['point_sha256'],raw_sha256=sha256(rp.read_bytes()).hexdigest(),
      root_interval_exact=list(map(str,(left,right))),knot_distance_lower_exact=str(margin),
      spline_cell=list(map(int,cells)),G_t=gt.bounds(),psi1=psi1.v.bounds(),
      root_gradient=[v.bounds() for v in rg],root_hessian=[[v.bounds() for v in row] for row in rh],
      energy_gradient=[v.bounds() for v in eg],energy_hessian=[[v.bounds() for v in row] for row in eh],
      derivatives_certified=True,classification_PASS=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--points');ap.add_argument('--output',type=Path)
    args=ap.parse_args();source=DATA/'scrda_direct_phi_100.json';prior=json.loads(source.read_text())
    assert prior['PASS'] and len(prior['results'])==100
    pkg=Path(prior['package']);ids=args.points.split(',') if args.points else [r['point'] for r in prior['results']]
    assert len(ids)==len(set(ids)) and set(ids)<=set(r['point'] for r in prior['results'])
    results=[]
    for rec in prior['results']:
        if rec['point'] not in ids:continue
        out=certify(rec,pkg);results.append(out);print(out['point']+': '+out['status'],flush=True)
    report=dict(direct_certificate_sha256=sha256(source.read_bytes()).hexdigest(),
      script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),interval_fraction_bits=192,
      coordinates=['N_CH4','N_CO2']+[f'Phi_{i}' for i in range(25)],
      scope='Exact discrete local branch and reduced energy; fixed volume, nodes, tables and kernels; no optimizer/FP derivative error bound',
      regular_points=sum(r['status']=='regular_local_C2' for r in results),
      knot_unresolved_points=sum(r['status']=='knot_intersection_unresolved' for r in results),
      results=results,classification_PASS=len(results)==len(ids),
      all_requested_derivatives_certified=all(r['derivatives_certified'] for r in results))
    if args.output:
        payload=(json.dumps(report,separators=(',',':'))+'\n').encode()
        if args.output.suffix=='.gz':args.output.write_bytes(gzip.compress(payload,mtime=0))
        else:args.output.write_bytes(payload)
    print(f"{report['regular_points']} regular C2 certificates; {report['knot_unresolved_points']} knot cases explicitly excluded; classification PASS")

if __name__=='__main__':main()
