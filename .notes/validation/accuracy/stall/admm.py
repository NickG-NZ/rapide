"""Scratch port of rapide/maximal/admm.hpp for offline study of stalled problems."""
import sys, numpy as np
def load(path):
    L=open(path).read().splitlines(); nb,nc=map(int,L[0].split()[:2]); mu=float(L[0].split()[2]); n=nb+3*nc
    W=np.array([l.split() for l in L[1:1+n]],float); rhs=np.array(L[1+n].split(),float); gaps=np.array(L[2+n].split(),float)
    return nb,nc,mu,W,rhs,gaps
def cone(v,mu):
    t=np.hypot(v[1],v[2])
    if v[0]>=0 and t<=mu*v[0]: return v
    n=(v[0]+mu*t)/(1+mu*mu)
    if n<=0: return np.zeros(3)
    return np.array([n,mu*n/t*v[1],mu*n/t*v[2]])
def errors(W,rhs,p,nb,nc,mu,coulomb):
    r=W@p-rhs; feas=np.abs(r[:nb]).max() if nb else 0; comp=fric=0
    for i in range(nc):
        o=nb+3*i; v=r[o:o+3].copy(); imp=p[o:o+3]
        if coulomb: v[0]+=mu*np.hypot(v[1],v[2])
        feas=max(feas,mu*np.hypot(v[1],v[2])-v[0]); comp=max(comp,abs(imp@v)); fric=max(fric,np.abs(imp-cone(imp-v,mu)).max())
    return feas,comp,fric
def admm(W,rhs,nb,nc,mu,coulomb=True,rho=.03,iters=20000,adapt=True,log=None,prox=1e-6):
    n=len(rhs); scale=1/np.sqrt(np.diag(W)).copy()
    for i in range(nc):
        o=nb+3*i; scale[o:o+3]=1/np.sqrt(np.diag(W)[o:o+3].max())
    H=scale[:,None]*W*scale[None,:]; b=scale*rhs
    x=np.zeros(n); z=x.copy(); u=x.copy(); K=np.linalg.inv(H+(rho+prox)*np.eye(n)); hist=[]
    for it in range(1,iters+1):
        prev=z.copy(); c=np.zeros(n)
        if coulomb:
            for i in range(nc):
                o=nb+3*i; c[o]=mu*rho*np.hypot(u[o+1],u[o+2])
        x=K@(b-c+prox*x+rho*(z-u)); z=x+u
        for i in range(nc):
            o=nb+3*i; z[o:o+3]=cone(z[o:o+3],mu)
        u+=x-z; p=scale*z
        pe=np.abs(scale*(x-z)).max(); de=np.abs(rho*(z-prev)/scale).max(); fe,ce,fr=errors(W,rhs,p,nb,nc,mu,coulomb)
        worst=max(pe,de,fe,ce,fr); hist.append((it,pe,de,fe,ce,fr,rho))
        if log and it in log: print(f'   it {it:6d} primal {pe:.1e} dual {de:.1e} feas {fe:.1e} compl {ce:.1e} fric {fr:.1e} rho {rho:.1e}')
        if worst<=1e-8: return p,it,hist
        if adapt and it%25==0:
            rp=np.abs(x-z).max(); rd=rho*np.abs(z-prev).max(); new=rho
            if rp>10*rd: new=min(2*rho,1e8)
            elif rd>10*rp: new=max(rho/2,1e-8)
            if new!=rho: u*=rho/new; rho=new; K=np.linalg.inv(H+(rho+prox)*np.eye(n))
    return p,iters,hist
if __name__=='__main__':
    nb,nc,mu,W,rhs,gaps=load(sys.argv[1]); n=len(rhs)
    ev=np.linalg.eigvalsh(W); print(f'{sys.argv[1]}: joint rows {nb}, contacts {nc}, mu {mu}; W eig min {ev[0]:.2e} max {ev[-1]:.2e}; rank {np.linalg.matrix_rank(W,tol=1e-9*ev[-1])}/{n}')
    print('  gaps [mm]',np.round(1e3*gaps,4)); print('  normal rhs [m/s]',np.round(rhs[nb::3],4),' tangential rhs',np.round(rhs[nb+1::3],4),np.round(rhs[nb+2::3],4))
    for name,kw in [('Coulomb NCP, adaptive rho (Rapide CPU)',dict(coulomb=True)),('convex cone, adaptive rho',dict(coulomb=False)),('Coulomb, fixed rho=1',dict(coulomb=True,rho=1,adapt=False)),('Coulomb, fixed rho=.03',dict(coulomb=True,adapt=False))]:
        print(' ',name); p,it,h=admm(W,rhs,nb,nc,mu,log={10,50,200,1000,2000,5000,20000},iters=20000,**kw)
        print(f'   stopped at {it}; normal impulses {np.round(p[nb::3],6)}; tangential |t| {np.round(np.hypot(p[nb+1::3],p[nb+2::3]),6)}; mu*n {np.round(mu*p[nb::3],6)}')
        r=W@p-rhs; print('   post-solve normal vel',np.round(r[nb::3],6),'tangential speed',np.round(np.hypot(r[nb+1::3],r[nb+2::3]),6))
