"""Run here with Python 3, NumPy and Matplotlib. No data inputs."""
import os
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
os.environ['MPLCONFIGDIR']=str(Path('.work/mpl').resolve())
os.environ['XDG_CACHE_HOME']=str(Path('.work/cache').resolve())
import numpy as np
import matplotlib
matplotlib.use('pdf')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.linewidth':0.6,'pdf.fonttype':42,
                     'font.family':'DejaVu Serif','mathtext.fontset':'dejavuserif'})
blue,red,gray='#104e73','#af451a','#667680'
out=Path('figures')
out.mkdir(exist_ok=True)
rng=np.random.default_rng(156)
def save(name,header,data):
    np.savetxt(out/(name+'.csv'),data,delimiter=',',header=header,comments='',fmt='%.13g')
def finish(fig,name):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.04,metadata={'CreationDate':None})
    plt.close(fig)
def shift(n,t):
    u=np.roll(np.eye(n,dtype=complex),1,axis=0)
    u[0,-1]=np.exp(1j*t)
    return u
def planar(u,v):
    return (np.kron((u-u.conj().T)/(2j),[[0,1],[1,0]])+
            np.kron((v-v.conj().T)/(2j),[[0,-1j],[1j,0]])+
            np.kron((u+u.conj().T+v+v.conj().T)/2-np.eye(len(u)),np.diag([1,-1])))
def links(frames):
    phases=[]
    for axis in (0,1):
        m=np.einsum('...ki,...kj->...ij',frames.conj(),np.roll(frames,-1,axis=axis))
        # Determinant phases by batched elimination with partial pivoting.
        a=m.reshape(-1,*m.shape[-2:])
        b=np.arange(len(a))
        phase=np.ones(len(a),complex)
        for j in range(a.shape[-1]):
            r=j+abs(a[:,j:,j]).argmax(1)
            phase[r!=j]*=-1
            a[b,j],a[b,r]=a[b,r].copy(),a[b,j].copy()
            z=a[:,j,j]
            assert abs(z).min()>1e-10
            phase*=z/abs(z)
            a[:,j+1:,j+1:]-=(a[:,j+1:,j,None]/z[:,None,None])*a[:,None,j,j+1:]
        phase=phase.reshape(m.shape[:2])
        phases.append(phase)
    a,b=phases
    angle=-np.angle(a*np.roll(b,-1,0)/(np.roll(a,-1,1)*b))
    assert np.max(abs(angle))<np.pi*.9
    return angle
def magnetic():
    rows=[]
    for p,q in [(0,1),(1,43),(-1,43)]:
        for h in [11,19]:
            frames=[]
            spec=[]
            for i in range(h):
                line=[]
                for j in range(h):
                    v=np.diag(np.exp(2j*np.pi*(j/h+p*np.arange(q)/q)))
                    energies,f=np.linalg.eigh(planar(shift(q,2*np.pi*i/h),v))
                    line.append(f[:,energies<0])
                    spec.append([i,j,*energies])
                frames.append(line)
            e=np.array(spec)[:,2:]
            omega=links(np.array(frames))
            value=omega.sum()/(2*np.pi)
            rows.append([p,q,h,len(line[0][0]),abs(e).min(),value,abs(omega).max()])
            assert abs(value-1)<1e-8 and np.min(abs(e))>.5
            save('bands_%d_%d_%d'%(p,q,h),'i,j,'+','.join('E%d'%r for r in range(2*q)),spec)
            if p==1 and h==19:
                fig,ax=plt.subplots(1,2,figsize=(6.2,1.95),layout='constrained')
                for panel,sgn in zip(ax,[-1,1]):
                    levels=np.sort((sgn*e)[:,sgn*e[0]>0],axis=1)
                    ids=np.arange(1,levels.shape[1]+1)
                    panel.vlines(ids,levels.min(0),levels.max(0),color=gray)
                    panel.scatter(ids,levels.mean(0),s=6,color=blue if sgn<0 else red)
                    panel.axhspan(0,.5,color='#e2ecef')
                    panel.set(xlabel='Band within cluster',ylim=(0,3.18),title=('Negative' if sgn<0 else 'Positive')+' energies')
                ax[0].set_ylabel('Energy magnitude')
                finish(fig,'magnetic')
    save('magnetic','p,q,mesh,rank,gap_abs,C,max_angle',rows)
def sector():
    rows=[]
    maps=[]
    for label,j in [('a',1),('b',2),('c',-1)]:
        size=8*abs(j)
        ws=np.zeros((3,size,size),complex)
        for w in ws:
            for site in range(4):
                a=2*abs(j)
                z=rng.normal(size=(a,a))+1j*rng.normal(size=(a,a))
                z=z+z.conj().T
                sl=slice(site*a,(site+1)*a)
                w[sl,sl]=z/(80*np.linalg.norm(z,2))
        np.save(out/('W_'+label+'.npy'),ws)
        for h,N in [(11,40),(19,80)]:
            frames=[]
            for x in 2*np.pi*np.arange(h)/h:
                line=[]
                for y in 2*np.pi*np.arange(h)/h:
                    k=planar(np.kron(shift(2,x),np.eye(2)),np.kron(np.eye(2),shift(2,y)))
                    k=np.sign(j)*np.kron(k,np.eye(abs(j)))
                    lam,f=np.linalg.eigh(k)
                    m=np.eye(size)+k/8
                    initial=f[:,lam<0]
                    # Start at depth 3. Solve backwards, then append the clean tail.
                    blocks=[initial]
                    for w in ws[::-1]:
                        blocks.insert(0,np.linalg.solve(-m-w,blocks[0]))
                    for n in range(1,N):
                        blocks.append(initial*(-1-lam[lam<0]/8)**n)
                    line.append(np.linalg.qr(np.vstack(blocks),mode='reduced')[0])
                frames.append(line)
            ang=links(np.array(frames))
            c=ang.sum()/(2*np.pi)
            assert abs(c-j)<1e-8
            rows.append([j,h,N,c,abs(ang).max()])
            save('curvature_%s_%d'%(label,h),'i,j,minus_angle',
                 [[i,l,ang[i,l]] for i,l in np.ndindex(h,h)])
            if h==19: maps.append(ang)
    save('sectors','target,mesh,tail,C,max_angle',rows)
    fig,axes=plt.subplots(1,3,figsize=(6.35,2.07),layout='constrained')
    top=np.max(np.abs(maps))
    for ax,ang in zip(axes,maps):
        im=ax.imshow(ang.T,origin='lower',extent=(0,1,0,1),cmap='RdBu',vmin=-top,vmax=top,interpolation='nearest')
        ax.set(xticks=[0,.5,1],yticks=[0,.5,1],xlabel=r'$k_1/(2\pi)$',
               title=r'$C_{\rm mesh}=%+.0f$'%(ang.sum()/(2*np.pi)))
    axes[0].set_ylabel(r'$k_2/(2\pi)$')
    fig.colorbar(im,ax=axes,label='Signed angle (rad)',shrink=.83)
    finish(fig,'sectors')
def split():
    n=60
    d=np.eye(n,k=1)+.875*np.eye(n)
    rows=[]
    fig,axes=plt.subplots(1,2,figsize=(6.25,2.26),layout='constrained',sharey=True)
    for reverse,ax in enumerate(axes):
        for t in np.linspace(0,.09,61):
            a=np.block([[d,(1-reverse)*t*np.eye(n)],[reverse*t*np.eye(n),d.T]])
            u,s,vh=np.linalg.svd(a)
            for i in (-1,-2,-3):
                weight=sum((np.linalg.norm(u[r:r+n//2,i])**2+
                            np.linalg.norm(vh[i,r:r+n//2])**2)/2 for r in (0,n))
                rows.append([reverse,t,-i,s[i],weight])
        data=np.array([row for row in rows if row[0]==reverse])
        ax.axhline(0,color=gray,lw=.45)
        for sign in (-1,1):
            sc=ax.scatter(data[:,1],sign*data[:,3],c=data[:,4],s=5,cmap='coolwarm_r',vmin=0,vmax=1)
        ax.set(xlabel='Coupling',title=['Upper block','Reverse block'][reverse],ylim=(-.16,.16))
    axes[0].set_ylabel('Slab energy')
    fig.colorbar(sc,ax=axes,label='Near-wall weight',shrink=.86)
    save('split','reverse,t,order,singular_value,near_weight',rows)
    finish(fig,'split')
if __name__=='__main__':
    np.seterr(invalid='raise',divide='raise',over='raise')
    magnetic()
    sector()
    split()
