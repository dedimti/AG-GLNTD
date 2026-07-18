"""
ag_glntd.py -- AG-GLNTD reference implementation.

Recovered verbatim from AG_GLNTD_experiments.ipynb (Google Drive, 2 July 2026),
the notebook in which the model used for the reported results is defined. Cells
[1] Setup, [2] Config, [3] Loader + metrics and [4] Core method are reproduced
here unchanged; only the Colab drive mount has been dropped and DATA_DIR made
configurable via the MVC_DATA_DIR environment variable.

Model
-----
    min_{H>=0, U_v>=0}   (1/V) sum_v || X_v^T - U_v (Z H)^T ||_F^2
                       + beta  * Tr(H^T M~ H)
                       + gamma * || H^T H - I ||_F^2

    Z    anchor graph: Gaussian kernel over the 5 nearest k-means anchors,
         row-normalised                                        (anchor_full)
    M~   (cs^T cs) / n - Z^T Z,  cs = column sums of Z
         negative semi-definite, so the global term is concave
    eta  damping factor of the convex-combination update:
         H <- (1 - eta) H + eta * H_multiplicative            (Eq. 10)

Reproducing the paper
---------------------
    from ag_glntd import ag_glntd, evalB, load_dataset, BEST
    views, labels = load_dataset("handwritten")
    m, beta, gamma = BEST["handwritten"]
    B = ag_glntd(views, k=10, m=m, beta=beta, gamma=gamma, seed=100)
    acc, nmi, ari = evalB(B, labels, 10, 100)

See run_experiments.py for the full ten-seed protocol of Tables 4-7.
"""
import os, gc, itertools, time, warnings
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.sparse import issparse
from scipy.linalg import svd as scipy_svd
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from scipy.optimize import linear_sum_assignment

warnings.filterwarnings("ignore")

EPS = 1e-10
DTYPE = np.float32
ETA = 0.5
MAX_ITER = 150
N_SEED = 10
SEED0 = 100

DATA_DIR = os.environ.get("MVC_DATA_DIR", "datasets")

CORE = ["Caltech101-7", "Caltech101-20", "handwritten"]
EXTRA = ["Reuters", "Caltech101-all"]

# cross-validated hyperparameters (m, beta, gamma) -- Table 4, all five rows
BEST = {
    "Caltech101-7":  (200, 0.1, 10.0),
    "Caltech101-20": (200, 0.1, 0.01),
    "handwritten":   (100, 1.0, 10.0),
    "Reuters":       (50, 1.0, 1.0),
    "Caltech101-all": (200, 0.1, 10.0),
}

def list_datasets():
    found=[]
    for ds in CORE+EXTRA:
        if os.path.exists(os.path.join(DATA_DIR,ds+'.mat')): found.append(ds)
    return found

def load_dataset(ds, svd_dim=500):
    mat=loadmat(os.path.join(DATA_DIR,ds+'.mat'))
    lk=next((k for k in('Y','gt','y','label','labels','truth') if k in mat),None)
    labels=np.asarray(mat[lk]).ravel().astype(int)
    vk=next((k for k in('X','data','fea','features') if k in mat),None)
    raw=mat[vk]; n=len(labels); views=[]
    cells=raw.ravel() if raw.dtype==object else [raw]
    for v in cells:
        v=v[0] if (isinstance(v,np.ndarray) and v.dtype==object) else v
        if issparse(v):
            v=(TruncatedSVD(min(svd_dim,v.shape[1]-1),random_state=0).fit_transform(v) if v.shape[1]>svd_dim else v.toarray())
        v=np.asarray(v,dtype=DTYPE)
        if v.shape[0]!=n and v.shape[1]==n: v=v.T
        # hemat RAM: reduksi dimensi sangat besar
        if v.shape[1]>svd_dim:
            v=TruncatedSVD(svd_dim,random_state=0).fit_transform(v).astype(DTYPE)
        views.append(normalize(v,axis=0).astype(DTYPE)); del v; gc.collect()
    return views,labels


def clustering_acc(yt,yp):
    yt=yt-yt.min(); D=int(max(yp.max(),yt.max()))+1; w=np.zeros((D,D),int)
    for i in range(yp.size): w[yp[i],yt[i]]+=1
    r,cc=linear_sum_assignment(-w); return w[r,cc].sum()/yp.size

def evalB(B,labels,k,seed):
    pred=KMeans(n_clusters=k,n_init=10,random_state=seed).fit_predict(B)
    return clustering_acc(labels,pred),normalized_mutual_info_score(labels,pred),adjusted_rand_score(labels,pred)

def nndsvd(M,r,seed=0):
    M=np.ascontiguousarray(M,dtype=np.float64)
    try: U,S,Vt=scipy_svd(M,full_matrices=False)
    except Exception:
        rng=np.random.RandomState(seed); return np.abs(rng.rand(M.shape[0],r)).astype(DTYPE)
    rr=min(r,len(S)); W=np.zeros((M.shape[0],r))
    if rr>=1: W[:,0]=np.sqrt(S[0])*np.abs(U[:,0])
    for j in range(1,rr):
        u=U[:,j]; up,un=np.maximum(u,0),np.maximum(-u,0)
        W[:,j]=np.sqrt(S[j])*(up if np.linalg.norm(up)>=np.linalg.norm(un) else un)
    if rr<r:
        rng=np.random.RandomState(seed); W[:,rr:]=0.01*np.abs(rng.rand(M.shape[0],r-rr))
    W[W<EPS]=EPS; return W.astype(DTYPE)

def anchor_full(views,m,seed=0,big=False):
    Xc=np.concatenate(views,axis=1).astype(DTYPE); n=Xc.shape[0]; m=min(m,n-1)
    KM=MiniBatchKMeans(m,random_state=seed,n_init=3,batch_size=min(2048,n)) if (big or n>5000) else KMeans(m,n_init=10,max_iter=300,random_state=seed)
    A=KM.fit(Xc).cluster_centers_.astype(DTYPE)
    nn=NearestNeighbors(n_neighbors=min(5,m)).fit(A); dist,idx=nn.kneighbors(Xc)
    sigma=np.mean(dist[:,-1])+1e-12; Z=np.zeros((n,m),dtype=DTYPE)
    r=np.repeat(np.arange(n),idx.shape[1]); Z[r,idx.ravel()]=np.exp(-(dist**2)/(2*sigma**2)).ravel()
    Z/=(Z.sum(1,keepdims=True)+1e-12); del Xc,A,dist,idx; gc.collect(); return Z

def ag_glntd(views,k,m,beta,gamma,eta=ETA,seed=0,max_iter=MAX_ITER,use_global=True,use_orth=True,big=False):
    Z=anchor_full(views,m,seed,big=big); m=Z.shape[1]
    cs=Z.sum(0,keepdims=True); Mt=(cs.T@cs)/Z.shape[0]-(Z.T@Z)
    Mp=np.maximum(Mt,0); Mn=np.maximum(-Mt,0); ZtZ=(Z.T@Z).astype(DTYPE)
    H=nndsvd(ZtZ,k,seed); Xt=[v.T.copy() for v in views]; B0=Z@H
    U=[nndsvd(Xt[i]@B0,k,seed) for i in range(len(Xt))]; del B0; gc.collect()
    for _ in range(max_iter):
        B=Z@H; BtB=B.T@B
        for i in range(len(Xt)):
            ratio=(Xt[i]@B)/(U[i]@BtB+EPS); U[i]=(1-eta)*U[i]+eta*(U[i]*ratio)
        num=np.zeros_like(H); den=np.zeros_like(H)
        for i in range(len(Xt)):
            num+=Z.T@(Xt[i].T@U[i])/len(Xt); den+=ZtZ@H@(U[i].T@U[i])/len(Xt)
        HtH=H.T@H
        if use_global: num+=beta*(Mn@H); den+=beta*(Mp@H)
        if use_orth: num+=2*gamma*H; den+=2*gamma*(H@HtH)
        ratio=num/(den+EPS); H=(1-eta)*H+eta*(H*ratio); H=np.maximum(H,0)
    B=Z@H
    if not np.isfinite(B).all(): B=np.nan_to_num(B)
    del Z,Mt,Mp,Mn,ZtZ,Xt,U; gc.collect(); return B