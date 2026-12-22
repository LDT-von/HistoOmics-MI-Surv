"""On-host aggregation for the two mechanism plates. No patient rows leave memory."""
def block(x, ii, jj):
    n = len(ii)
    check(x.shape==(n,n) and n%4==0, 'block size')
    y=x[np.ix_(ii,jj)].reshape(n//4,4,n//4,4).mean(axis=(1,3))
    check(abs(y.mean()-x.mean())<1e-9,'mean preserved')
    return y.tolist()


def order(x):
    from scipy.cluster.hierarchy import linkage, leaves_list
    # Order *only* by input target. No output fitting and no outcome dependence.
    return leaves_list(linkage(x,method="average",metric="euclidean",optimal_ordering=True))


def energy_map(x):
    stats,d=anova(x)
    y=np.square(d).sum(-1)/stats["variance"]
    check(abs(stats["wr"]-y.mean())<1e-10,'energy accounting')
    return y


def summarize_maps(features, full, off, grids, k):
    n=len(features)
    scale=math.sqrt(n*(n-1))
    ix=np.triu_indices(n,1)
    rng=np.random.default_rng([SEED,99,k])
    perm=rng.permutation(n)
    maps={}
    for b,z in zip('FWRS',np.split(features,4,axis=1),strict=True):
        target=off[b]
        x=unit(ucenter(gram(z)))
        sh=x[np.ix_(perm,perm)]
        ids=order(target)
        def grouped(m):
            v=np.array(block(scale*m,ids,ids))
            np.fill_diagonal(v,0.)
            return v.tolist()
        def hist(m):
            # All pairs included. Values outside the display range enter outer bins.
            return np.histogram2d(np.clip(scale*target[ix],-3,3),np.clip(scale*m[ix],-3,3),
                    bins=60,range=((-3,3),(-3,3)))[0].astype(int).tolist()
        maps[b]=dict(target=grouped(target),cls=grouped(x),shuffle=grouped(sh),
                     hist=hist(x),sh_hist=hist(sh),u=inner(x,target),
                     shuffle_u=inner(sh,target),full=inner(gram(z),full[b]))
    ii,jj=order(off['W']),order(off['R'])
    # 4 WSI x 4 RNA. Same two orders for every response level.
    grid={label:block(matrix,ii,jj) for label,matrix in grids.items()}
    return dict(relations=maps,grid=grid)


def test_maps():
    rng=np.random.default_rng(SEED)
    n=76
    mu,sd,x=[rng.normal(size=(n,d)) for d in (18,18,23)]
    ff,oo=targets(mu,abs(sd),x)
    g=energy_map(np.multiply.outer(mu[:,0],x[:,0])[:,:,None])
    check(abs(g.mean()-1)<.2,'synthetic cross')
    m=summarize_maps(rng.normal(size=(n,44)),ff,oo,dict(S=g),0)
    check(np.array(m["grid"]["S"]).shape==(19,19),'grouped grid')
    check(abs(np.mean(m["grid"]["S"])-np.mean(g))<1e-10,'grouped mean')
    check(all(np.sum(a["hist"])==2850 and np.sum(a["sh_hist"])==2850 for a in m['relations'].values()),'pairs')
    return 'ok'


def collect(s,torch,model,k,bags,rna,full,g):
    dev=torch.device("cuda:0")
    val=[s.base.RealBag(b[0]) for b in bags]
    z=s.v.miib.encode_probe_features(model,val,rna.cpu(),dict(patch_chunk_size=4096),dev).numpy()
    sd,mu=zip(*(torch.std_mean(b[0],0,unbiased=False) for b in bags))
    ref,off=targets(torch.stack(mu).cpu().numpy().astype(float),torch.stack(sd).cpu().numpy().astype(float),
                    rna.cpu().numpy().astype(float))
    check(np.max(abs(full['S']-ref['S']))<1e-9,'target mismatch')
    g["figures"]=summarize_maps(z.astype(float),ref,off,g.pop("_internal_only"),k)
