"""Factorial diagnostics at a fixed encoder, no optimization or external tests."""
if "decompose" not in globals():
    from geometry_study import *
    from kernel_identity import product_identity, verify_identity
    from frozen_blca import digest, runtime, read_csv


def anova(values):
    # Rows index WSI, columns index RNA. Empirical uniform product distribution.
    a = np.asarray(values, dtype=np.float64)
    a = a - a.mean((0,1), keepdims=True)
    x = a.mean(1,keepdims=True)
    y = a.mean(0,keepdims=True)
    d = a-x-y
    energy = lambda v: float((v*v).sum()/(v.shape[0]*v.shape[1]))
    e = energy(a)
    check(e > 1e-18 and np.isfinite(e), "zero total variance")
    result = dict(w=energy(x)/e, r=energy(y)/e, wr=energy(d)/e)
    check(abs(sum(result.values())-1) < 1e-10, "ANOVA")
    result["variance"] = e
    result["wr_variance"] = energy(d)
    return result, d


def summary_by_head(pool, path, genes, torch):
    # Split the exact CLS-only attention into two softmax partitions.
    # The constant CLS token is counted once, with the WSI partition.
    from torch.nn import functional as fn
    a = pool.attention
    check(a.query_length==1,"unexpected queries")
    hd = a.head_dim
    def pack(tokens):
        normalized = pool.before_attention(tokens)
        qkv = fn.linear(normalized.float(),a.in_proj_weight,a.in_proj_bias)
        q,k,v = [t.reshape(len(tokens),-1,a.heads,hd).transpose(1,2)
                 for t in qkv.chunk(3,-1)]
        log = (q[:,:,:1] @ k.transpose(-2,-1)) * math.sqrt(1./hd)
        return log.squeeze(2),v

    xmean, ymean, logx, logy = [], [], [], []
    max_conditional_error, max_change = 0.,0.
    for i, bag in enumerate(path):
        xval = bag + 0.
        lx,vx = pack(torch.cat([pool.cls,xval],1))
        ly,vy = pack(torch.cat([pool.cls,genes[i:i+1]],1))
        ly,vy = ly[:,:,1:],vy[:,:,1:,:]
        logx.append(lx.logsumexp(-1))
        logy.append(ly.logsumexp(-1))
        xmean.append((lx.softmax(-1).unsqueeze(-2) @ vx).squeeze(2))
        ymean.append((ly.softmax(-1).unsqueeze(-2) @ vy).squeeze(2))
        if i < min(len(path),8):
            # Swap RNA and compare the conditional distribution within WSI, per head.
            ly2 = pack(torch.cat([pool.cls,genes[(i+1)%len(path)].unsqueeze(0)],1))[0][:,:,1:]
            def weights(l):
                z = torch.cat([lx,l],-1).softmax(-1)[:,:,1:lx.shape[-1]]
                return z/z.sum(-1,keepdim=True),z.sum(-1)
            a1,b1=weights(ly)
            a2,b2=weights(ly2)
            max_conditional_error = max(max_conditional_error,(a1-a2).abs().max().item())
            max_change = max(max_change,(b1-b2).abs().max().item())
    lx,ly = torch.cat(logx),torch.cat(logy)
    gate = (ly[None,:,:] - lx[:,None,:]).sigmoid()
    avg = torch.cat(xmean)[:,None,:,:]*(1-gate.unsqueeze(-1)) + torch.cat(ymean)[None,:,:,:]*gate.unsqueeze(-1)
    n = len(path)
    attended = a.out_proj(avg.reshape(n*n,1,a.width))
    cls = (pool.cls+attended)[:,0]
    activation = pool.fc(pool.before_mlp(cls))
    cls = pool.output_norm(cls+pool.projection(activation*torch.sigmoid(1.702*activation)))
    return cls.reshape(n,n,a.width), dict(kernel_error=max_conditional_error,
                example_mass_change=max_change, rna_mass=float(gate.double().mean()),
                head_means=gate.double().mean((0,1)).tolist())


def diagnostics(model, raws, rna, torch, coef, timescale):
    # float32 inference for the grid, excluding mixed-precision rounding as an
    # artificial interaction source. Validate against direct float32 forward calls.
    path = [x+model.path_type for x in raws]
    genes = model.rna_input(rna)
    n = len(raws)
    fs = {}
    for b,pool in [('F',model.fusion),('S',model.synergy)]:
        fs[b] = summary_by_head(pool,path,genes,torch)
    err = 0.
    single = []
    for i in range(n):
        full = model.four_cls([raws[i]],rna[i:i+1])
        f,w,r,s = full.chunk(4,dim=-1)
        single.append(torch.cat([w,r],dim=-1))
        for b,actual in (("F",f),("S",s)):
            err = max(err,(fs[b][0][i,i] - actual).abs().max().item())
        j = (i+1)%n
        for b,pool in [('F',model.fusion),('S',model.synergy)]:
            direct = pool(torch.cat([path[i],genes[j:j+1]],1))
            err = max(err,(fs[b][0][i,j] - direct).abs().max().item())
    check(err < 1e-4, "direct FP32 grid mismatch")
    ww,rr = torch.cat(single).chunk(2,dim=-1)
    parts = [fs["F"][0],ww[:,None,:],rr[None,:,:],fs["S"][0]]
    result=dict(fp32_max_error=err)
    logits = []
    for b, block, weights in zip("FWRS",parts,np.split(coef,4),strict=True):
        a = block.cpu().numpy()
        ll = a.astype(float)@weights
        logits.append(ll)
        if b in "FS":
            result[b] = dict(cls=anova(a)[0], attn=fs[b][1])
    # Project in logit space before the nonlinear hazard/survival transform.
    total = sum(logits) + timescale
    result["logits"], dint = anova(total)
    for idx,b in [(0,"F"),(3,"S")]:
        local, diff = anova(logits[idx])
        result[b]["logits"] = local
        result[b]["wr_share"] = inner(dint,diff)/inner(dint,dint) if inner(dint,dint)>1e-18 else None
        result[b]["wr_over_total"] = local["wr_variance"]/result["logits"]["variance"]
    fpart = anova(logits[0])[1]
    spart = anova(logits[3])[1]
    check(np.max(np.abs(dint-fpart-spart)) < 1e-10, "decomposition of head")
    result["interaction_cross_term"] = 2*inner(fpart,spart)/(n*n*result["logits"]["variance"])
    h = 1/(1+np.exp(-np.clip(total,-600,600)))
    risk = -np.cumprod(1-h,axis=-1).sum(-1)
    result["risk"] = anova(risk)[0]
    check(max(result[b]["attn"]["kernel_error"] for b in "FS")<2e-6,"patch invariance")
    return result,np.diag(risk)


def grid_tests(s,torch):
    rng = np.random.default_rng(SEED)
    x = np.tile([-1.,1.],8)
    y = np.tile([-1.,-1.,1.,1.],4)
    check(anova(x[:,None]+y[None,:])[0]["wr"]==0, "additive")
    check(anova(x[:,None]*y[None,:])[0]["wr"]==1, "XOR")
    check(abs(anova(2*x[:,None]+y[None,:]+x[:,None]*y[None,:])[0]["wr"]-1/6)<1e-12, "mixed")
    torch.manual_seed(13)
    with torch.no_grad():
        model=s.SharedMIIB(width=32, rna_dim=47, heads=8).eval().requires_grad_(False)
        bags=[torch.randn(1,j,32) for j in [1,3,15,32,47,63,90,131]]
        rna = torch.randn(len(bags),47)
        coef = rng.normal(size=(128,4))
        bias = rng.normal(size=4)
        z,diag = diagnostics(model,bags,rna,torch,coef,bias)
        direct = np.empty((len(bags),len(bags),128))
        for i,bag in enumerate(bags):
            for j,vec in enumerate(rna):
                direct[i,j]=model.four_cls([bag],vec[None]).numpy()[0]
        exact=anova(direct@coef+bias)[0]
        check(abs(z['logits']['wr']-exact['wr'])<1e-6,"full grid reference")
        check(abs(z["F"]["wr_share"]+z["S"]["wr_share"]-1)<1e-9,"shares")
        check(np.max(abs(diag+np.cumprod(1/(1+np.exp((direct@coef+bias)[np.arange(8),np.arange(8)])),axis=1).sum(1)))<1e-4,"diag")
    return dict(identity=verify_identity(),full_grid=64,method_error=z["fp32_max_error"])


def run_grid():
    import subprocess
    test = sys.argv[1]=="--synthetic"
    check(test or sys.argv[1:]==["--crossed-blca"], "mode")
    root=Path("/data1/decur_runs")
    bundle=Path(sys.argv[2]) if test else root/"dispatch_u2w5_native5f01"/(APP+".pyz")
    s,torch=runtime(bundle)
    import u2
    tests=grid_tests(s,torch)
    if test:
        print(json.dumps(tests))
        return
    free=lambda: not subprocess.check_output(["nvidia-smi","-i","0","--query-compute-apps=pid",
                                              "--format=csv,noheader"]).strip()
    check(free(), "other GPU users")
    base = root/APP/"blca"
    ip=base/"inputs"
    checked=json.loads((ip/"checked.json").read_text())
    records=[]
    for k in range(5):
        f=base/f"fold{k}"
        mf=ip/f"fold{k}"/"manifest.csv"
        report=json.loads((f/"report.json").read_text())
        key=report["key"]
        check(key==checked[k] and key["config"]==s.CONFIG and key["fold"]==k and
              key["cancer"]=="blca" and key["bundle"]==SHA and key["torch"]==str(torch.__version__)
              and digest(mf)==key["input_files"][0], "wrong source")
        names=("encoder_e60.pt","rna_scaler.pt","e60_four.npz","e60_validation.csv")
        hashes = {p:digest(f/p) for p in names}
        check(all(v==report["files"][p] for p,v in hashes.items()),"hash")
        records.append((f,mf,hashes,key))
    cohort=s.base.load_stream_manifest(records[0][1],"single_view",include_test=False)
    seen=set()
    try:
        byid={i:b for part in cohort.values() for i,b in zip(part['ids'],part['bags'],strict=True)}
        check(len(byid)==380 and free(),"roster or GPU")
        dev=torch.device('cuda:0')
        check('5090' in torch.cuda.get_device_name(0) and torch.cuda.mem_get_info(0)[0]>10*1024**3, "resources")
        folds=[]
        with torch.no_grad():
            for k,(f,mf,hashes,key) in enumerate(records):
                d=u2.fold_data(read_csv(mf),byid)
                check(s.base.stream_cohort_fingerprint(d,'single_view')==key['data'], "data")
                v=d['val']
                check(len(v['ids'])==76 and not seen.intersection(v['ids']),"split")
                seen.update(v['ids'])
                state=torch.load(f/"encoder_e60.pt",map_location="cpu",weights_only=True)
                check(state["epoch"]==60 and state['model_kwargs']==dict(width=1536,rna_dim=17025,heads=8),"epoch")
                model=s.SharedMIIB(**state['model_kwargs'])
                model.load_state_dict(state['model_state'],strict=True)
                model.to(dev).eval().requires_grad_(False)
                scaler=torch.load(f/"rna_scaler.pt",map_location="cpu",weights_only=True)
                rna=s.base.transform_rna(v["rna"],scaler).to(dev)
                bags=[s.read_rows(src,s.indices(src.n_patches,i,None),dev)[None] for i,src in enumerate(v['bags'])]
                with np.load(f/"e60_four.npz",allow_pickle=False) as h:
                    check(tuple(h['keys'])==s.n.r.v.sr.CLS,"order")
                    weights=h['coef'] * h['scale'][:,None]
                    bias=h['bias']-h['center']@weights
                g,diag=diagnostics(model,bags,rna,torch,weights,bias)
                old=read_csv(f/"e60_validation.csv")
                check(v["ids"]==[r["patient_id"] for r in old],"order")
                ref=np.array([float(r["risk"]) for r in old])
                g['native_bf16_max_risk_difference']=float(abs(diag-ref).max())
                g['native_bf16_mean_risk_difference']=float(abs(diag-ref).mean())
                # Compare direct residualized targets to the independent geometry audit.
                sd,mu=zip(*(torch.std_mean(x[0],0,unbiased=False) for x in bags))
                full,_=targets(torch.stack(mu).cpu().numpy(),torch.stack(sd).cpu().numpy(),
                               rna.cpu().numpy().astype(float))
                g['identity']=product_identity(full['W'],full['R'])
                folds.append(dict(fold=k,grid=76*76,hashes=hashes,manifest=digest(mf),**g))
                del model,bags,state,rna
                torch.cuda.empty_cache()
                print("grid OK",k,file=sys.stderr,flush=True)
        check(len(seen)==380,"coverage")
        print(json.dumps(dict(package=SHA,epoch=60,precision="float32",torch=str(torch.__version__),
                              numpy=np.__version__,checks=tests,folds=folds,
                              peak_allocated=torch.cuda.max_memory_allocated()),allow_nan=False))
    finally:
        s.base.close(cohort)


if __name__=="__main__":
    try:
        run_grid()
    except Exception as exc:
        import traceback
        print(type(exc).__name__,[(t.name,t.lineno) for t in traceback.extract_tb(exc.__traceback__)[-6:]],
              file=sys.stderr)
        raise SystemExit(1)
