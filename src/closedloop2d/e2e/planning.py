"""Four-ray joint role/path policy, shared by BO and held-out simulations."""
from __future__ import annotations
import numpy as np
from .data import candidates,constant_speed_candidates
from ..protocol import synchronous_separation,bilinear

PLANNER_VERSION='joint_role_four_rays_v2'


def risk_fields(out,cfg):
    """Fixed physical scales preserve risk amplitude across sources and frames."""
    online=cfg['online'];h,w=cfg['data']['ny'],cfg['data']['nx']
    map_scale=float(online.get('map-risk-scale-db',10.))**2
    source_scale=float(online.get('source-risk-scale-m',50.))**2
    map_risk=np.clip(out['map_risk_db2'][0].detach().cpu().numpy()/map_scale,0,1)
    xy=out['source_xy'][0].detach().cpu().numpy()
    probability=out['existence_logits'][0].sigmoid().detach().cpu().numpy()
    source_risk=out['source_risk_m2'][0].detach().cpu().numpy()
    yy,xx=np.mgrid[:h,:w];fields=[]
    radius=online['source-region-radius-m']/cfg['data']['grid-spacing-m']
    for k in range(xy.shape[1]):
        center=xy[:,k,::-1]*np.array([h,w])-.5
        distance=(yy[None]-center[:,0,None,None])**2+(xx[None]-center[:,1,None,None])**2
        amplitude=np.clip(source_risk[:,k]/source_scale,0,1)*probability[:,k]
        field=np.exp(-distance/(2*radius**2))*amplitude[:,None,None]
        # A nonexistent source cannot compete for a tracker.
        if probability[1:,k].max()<=online.get('source-existence-threshold',.5):field[:]=0
        fields.append(field)
    return map_risk,np.asarray(fields,dtype=np.float32)


def sample_field(field,path):
    """Interpolate every 1-s prediction at each of the 30 sample times."""
    times=np.arange(1,len(path))*(len(field)-1)/(len(path)-1)
    lo=np.floor(times).astype(int);hi=np.minimum(lo+1,len(field)-1);weight=times-lo
    if np.issubdtype(path.dtype,np.integer):
        y,x=path[1:].T
        return (1-weight)*field[lo,y,x]+weight*field[hi,y,x]
    # Spatial interpolation is required by equal-speed diagonal flight.
    spatial=bilinear(field,path[1:]);j=np.arange(len(path)-1)
    return (1-weight)*spatial[lo,j]+weight*spatial[hi,j]


def joint_assignment(positions,valid,map_risk,source_fields,alpha,separation=4.,
                     coverage_discount=1.,max_nodes=2048,*,candidate_fn=None,include_hover=True):
    """Greedy marginal reservations with bounded backtracking on infeasibility.

    Each action is (UAV, role, cardinal ray). Higher-scoring actions reserve
    first. Failed branches try the next action; this is not a global solver.
    Roles returned as -1 for explorer, or the original source slot index.
    """
    fleet=len(positions);groups=[candidates(p,valid,headings=4) if candidate_fn is None else candidate_fn(p,valid) for p in positions]
    if include_hover:
        # Hover keeps the UAV over its endpoint for the whole window; it completes the
        # admissible set so that every decision has a feasible fallback.
        hovered=[]
        for p,g in zip(positions,groups):
            dtype=g[0].dtype if g else np.dtype(np.int32 if candidate_fn is None else np.float64)
            hover=np.repeat(np.asarray(p,dtype=dtype)[None],31,axis=0)
            hovered.append(list(g)+[hover])
        groups=hovered
    if any(not g for g in groups):raise ValueError('No safe 30-cell cardinal ray for a UAV')
    actions=[]
    active=[k for k,f in enumerate(source_fields) if np.any(f>0)]
    for u,paths in enumerate(groups):
        for direction,path in enumerate(paths):
            samples=sample_field(map_risk,path)
            actions.append((u,-1,direction,path,alpha*samples))
            for k in active:
                actions.append((u,k,direction,path,(1-alpha)*sample_field(source_fields[k],path)))
    # Cache pairwise synchronous safety once, outside the bounded search.
    safe={}
    for u,paths in enumerate(groups):
        for v in range(u):
            for i,p in enumerate(paths):
                for j,q in enumerate(groups[v]):safe[u,i,v,j]=synchronous_separation(p,q)>=separation
    def compatible(a,b):
        u,_,i,_,_=a;v,_,j,_,_=b
        return safe[u,i,v,j] if u>v else safe[v,j,u,i]
    nodes=0
    def search(selected,assigned,sources,covered):
        nonlocal nodes
        nodes+=1
        if nodes>max_nodes:return None
        if len(assigned)==fleet:return selected
        ranked=[]
        for action in actions:
            u,role,direction,path,samples=action
            if u in assigned or (role>=0 and role in sources):continue
            if not all(compatible(action,old) for old in selected):continue
            cells=np.rint(path[1:]).astype(int)
            duplicate=covered[cells[:,0],cells[:,1]]
            score=float(np.mean(samples*(1-coverage_discount*duplicate)))
            ranked.append((-score,u,role,direction,action))
        ranked.sort(key=lambda a:a[:4])
        # On backtracking keep a canonical choice of UAV for this depth;
        # retry its alternatives without enumerating UAV-order permutations.
        if not ranked:return None
        uid=ranked[0][1]
        for _,u,role,_,action in ranked:
            if u!=uid:continue
            visited=covered.copy();path=action[3];cells=np.rint(path[1:]).astype(int);visited[cells[:,0],cells[:,1]]=True
            result=search(selected+[action],assigned|{u},sources|({role} if role>=0 else set()),visited)
            if result is not None:return result
        return None
    selected=search([],set(),set(),np.zeros(valid.shape,bool))
    if selected is None:raise ValueError('No safe joint role/path assignment within search budget')
    dtype=np.int32 if candidate_fn is None else np.float64
    paths=np.empty((fleet,31,2),dtype);roles=np.full(fleet,-1,np.int32)
    for u,role,_,path,_ in selected:paths[u]=path;roles[u]=role
    return paths,roles


def plan_joint(out,positions,valid,cfg):
    maps,sources=risk_fields(out,cfg);o=cfg['online']
    headings=o.get('planner-headings',4)
    if headings not in (4,8):raise ValueError('planner-headings must be 4 or 8')
    return joint_assignment(positions,valid,maps,sources,o['risk-mix-alpha'],
        cfg['observations']['min-separation-m']/cfg['data']['grid-spacing-m'],
        o.get('coverage-discount',1.),o.get('assignment-max-nodes',2048),
        candidate_fn=constant_speed_candidates if headings==8 else None,
        include_hover=bool(o.get('planner-hover',True)))


def role_values(out,positions,cfg,policy):
    """Map-risk baselines and fault fallback; proposed policy uses plan_joint."""
    maps,_=risk_fields(out,cfg)
    return np.broadcast_to(maps,(len(positions),*maps.shape)).copy(),np.full(len(positions),-1,np.int32)
