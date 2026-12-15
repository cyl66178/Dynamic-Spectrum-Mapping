"""Existing safe rays plus a centralized maximum-risk-coverage MILP baseline."""
from __future__ import annotations
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import lil_matrix
from closedloop2d.e2e.data import candidates,plan_paths
from closedloop2d.protocol import synchronous_separation


def centralized(positions,valid,values,separation,time_limit=2):
    groups=[candidates(p,valid,headings=4) for p in positions]
    if any(not g for g in groups):raise ValueError('Centralized planner: empty safe-ray set')
    choices=[(u,path) for u,g in enumerate(groups) for path in g];n=len(choices)
    # Fixed 8-cell patches approximate union coverage, with no test truth input.
    patch=8;w=int(np.ceil(valid.shape[1]/patch))
    visited=[set((p[1:,0]//patch*w+p[1:,1]//patch).tolist()) for _,p in choices]
    cells=sorted(set.union(*visited));m=len(cells);lookup={c:i for i,c in enumerate(cells)}
    objective=np.zeros(n+m);field=values.mean((0,1))
    for cell,j in lookup.items():
        y,x=divmod(cell,w);region=field[y*patch:(y+1)*patch,x*patch:(x+1)*patch]
        objective[n+j]=-float(region.mean())
    constraints=[];lower=[];upper=[]
    for u in range(len(positions)):
        constraints.append({j:1 for j,(v,_) in enumerate(choices) if v==u});lower.append(1);upper.append(1)
    for i,(u,p) in enumerate(choices):
        for j in range(i+1,n):
            v,q=choices[j]
            if u!=v and synchronous_separation(p,q)<separation:
                constraints.append({i:1,j:1});lower.append(-np.inf);upper.append(1)
    for cell,k in lookup.items():
        row={n+k:1};row.update({j:-1 for j,ids in enumerate(visited) if cell in ids})
        constraints.append(row);lower.append(-np.inf);upper.append(0)
    a=lil_matrix((len(constraints),n+m))
    for i,row in enumerate(constraints):
        for j,value in row.items():a[i,j]=value
    result=milp(objective,integrality=np.r_[np.ones(n),np.zeros(m)],bounds=Bounds(0,1),
                constraints=LinearConstraint(a.tocsr(),lower,upper),options={'time_limit':time_limit})
    if result.x is None:raise ValueError(f'Centralized planner has no feasible incumbent: {result.message}')
    selected=[j for j in range(n) if result.x[j]>.5]
    if len(selected)!=len(positions):raise ValueError('Centralized planner returned an invalid assignment')
    paths=np.empty((len(positions),*choices[0][1].shape),np.int32)
    for j in selected:paths[choices[j][0]]=choices[j][1]
    # Time-limited incumbents are labelled, never reported as proven optima.
    return paths,{'optimal':bool(result.success),'status':int(result.status),'gap':float(result.mip_gap) if result.mip_gap is not None else None}


def select_paths(positions,valid,rng,values,previous,policy,separation,limit):
    if policy=='joint_risk':return centralized(positions,valid,values,separation,limit)
    result=plan_paths(positions,valid,rng,values=values if policy in ['map_risk','role_risk'] else None,
                      previous=previous if policy=='fixed' else None,separation_cells=separation,headings=4)
    return result,{'optimal':None,'status':0}


def reserve_holds(positions,valid,held,values,rng,separation):
    """Fault-only ACK/hold fallback; reserve stationary UAVs before moving ones."""
    groups=[candidates(p,valid,headings=4) if not held[u] else [np.repeat(p[None],31,axis=0)] for u,p in enumerate(positions)]
    for _ in range(80):
        chosen=[None]*len(positions)
        for u in np.flatnonzero(held):chosen[u]=groups[u][0]
        for u in rng.permutation(np.flatnonzero(~held)):
            paths=list(groups[u]);rng.shuffle(paths)
            times=np.ceil(np.arange(1,31)*(values.shape[1]-1)/30).astype(int)
            paths.sort(key=lambda p:float(values[u,times,p[1:,0],p[1:,1]].mean()),reverse=True)
            for path in paths:
                if all(q is None or synchronous_separation(path,q)>=separation for q in chosen):chosen[u]=path;break
            if chosen[u] is None:break
        else:return np.array(chosen,np.int32)
    raise ValueError('No moving assignment safe against acknowledged emergency holds')
