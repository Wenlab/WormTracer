"""Sequence head/tail assignment using the tracked neck, including local reversals.

Two-state Viterbi inference combines neck-to-image-center evidence, neck motion,
and whole-centerline correspondence. This is deliberately offline pose inference;
appearance templates must still be built chronologically after applying the path.
"""
import numpy as np
from scipy.ndimage import median_filter


def calibrate_fraction(points, candidates, center, fractions=None):
    fractions=np.arange(.05,.301,.01) if fractions is None else np.asarray(fractions)
    scores=[]
    for q in fractions:
        k=int(round(q*(points.shape[1]-1)))
        d0=np.linalg.norm(points[candidates,k]-center,axis=-1)
        d1=np.linalg.norm(points[candidates,-1-k]-center,axis=-1)
        # Each candidate may have either point order; never assume one global sign.
        scores.append(float(np.median(np.minimum(d0,d1))))
    return float(fractions[np.argmin(scores)]),dict(fractions=fractions.tolist(),scores=scores)


def assign_orientation(points, fraction, center, reference_length, inside=None,
                       smoothing=15, switch_penalty=.8):
    points=np.asarray(points,np.float32)
    center=np.asarray(center,np.float32)
    n,m,_=points.shape;k=int(round(fraction*(m-1)))
    necks=np.stack([points[:,k],points[:,-1-k]],axis=1)
    distance=np.linalg.norm(necks-center,axis=-1)
    measured=median_filter(distance,size=(smoothing,1),mode='nearest')
    # Bounded center cost; when both neck candidates are far from the tracked
    # center, geometry is uninformative rather than justification for a flip.
    informative=np.minimum(measured[:,0],measured[:,1])<35
    if inside is not None:informative &= np.asarray(inside)>.75
    evidence_strength=np.clip((np.abs(measured[:,0]-measured[:,1])-10)/20,0,1)
    emission=np.minimum((measured/15.)**2,25.)*(informative*evidence_strength)[:,None]
    centered=points-points.mean(1,keepdims=True)
    normal=np.linalg.norm(centered[1:]-centered[:-1],axis=-1).mean(-1)
    reverse=np.linalg.norm(centered[1:,::-1]-centered[:-1],axis=-1).mean(-1)
    transitions=np.empty((n-1,2,2),np.float64)
    heads=np.stack([points[:,0],points[:,-1]],axis=1)
    for old in range(2):
        for new in range(2):
            body=normal if old==new else reverse
            motion=np.linalg.norm(necks[1:,new]-necks[:-1,old],axis=-1)
            head_motion=np.linalg.norm(heads[1:,new]-heads[:-1,old],axis=-1)
            transitions[:,old,new]=(8*np.minimum(body/reference_length,1)**2
                +.8*np.minimum(motion/15.,4)**2+2*np.minimum(head_motion/8.,10)**2
                +(switch_penalty if old!=new else 0))
    forward=np.empty((n,2),np.float64);parent=np.zeros((n,2),np.int8)
    forward[0]=emission[0]
    for t in range(1,n):
        cost=forward[t-1,:,None]+transitions[t-1]
        parent[t]=cost.argmin(0)
        forward[t]=emission[t]+cost.min(0)
    states=np.empty(n,np.int8);states[-1]=forward[-1].argmin()
    for t in range(n-2,-1,-1):states[t]=parent[t+1,states[t+1]]
    backward=np.zeros((n,2),np.float64)
    for t in range(n-2,-1,-1):
        backward[t]=(transitions[t]+emission[t+1][None]+backward[t+1][None]).min(1)
    through=forward+backward
    margin=np.abs(through[:,0]-through[:,1])
    chosen=distance[np.arange(n),states]
    opposite=distance[np.arange(n),1-states]
    ambiguous=(margin<1.) | ((chosen>40)&(opposite>40))
    strong_conflict=(chosen>opposite+30)&(opposite<30)
    changes=np.where(np.diff(states)!=0)[0]+1
    ambiguous |= strong_conflict
    for change in changes:
        ambiguous[max(0,change-15):min(n,change+16)]=True
    oriented=points.copy();oriented[states==1]=oriented[states==1,::-1]
    return oriented,dict(reversed=states.astype(bool),distance=chosen,
        opposite_distance=opposite,raw_distance=distance,cost_margin=margin,
        ambiguous=ambiguous,strong_conflict=strong_conflict,
        transitions=changes)


def reject_gray_head_conflicts(points, initial, ambiguous, index, center):
    """Reject local grayscale drift that contradicts an established neck identity.

    This is a pose acceptance rule, not a post-hoc reversal of rendered labels.
    Ambiguous frames retain their uncertain status rather than inventing identity.
    """
    center=np.asarray(center)
    direct=np.linalg.norm(points[:,index]-center,axis=-1)
    opposite=np.linalg.norm(points[:,-1-index]-center,axis=-1)
    rejected=(direct>opposite+30)&(opposite<30)&(~np.asarray(ambiguous,bool))
    fixed=np.asarray(points).copy()
    fixed[rejected]=initial[rejected]
    return fixed,rejected
