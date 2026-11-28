"""Offline rest-exit planning and narrowly bounded runtime checks.

The only out-of-range startup allowance is the measured elbow overshoot, at
most 12 encoder ticks. The first target is inside the existing motor limit.
No motor calibration, gain, torque limit or persistent setting is changed.
"""
import heapq
import json
from pathlib import Path
import numpy as np
import mujoco
from pose_sequence import ROOT, CAL, ARM, load_cfg, PathChecks, fingerprint, mapping_key, atomic_json


class Geometry:
    def __init__(self,checks):
        self.checks=checks;self.model=checks.arm.m;self.data=mujoco.MjData(self.model)

    def sample(self,deg):
        q=self.checks.jm.to_sim(deg,self.checks.gripper)
        self.data.qpos[:6]=q
        mujoco.mj_forward(self.model,self.data)
        tip=self.data.site_xpos[self.checks.arm.site].copy()
        wrist=self.data.xpos[self.model.body('wrist').id].copy()
        collisions={}
        for c in self.data.contact:
            if c.dist>=0:continue
            pair=tuple(sorted((int(self.model.geom_bodyid[c.geom1]),int(self.model.geom_bodyid[c.geom2]))))
            collisions[pair]=max(collisions.get(pair,0),float(-c.dist))
        return tip,wrist,collisions


class RestLiftChecks:
    def __init__(self,cfg,cal,plan,rest):
        self.normal=PathChecks(cfg,cal,plan['gripper_reference'],plan.get('max_tip_height_m'))
        self.cal=cal;self.geometry=Geometry(self.normal)
        self.rest=np.array(rest,float);self.home=np.array(plan['home_degrees'])
        # Model limits are in simulation coordinates, not recalibrated motor degrees.
        jm=self.normal.jm
        bound_a=(self.normal.arm.lo*180/np.pi+5-np.degrees(jm.off))*jm.sign
        bound_b=(self.normal.arm.hi*180/np.pi-5-np.degrees(jm.off))*jm.sign
        self.joint_lo=np.minimum(np.minimum(bound_a,bound_b),self.rest)
        self.joint_hi=np.maximum(np.maximum(bound_a,bound_b),self.rest)
        self.start=self.rest.copy();self.target=self.rest.copy()
        self.set_segment(self.rest,self.rest)

    def raw(self,deg):
        return {n:float(v*4095/360+(self.cal[n]['range_min']+self.cal[n]['range_max'])/2) for n,v in zip(ARM,deg)}

    def set_segment(self,start,target):
        self.start=np.array(start,float);self.target=np.array(target,float)
        start_tip,_,self.contacts=self.geometry.sample(self.start)
        end_tip,_,_=self.geometry.sample(self.target)
        self.floor=max(.08 if start_tip[2]>=.08 else start_tip[2],min(start_tip[2],end_tip[2]))-.001
        self.start_tip=start_tip

    def pose(self,deg):
        q=np.array(deg,float)
        if q.shape!=(5,) or not np.isfinite(q).all():raise ValueError('Invalid startup pose')
        if np.any(q<np.minimum(self.start,self.target)-1) or np.any(q>np.maximum(self.start,self.target)+1):
            raise ValueError('Outside reviewed rest-exit segment')
        # Existing model/calibration margins can only improve during escape.
        outside=(q<self.joint_lo-.2)|(q>self.joint_hi+.2)
        if np.any(outside):
            detail={ARM[j]:dict(actual_deg=float(q[j]),min_deg=float(self.joint_lo[j]-.2),max_deg=float(self.joint_hi[j]+.2)) for j in np.flatnonzero(outside)}
            raise ValueError(f'Startup worsens model joint limit: {detail}; all_arm_degrees={q.tolist()}')
        initial_raw=self.raw(self.rest)
        for n,v in self.raw(q).items():
            c=self.cal[n]
            if n=='elbow_flex':
                if v>max(c['range_max'],initial_raw[n])+.2*4095/360:raise ValueError('Elbow moved farther past recorded limit')
            elif v>c['range_max'] or v<c['range_min']:
                raise ValueError(f'{n}: outside recorded calibration')
            if v<c['range_min']:raise ValueError('Startup below motor minimum')
        tip,wrist,contacts=self.geometry.sample(q)
        if tip[2]<self.floor:raise ValueError('Startup lowers fingertip before clearing table')
        if wrist[2]<.08 or np.linalg.norm(tip[:2])>.34:raise ValueError('Startup wrist/reach clearance')
        if self.normal.max_tip_height is not None and tip[2]>self.normal.max_tip_height:
            raise ValueError('Startup exceeds upper height bound')
        for pair,penetration in contacts.items():
            if penetration>self.contacts.get(pair,0)+.0005:
                raise ValueError('New or worsening model self-contact during startup')
        return tip

    def path(self,start,target):
        delta=np.asarray(target)-start
        if np.count_nonzero(np.abs(delta)>.15)>1 or np.max(np.abs(delta))>5.1:
            raise ValueError('Rest exit requires a single-joint step of at most 5 degrees')
        self.set_segment(start,target)
        if self.geometry.sample(start)[0][2]<.08 and self.geometry.sample(target)[0][2]<self.start_tip[2]-.0001:
            raise ValueError('Rest exit must lift until table clearance is established')
        raw=self.raw(target)
        if any(not self.cal[n]['range_min']<=v<=self.cal[n]['range_max'] for n,v in raw.items()):
            raise ValueError('Commanded startup target outside existing motor limits')
        for s in np.linspace(0,1,max(3,int(np.max(np.abs(delta))*4)+2)):
            self.pose(np.asarray(start)+s*delta)
        return True


def validate_rest_snapshot(snapshot,cal):
    raw=snapshot['raw_positions']
    if set(raw)!=set(cal):raise ValueError('Missing rest joints')
    for n in ARM:
        c=cal[n];v=raw[n]
        allowed=c['range_max']+12 if n=='elbow_flex' else c['range_max']
        if v<c['range_min'] or v>allowed:raise ValueError(f'{n}: rest reading cannot use bounded startup')
    q=np.array([snapshot['normalized_positions'][n] for n in ARM])
    expected=np.array([(raw[n]-(cal[n]['range_min']+cal[n]['range_max'])/2)*360/4095 for n in ARM])
    if not np.isfinite(q).all() or not np.allclose(q,expected,atol=.01):raise ValueError('Rest raw/normalized readings disagree')
    return q


def build_entry(snapshot,plan,cfg,cal,wrist_clearance=0):
    rest=validate_rest_snapshot(snapshot,cal)
    normal=PathChecks(cfg,cal,plan['gripper_reference'],plan.get('max_tip_height_m'))
    home=np.array(plan['home_degrees']);normal.pose(home)
    checks=RestLiftChecks(cfg,cal,plan,rest)
    # Recalibrated rest inside all recorded ranges needs no tiny correction.
    first=rest.copy();c=cal['elbow_flex']
    needs_recovery=snapshot['raw_positions']['elbow_flex']>c['range_max']
    if needs_recovery:
        first[2]=(c['range_max']-1-(c['range_min']+c['range_max'])/2)*360/4095
        if abs(first[2]-rest[2])>1.2:raise ValueError('Elbow recovery exceeds 1.2 degrees')
        checks.path(rest,first)
    prefix=[rest,first.copy()] if needs_recovery else [rest]
    for _ in range(wrist_clearance):
        clearance=first.copy();clearance[3]-=4
        checks.path(first,clearance);prefix.append(clearance.copy());first=clearance
    # Monotone joint-space grid toward the already validated calibration start.
    axes=[np.linspace(first[j],home[j],int(np.ceil(abs(home[j]-first[j])/4))+1) for j in range(5)]
    end=tuple(len(a)-1 for a in axes);origin=(0,)*5
    def point(state):return np.array([axes[j][k] for j,k in enumerate(state)])
    def heuristic(state):return sum(end[j]-state[j] for j in range(5))
    queue=[(heuristic(origin),0,origin)];parents={origin:None};cost={origin:0};expanded=0
    while queue:
        _,g,state=heapq.heappop(queue)
        if g!=cost[state]:continue
        if state==end:break
        expanded+=1
        for j in [2,1,3,0,4]:  # prefer elbow clearance before shoulder travel
            if state[j]==end[j]:continue
            nxt=list(state);nxt[j]+=1;nxt=tuple(nxt)
            if nxt in cost and cost[nxt]<=g+1:continue
            try:checks.path(point(state),point(nxt))
            except ValueError:continue
            cost[nxt]=g+1;parents[nxt]=state
            # Prefer progress toward larger joint moves to reduce unnecessary search.
            heapq.heappush(queue,(g+1+heuristic(nxt),g+1,nxt))
    else:
        closest=min(cost,key=heuristic);reasons={}
        for j in range(5):
            if closest[j]==end[j]:continue
            nxt=list(closest);nxt[j]+=1
            try:checks.path(point(closest),point(nxt))
            except ValueError as e:reasons[ARM[j]]=str(e)
        raise ValueError(f'No bounded rest-exit route found after {expanded} nodes; nearest={point(closest).tolist()}, blocked={reasons}')
    route=[];state=end
    while state is not None:route.append(point(state));state=parents[state]
    route=list(reversed(route));poses=prefix[:-1]+route
    for a,b in zip(poses,poses[1:]):checks.path(a,b)
    normal.pose(poses[-1])
    tips=[checks.geometry.sample(q)[0].tolist() for q in poses]
    return dict(version=1 if needs_recovery else 2,calibration_hash=fingerprint(cal),mapping_hash=fingerprint(mapping_key(cfg)),
        source_rest_raw=snapshot['raw_positions'],rest_degrees=rest.tolist(),
        waypoints_degrees=[x.tolist() for x in poses],tip_positions_m=tips,
        startup_elbow_goal_raw=c['range_max']-1 if needs_recovery else None,
        model_start_tip_m=tips[0],initial_model_contacts={str(k):v for k,v in checks.geometry.sample(rest)[2].items()},
        collision_note='Model rest pose intersects its nominal table and some robot geometry. Escape is checked for non-worsening contacts and rising tip, not certified absolute clearance.',
        reviewed=False,commissioned=False,expanded_search_nodes=expanded)


def validate_entry(entry,plan,cfg,cal,require_review=True):
    if entry['calibration_hash']!=fingerprint(cal) or entry['mapping_hash']!=fingerprint(mapping_key(cfg)):
        raise ValueError('Rest entry is stale')
    if require_review and not entry.get('reviewed'):raise ValueError('Rest-to-calibration path requires review')
    points=np.array(entry['waypoints_degrees'])
    if points.ndim!=2 or points.shape[1]!=5 or len(points)<2 or not np.isfinite(points).all():raise ValueError('Invalid rest route')
    if not np.allclose(points[0],entry['rest_degrees']) or not np.allclose(points[-1],plan['home_degrees']):raise ValueError('Rest route endpoints mismatch')
    validate_rest_snapshot({'raw_positions':entry['source_rest_raw'],'normalized_positions':dict(zip(ARM,points[0]))},cal)
    checks=RestLiftChecks(cfg,cal,plan,points[0])
    expected=points[0].copy();c=cal['elbow_flex']
    if entry.get('version')==2:
        if entry.get('startup_elbow_goal_raw') is not None:raise ValueError('Recalibrated rest must not use legacy recovery')
        if any(not cal[n]['range_min']<=entry['source_rest_raw'][n]<=cal[n]['range_max'] for n in ARM):
            raise ValueError('Recalibrated rest outside recorded limits')
    else:
        if entry['startup_elbow_goal_raw']!=c['range_max']-1:raise ValueError('Invalid startup recovery goal')
        expected[2]=(entry['startup_elbow_goal_raw']-(c['range_min']+c['range_max'])/2)*360/4095
        if not np.allclose(points[1],expected) or abs(expected[2]-points[0][2])>1.2:raise ValueError('Invalid first recovery step')
    for a,b in zip(points,points[1:]):checks.path(a,b)
    checks.normal.pose(points[-1])
    checks.set_segment(points[0],points[1])
    return checks


def run_entry(hw,feed,entry,plan,cfg,cal,publish):
    checks=validate_entry(entry,plan,cfg,cal)
    current=hw.read()
    if np.max(np.abs(current-entry['rest_degrees']))>1:
        raise RuntimeError('Current rest differs from saved rest; refresh the read-only rest reference')
    # Do not power-hold an out-of-range elbow target. The only seed correction
    # is the reviewed inward recovery of <=1.2 degrees; everything else seeds live.
    if entry.get('version')==2:
        checks.path(current,current)
        hw.checks=checks;hw.health();hw.enable()
    else:
        elbow_raw=hw.bus.read('Present_Position','elbow_flex',normalize=False)
        if not cal['elbow_flex']['range_min']<=elbow_raw<=cal['elbow_flex']['range_max']+12:
            raise RuntimeError('Current elbow outside bounded recovery range')
        recovery=current.copy();c=cal['elbow_flex'];recovery[2]=(entry['startup_elbow_goal_raw']-(c['range_min']+c['range_max'])/2)*360/4095
        checks.path(current,recovery)
        hw.checks=checks;hw.health()
        hw.enable(startup_goals_raw={'elbow_flex':entry['startup_elbow_goal_raw']})
    previous=np.array(entry['waypoints_degrees'][0])
    for index,planned in enumerate(entry['waypoints_degrees'][1:],1):
        planned=np.array(planned);j=int(np.argmax(np.abs(planned-previous)))
        current=hw.read()
        if np.max(np.abs(current-previous))>1.2:raise RuntimeError('Rest-exit tracking differs from reviewed route')
        target=current.copy();target[j]=planned[j]
        checks.path(current,target)
        publish(state='lifting_from_rest',entry_step=index,entry_steps=len(entry['waypoints_degrees'])-1)
        hw.move(target,feed,joints=[j],tolerance=.3)
        previous=planned
    hw.checks=checks.normal
    hw.health()


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--snapshot',required=True,type=Path);a=p.parse_args()
    cfg=load_cfg();cal=json.loads(CAL.read_text());path=ROOT/'config/calibration/pose_sequence_30.json'
    plan=json.loads(path.read_text());snapshot=json.loads(a.snapshot.read_text())
    for clearance in range(4):
        try:entry=build_entry(snapshot,plan,cfg,cal,clearance);break
        except ValueError as e:print(f'Candidate wrist clearance {clearance*4} degrees: {e}')
    else:raise ValueError('No checked route; no plan written')
    entry['source_snapshot']=str(a.snapshot.resolve());validate_entry(entry,plan,cfg,cal,require_review=False)
    plan['entry_from_rest']=entry;plan['reviewed']=False;atomic_json(path,plan)
    print(json.dumps({'entry_steps':len(entry['waypoints_degrees'])-1,'search_nodes':entry['expanded_search_nodes'],'start_tip_cm':entry['model_start_tip_m'][2]*100,'end_tip_cm':entry['tip_positions_m'][-1][2]*100,'reviewed':False,'commissioned':False},indent=2))
