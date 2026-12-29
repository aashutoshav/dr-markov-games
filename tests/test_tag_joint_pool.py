from copy import deepcopy

import numpy as np
import torch

from train_tag_robust import build_nature, configuration
from utils import tag_pool_evaluation as pool
from utils.tag import build_agents, make_env


def players():
    cfg=configuration(["device=cpu","env.max_steps=8","algo.hidden=[16]","nature.hidden=[16]"])
    env=make_env(cfg["env"],2,"cpu",0)
    teams={}
    for name in ("mappo","avg_reward_mappo"):
        settings=configuration([f"algo={name}","device=cpu","algo.hidden=[16]","nature.hidden=[16]"])
        teams[name]=build_agents(env,name,settings["algo"],"cpu")
    return cfg,teams,{"n":build_nature(env,cfg)}


def test_all_conditions_share_layouts_zero_delta_and_chunk_invariance():
    cfg,teams,attackers=players()
    layouts=pool.canonical_layouts(cfg["env"],8,50000,"cpu")
    before=deepcopy(teams["mappo"]["good"].actor.state_dict())
    rows,together=pool.evaluate_chunk(cfg["env"],teams,attackers,"mappo",list(teams),episodes=8,seed=50000,
                                      layouts=layouts,device="cpu",delta=0)
    assert together.shape==(2,5,8) and len(rows)==10
    for i,name in enumerate(teams):
        _,separate=pool.evaluate_chunk(cfg["env"],teams,attackers,"mappo",[name],episodes=8,seed=50000,
                                       layouts=layouts,device="cpu",delta=0)
        np.testing.assert_array_equal(together[i],separate[0])
        for wind in range(1,5):
            np.testing.assert_array_equal(together[i,0],together[i,wind])
    for k,v in teams["mappo"]["good"].actor.state_dict().items():
        torch.testing.assert_close(v,before[k],rtol=0,atol=0)


def test_forces_are_bounded_and_held_modes_remain_constant(monkeypatch):
    cfg,teams,attackers=players()
    layouts=pool.canonical_layouts(cfg["env"],4,50001,"cpu")
    executed=[]
    make=pool.make_env
    def traced(*args,**kwargs):
        env=make(*args,**kwargs)
        step=env.step
        def traced_step(actions,z,*,delta):
            physical=env.physical_force(z,delta)
            assert (physical.norm(dim=-1) <= delta*env.u_max.squeeze(-1)+1e-5).all()
            executed.append((physical/env.u_max).clone().reshape(2,5,4,4,2))
            return step(actions,z,delta=delta)
        env.step=traced_step
        return env
    monkeypatch.setattr(pool,"make_env",traced)
    pool.evaluate_chunk(cfg["env"],teams,attackers,"mappo",list(teams),episodes=4,seed=50001,
                        layouts=layouts,device="cpu")
    for force in executed:
        assert torch.count_nonzero(force[:,0])==0
        torch.testing.assert_close(force[:,2].norm(dim=-1),torch.full((2,4,4),.3))
        for w in (1,2):
            torch.testing.assert_close(force[:,w],executed[0][:,w],rtol=0,atol=0)
    assert not torch.equal(executed[0][:,3],executed[1][:,3])


def test_group_summary_keeps_training_conditions_separate(tmp_path):
    from scripts.eval_tag_step3_step4 import summarize
    items=[{"id":f"{a}_{t}_s0","algo":a,"training":t,"seed":0,"stage":"test"}
           for a in ("mappo","avg_reward_mappo") for t in ("none","constant","boundary","noise","nature")]
    rows=[]
    for p in items:
        for d in items:
            for wind,value in (("zero",1),("constant",2),("boundary",3),("noise",4),("nature:n",5)):
                for seed in (10,11):
                    rows.append({"prey":p["id"],"predator":d["id"],"wind":wind,"eval_seed":seed,"catches":value})
    summarize(tmp_path,items,rows,[10,11])
    import csv
    with (tmp_path/'algorithm_training_summary.csv').open(newline='') as f:
        results=list(csv.DictReader(f))
    assert len(results)==100
    for row in results:
        if row['metric']=='zero_catches': assert float(row['mean'])==1
        if row['metric']=='nature_catches': assert float(row['mean'])==5
