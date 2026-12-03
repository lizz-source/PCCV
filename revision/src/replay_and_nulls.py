"""Replay all controlled budget-32 comparisons and retain vectors/null-player errors."""
from estimators import *
raw=pd.concat([pd.read_csv(p) for p in (OUT/'comparisons').glob('controlled_*.csv')],ignore_index=True)
raw=raw[(raw.budget==32)&(raw.status=='ok')]
rows=[];vectors=[];keys=[]
for case,g in raw.groupby('case_id',sort=True):
    family=g.family.iloc[0];seed=int(g.game_seed.iloc[0]);data=np.load(REPO/'results'/f'larger_{family}_seed{seed}.npz')
    v=data['values'];truth=data['exact'];m=12;den=max(np.abs(truth).sum(),1e-12)
    game=lambda z:v[(np.asarray(z,int)*(1<<np.arange(m))).sum(1)]
    for old in g.itertuples():
        phi,info=estimate(old.method,game,m,32,174000+int(old.rep))
        nl1=float(np.abs(phi-truth).sum()/den)
        error=abs(nl1-float(old.nl1))
        assert error<1e-8,(case,old.method,error)
        rows.append({'case_id':case,'family':family,'game_seed':seed,'rep':old.rep,'method':old.method,
                     'replayed_nl1':nl1,'nl1_replay_difference':error,'null_absolute_mass':np.abs(phi[6:]).sum(),
                     'null_mass_fraction':np.abs(phi[6:]).sum()/max(np.abs(phi).sum(),1e-12),
                     'efficiency_error':abs(phi.sum()-v[-1])})
        vectors.append(phi);keys.append(f'{case}_{old.method}_{old.rep}')
    print('replayed',case,flush=True)
write_csv('controlled_replay_null_players.csv',rows)
np.savez_compressed(OUT/'controlled_replayed_vectors.npz',keys=keys,attributions=vectors)
frame=pd.DataFrame(rows)
means=frame.groupby(['family','game_seed','method'])[['null_absolute_mass','null_mass_fraction','efficiency_error']].mean().reset_index()
write_csv('controlled_null_summary.csv',means.groupby(['family','method']).agg(median_null_mass_fraction=('null_mass_fraction','median'),
          maximum_null_mass=('null_absolute_mass','max'),maximum_mean_efficiency_error=('efficiency_error','max')).reset_index())
print('DONE controlled replay and null checks',flush=True)
