"""Reload numerical objects independently and verify evidence for the writing handoff."""
from boot import *
rows=[]
for path in sorted((REPO/'results').glob('controlled_*_seed*.npz')):
    d=np.load(path);m=d['masks'].shape[1]
    net=torch.nn.Sequential(torch.nn.Linear(m,32),torch.nn.Tanh(),torch.nn.Linear(32,12),torch.nn.Softmax(dim=1))
    net.load_state_dict(torch.load(path.with_suffix('.pth'),map_location='cpu',weights_only=True));net.eval()
    with torch.inference_mode():pred=net(torch.tensor(d['masks'],dtype=torch.float32)).numpy()
    delta=np.abs(pred-d['predictions']).max()
    true_v=common.bc(d['truth_predictions'],d['truth_predictions'][0]);pred_v=common.bc(pred,pred[0])
    true_phi=exact_shapley(true_v,m);pred_phi=exact_shapley(pred_v,m)
    rows.append({'object':path.name,'check':'generator_and_predictor_targets','max_prediction_difference':delta,
                 'max_generator_phi_difference':np.abs(true_phi-d['exact_truth']).max(),
                 'max_predictor_phi_difference':np.abs(pred_phi-d['learned_exact']).max()})
    assert delta<1e-7 and np.max(np.abs(pred_phi-d['learned_exact']))<1e-7
for folder in [REPO/'results',REPO/'study_holdout'/'results',PREV/'models']+list((OUT/'holdouts').glob('*')):
    for path in folder.glob('*.pth'):
        if path.name.startswith('controlled_'):continue
        net=Frozen();net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
        assert all(torch.isfinite(p).all() for p in net.parameters())
        rows.append({'object':str(path.relative_to(BASE)),'check':'strict_reload_finite_parameters','max_prediction_difference':0.})
write_csv('model_reload_verification.csv',rows)

exact=[]
for path in sorted((OUT/'exact').glob('*.npz')):
    d=np.load(path);m=int(path.stem.split('_')[0][1:]);phi=exact_shapley(d['values'],m)
    delta=np.abs(phi-d['exact']).max()
    assert delta<1e-10
    exact.append({'object':path.name,'m':m,'max_phi_difference':delta,'efficiency_error':abs(phi.sum()-d['values'][-1]+d['values'][0])})
write_csv('exact_reference_verification.csv',exact)
print('DONE evidence verification',len(rows),len(exact),flush=True)
