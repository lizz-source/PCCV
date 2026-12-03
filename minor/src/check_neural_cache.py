from core import *
def run():
    common,torch,sp,sa,pa,A,fun,Z,nets=load_neural_data();rows=[]
    for case in ['s00_ko02020','s17_ko05134']:
        d=np.load(W/'results/common_schedule'/f'{case}.npz');g=sa.index(str(d['sample_id']));k=pa.index(str(d['pathway_id']));ids,x,c=common.compressed_input(g,A,Z)
        positions={sp[i]:j for j,i in enumerate(ids)};players=np.array([positions[str(s)] for s in d['species']]);selection=np.linspace(0,len(d['masks'])-1,128,dtype=int)
        for i,net in enumerate(nets):
            game=common.DeletionGame(net,x,c,k,players);fresh=game(d['masks'][selection]);error=float(np.max(np.abs(fresh.astype(float)-d['values'][i,selection].astype(float))));assert error<1e-6,(case,error)
            rows.append({'case_id':case,'model_seed':int(d['model_seeds'][i]),'fresh_query_rows_including_reference':game.calls+1,'max_cached_game_value_difference':error})
    writecsv(W/'audit/neural_cache_forward_check.csv',rows)
    status={'passed':True,'cases':2,'model_contexts':len(rows),'fresh_model_rows':sum(r['fresh_query_rows_including_reference'] for r in rows),'max_value_difference':max(r['max_cached_game_value_difference'] for r in rows),'tolerance':1e-6,'new_training':False,'scope':'New forward evaluation of 128 spaced coalitions per case/model; checks preserved cache against strict frozen model reload.'}
    savejson(W/'audit/neural_cache_forward_check.json',status);print(json.dumps(status),flush=True)
if __name__=='__main__':run()
