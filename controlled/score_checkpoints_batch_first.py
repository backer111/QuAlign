"""Original architecture/weights; verified sparse_sum execution only on GPU64."""
import copy,time
import numpy as np
import torch,dgl
from controlled.train import FrozenGraphs
from controlled.chunked_rgcn_execution import enable_chunked_execution
from utils.graph_utils import send_graph_to_device


def score_checkpoints(inputs,template,checkpoints,device='cpu',unique=None,start_index=0,on_batch=None):
    if not checkpoints:raise ValueError('At least one fixed checkpoint is required')
    device=torch.device(device);started=time.time();models=[]
    for path in checkpoints:
        model=copy.deepcopy(template).double().to(device).eval()
        model.load_state_dict(torch.load(path,map_location='cpu'))
        if device.type=='cuda':enable_chunked_execution(model,4096,'sparse_sum')
        models.append(model)
    if unique is None:unique=np.empty((len(models),len(inputs.graphs)),dtype=np.float64)
    if unique.shape!=(len(models),len(inputs.graphs)) or (start_index%64 and start_index!=len(inputs.graphs)) or not 0<=start_index<=len(inputs.graphs):raise ValueError('Wrong fixed batch resume layout')
    prepare_seconds=0.;forward_seconds=0.
    with torch.no_grad():
        for start in range(start_index,len(inputs.graphs),64):
            stop=min(start+64,len(inputs.graphs));tic=time.time()
            graph=dgl.batch([FrozenGraphs.copy_graph(g) for g in inputs.graphs[start:stop]])
            graph.ndata['feat']=graph.ndata['feat'].double()
            if device.type=='cuda':graph=send_graph_to_device(graph,device)
            relations=torch.tensor(inputs.relations[start:stop],dtype=torch.long,device=device)
            if device.type=='cuda':torch.cuda.synchronize(device)
            prepare_seconds+=time.time()-tic;tic=time.time()
            # The local graph keeps each checkpoint's temporary node/edge fields
            # independent while retaining the original batch metadata/order.
            output=torch.stack([model((graph.local_var(),relations)).reshape(-1) for model in models])
            values=output.detach().cpu().numpy()
            if values.shape!=(len(models),stop-start) or not np.isfinite(values).all():raise ValueError('Malformed/nonfinite original-layer checkpoint scores')
            unique[:,start:stop]=values;forward_seconds+=time.time()-tic
            if on_batch is not None:on_batch(stop,unique)
    return unique[:,inputs.inverse],{'device':str(device),'checkpoints':len(models),'candidate_rows':len(inputs.inverse),
        'unique_inputs':len(inputs.graphs),'batch_size':64,'seconds':time.time()-started,
        'resumed_at_unique_input':start_index,'prepare_seconds':prepare_seconds,'forward_seconds':forward_seconds,'original_layers_used':device.type!='cuda','execution':'sparse_sum_v3_float64' if device.type=='cuda' else 'original_layers_cpu64'}
