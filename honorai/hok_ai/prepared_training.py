"""Prepare each row once, gather recurrent minibatches without Python numeric loops."""
from collections.abc import Sequence
import time
import numpy as np
import torch
from .compact_samples import joined_features


class PreparedSamples(Sequence):
    def __init__(self,rows,windows,device,macros,*,maximum_host_bytes=512*1024**2):
        self.rows=rows;self.device=device;self.columns=[];started=time.perf_counter()
        n=len(rows);estimated=n*(144*4+2*8+160*4+10+8+7*4+7+8+3*4)+len(windows)*16*8
        if estimated>maximum_host_bytes:raise ValueError('Prepared row columns exceed explicit memory budget')
        if device.type=='cuda':
            free,_=torch.cuda.mem_get_info(device)
            if estimated+1024**3>free:raise ValueError('Prepared columns leave less than 1 GiB CUDA headroom')
        fields=[((n,144),np.float32,lambda r:joined_features(r)),
            ((n,2),np.int64,lambda r:(r['role_id'],r['hero_id'])),
            ((n,10,16),np.float32,lambda r:r['players']),
            ((n,10),np.bool_,lambda r:r['player_mask']),
            ((n,),np.int64,lambda r:r['direction_proxy'] if r['direction_proxy'] is not None else -1),
            ((n,7),np.float32,lambda r:r['skill_transition_labels']),
            ((n,7),np.bool_,lambda r:r['skill_transition_known']),
            ((n,),np.int64,lambda r:macros.index(r['macro_proxy']) if r.get('macro_proxy') in macros else -1),
            ((n,3),np.float32,lambda r:r.get('effect_slot_counts',[0.]*3))]
        # Allocate one CPU column at a time, and release it after CUDA upload.
        for shape,dtype,read in fields:
            data=np.empty(shape,dtype=dtype)
            for i,row in enumerate(rows):data[i]=read(row)
            self.columns.append(torch.as_tensor(data,device=device));del data
        self.windows=torch.as_tensor(np.array(windows,dtype=np.int64,copy=True).reshape(-1,16),device=device)
        self.source_windows=windows
        self.report={'backend':'resident_row_columns_and_window_gather','rows':n,'windows':len(windows),
            'device':str(device),'estimated_bytes':estimated,'prepare_seconds':time.perf_counter()-started,
            'source_values_or_labels_changed':False,'batch_size_changed':False}

    def __len__(self):return len(self.rows)
    def __getitem__(self,index):return self.rows[index]

    def batch(self,windows,indices,device):
        if windows is not self.source_windows or device!=self.device:raise ValueError('Prepared source/device mismatch')
        selected=torch.as_tensor(np.asarray(indices,dtype=np.int64),device=device)
        w=self.windows.index_select(0,selected);end=w[:,-1];flat=w.reshape(-1);n=len(indices)
        output=[]
        for i,column in enumerate(self.columns):
            if i in (0,2,3):output.append(column.index_select(0,flat).reshape(n,16,*column.shape[1:]))
            else:output.append(column.index_select(0,end))
        return tuple(output)
