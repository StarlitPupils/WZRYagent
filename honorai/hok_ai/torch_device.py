"""Explicit training device selection; requested CUDA never silently becomes CPU."""
import torch


def training_device(requested='cuda'):
    if requested=='auto':requested='cuda' if torch.cuda.is_available() else 'cpu'
    device=torch.device(requested)
    if device.type not in ('cpu','cuda'):raise ValueError('Training supports cpu or cuda')
    if device.type=='cuda':
        if not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable; use .venv-gpu/Scripts/python.exe or explicitly choose cpu')
        index=device.index if device.index is not None else torch.cuda.current_device()
        if not 0<=index<torch.cuda.device_count():raise ValueError('CUDA device index outside installed devices')
        device=torch.device('cuda',index)
        torch.cuda.set_device(device)
        # Leave headroom for the live MuMu instances on the same desktop GPU.
        torch.cuda.set_per_process_memory_fraction(.5,device)
    return device


def device_report(device):
    result={'device':str(device),'torch':str(torch.__version__),'cuda_runtime':torch.version.cuda,
            'gpu_name':torch.cuda.get_device_name(device) if device.type=='cuda' else None}
    if device.type=='cuda':
        result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(device),memory_fraction_limit=.5)
    return result


def synchronize(device):
    if device.type=='cuda':torch.cuda.synchronize(device)
