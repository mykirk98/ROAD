#!/usr/bin/python
# -*- coding: utf-8 -*-
"""
GPU 관리 유틸리티 함수들
- 특정 GPU 선택
- GPU 메모리 사용률 체크
- 사용 가능한 GPU 자동 탐색
"""

import torch
import subprocess
import re
from typing import Optional, Tuple


def is_cuda_device(device) -> bool:
    """
    디바이스가 CUDA GPU인지 확인하는 헬퍼 함수
    
    Args:
        device: torch.device 객체 또는 None
        
    Returns:
        bool: CUDA 디바이스이면 True, 아니면 False
        
    Examples:
        >>> device = torch.device('cuda:0')
        >>> is_cuda_device(device)
        True
        >>> device = torch.device('cpu')
        >>> is_cuda_device(device)
        False
        >>> is_cuda_device(None)
        False
    """
    return device is not None and device.type == 'cuda'


def get_gpu_memory_usage() -> dict:
    """
    모든 GPU의 메모리 사용률을 반환
    
    Returns:
        dict: {gpu_id: {'used': used_mb, 'total': total_mb, 'usage_percent': percent}}
    """
    try:
        # nvidia-smi 명령어로 GPU 정보 조회
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,memory.used,memory.total', '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            check=True
        )
        
        gpu_info = {}
        for line in result.stdout.strip().split('\n'):
            if line.strip():
                parts = [x.strip() for x in line.split(',')]
                gpu_id = int(parts[0])
                used_mb = int(parts[1])
                total_mb = int(parts[2])
                usage_percent = (used_mb / total_mb) * 100
                
                gpu_info[gpu_id] = {
                    'used': used_mb,
                    'total': total_mb, 
                    'usage_percent': usage_percent
                }
        
        return gpu_info
    
    except (subprocess.CalledProcessError, FileNotFoundError, IndexError):
        # nvidia-smi 실패 시 PyTorch로 기본 정보 반환
        gpu_info = {}
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                try:
                    torch.cuda.set_device(i)
                    total_memory = torch.cuda.get_device_properties(i).total_memory // (1024**2)  # MB
                    allocated_memory = torch.cuda.memory_allocated(i) // (1024**2)  # MB
                    usage_percent = (allocated_memory / total_memory) * 100 if total_memory > 0 else 0
                    
                    gpu_info[i] = {
                        'used': allocated_memory,
                        'total': total_memory,
                        'usage_percent': usage_percent
                    }
                except Exception:
                    continue
        
        return gpu_info


def select_best_gpu(preferred_gpu: Optional[int] = None, memory_threshold: float = 80.0) -> Tuple[int, str]:
    """
    사용 가능한 최적의 GPU를 선택
    
    Args:
        preferred_gpu (int, optional): 우선적으로 사용하고 싶은 GPU ID
        memory_threshold (float): GPU 메모리 사용률 임계값 (%) 
        
    Returns:
        Tuple[int, str]: (선택된 GPU ID, 선택 이유)
        
    Raises:
        RuntimeError: 사용 가능한 GPU가 없을 때
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA가 사용 불가능합니다. CPU 모드로 실행하세요.")
    
    gpu_count = torch.cuda.device_count()   # 전체 GPU 개수
    if gpu_count == 0:
        raise RuntimeError("사용 가능한 GPU가 없습니다.")
    
    gpu_info = get_gpu_memory_usage()
    
    # 1단계: preferred_gpu가 지정되고 사용 가능하면 사용
    if preferred_gpu is not None:
        # 선호 GPU가 범위 내에 있는지 확인
        if 0 <= preferred_gpu < gpu_count:
            # 선호 GPU가 사용 가능하면 사용
            if preferred_gpu in gpu_info:
                usage = gpu_info[preferred_gpu]['usage_percent']
                # 임계값 이하이면 사용
                if usage < memory_threshold:
                    return preferred_gpu, f"선호 GPU {preferred_gpu} 사용 (메모리 사용률: {usage:.1f}%)"
                # 임계값 초과 시 경고
                else:
                    print(f"WARNING: 선호 GPU {preferred_gpu}의 메모리 사용률이 높습니다 ({usage:.1f}%). 다른 GPU 탐색중...")
            # 정보를 가져올 수 없으면 경고
            else:
                print(f"WARNING: 선호 GPU {preferred_gpu} 정보를 가져올 수 없습니다. 다른 GPU 탐색중...")
        # GPU 선정 범위 벗어남 경고
        else:
            print(f"WARNING: 선호 GPU {preferred_gpu}가 범위를 벗어났습니다 (0-{gpu_count-1}). 다른 GPU 탐색중...")
    
    # 2단계: preferred_gpu부터 시작하여 순차 탐색
    start_gpu = preferred_gpu if preferred_gpu is not None and 0 <= preferred_gpu < gpu_count else 0
    
    # preferred_gpu부터 끝까지 + 0부터 preferred_gpu 전까지 순환 탐색
    search_order = list(range(start_gpu, gpu_count)) + list(range(0, start_gpu))
    
    best_gpu = None
    best_usage = float('inf')
    
    for gpu_id in search_order:
        if gpu_id in gpu_info:
            usage = gpu_info[gpu_id]['usage_percent']
            if usage < memory_threshold:
                return gpu_id, f"GPU {gpu_id} 자동 선택 (메모리 사용률: {usage:.1f}%)"
            elif usage < best_usage:
                best_gpu = gpu_id
                best_usage = usage
    
    # 3단계: 모든 GPU가 임계값을 초과한 경우, 가장 사용률이 낮은 GPU 선택
    if best_gpu is not None:
        return best_gpu, f"GPU {best_gpu} 강제 선택 (모든 GPU 사용률 높음, 최선: {best_usage:.1f}%)"
    
    # 4단계: 최후의 수단으로 GPU 0 선택
    return 0, "GPU 0 기본 선택 (정보 수집 실패)"


def setup_gpu_device(preferred_gpu: Optional[int] = None, memory_threshold: float = 80.0, verbose: bool = True) -> Tuple[torch.device, int]:
    """
    GPU 디바이스 설정 및 초기화
    
    Args:
        preferred_gpu (int, optional): 우선 사용할 GPU ID
        memory_threshold (float): 메모리 사용률 임계값 (%)
        verbose (bool): 상세 정보 출력 여부
        
    Returns:
        Tuple[torch.device, int]: (torch 디바이스, 선택된 GPU ID)
    """
    try:
        selected_gpu, reason = select_best_gpu(preferred_gpu, memory_threshold)
        
        # GPU 디바이스 설정
        device = torch.device(f'cuda:{selected_gpu}')
        torch.cuda.set_device(selected_gpu)
        
        # GPU 정보 출력
        if verbose:
            gpu_name = torch.cuda.get_device_name(selected_gpu)
            total_memory = torch.cuda.get_device_properties(selected_gpu).total_memory // (1024**3)  # GB
            print(f"GPU 설정 완료!")
            print(f"    - 선택된 GPU: {selected_gpu} ({gpu_name})")
            print(f"    - 메모리: {total_memory}GB")
            print(f"    - 선택 이유: {reason}")
            
            # 전체 GPU 상태 요약
            gpu_info = get_gpu_memory_usage()
            print(f"\n전체 GPU 상태:")
            for gpu_id in sorted(gpu_info.keys()):
                info = gpu_info[gpu_id]
                status = "🟢" if info['usage_percent'] < memory_threshold else "🔴"
                print(f"   {status} GPU {gpu_id}: {info['usage_percent']:.1f}% ({info['used']}/{info['total']} MB)")
        
        return device, selected_gpu
        
    except RuntimeError as e:
        if verbose:
            print(f"GPU 설정 실패: {e}")
            print("CPU 모드로 전환합니다.")
        
        device = torch.device('cpu')
        return device, -1  # -1은 CPU를 의미


def print_gpu_status():
    """
    현재 모든 GPU의 상태를 출력
    """
    if not torch.cuda.is_available():
        print("CUDA 사용 불가능")
        return
    
    print("==========GPU 상태 정보==========")
    
    gpu_info = get_gpu_memory_usage()
    
    for gpu_id in sorted(gpu_info.keys()):
        info = gpu_info[gpu_id]
        gpu_name = torch.cuda.get_device_name(gpu_id) if torch.cuda.is_available() else "Unknown"
        
        if info['usage_percent'] < 50:
            status_icon = "🟢"
        elif info['usage_percent'] < 80:
            status_icon = "🟡"
        else:
            status_icon = "🔴"
        
        print(f"{status_icon} GPU {gpu_id}: {gpu_name}")
        print(f"    - 메모리: {info['used']}/{info['total']} MB ({info['usage_percent']:.1f}%)")
        print(f"    - 상태: {'사용 가능' if info['usage_percent'] < 80 else '사용 중'}")
        print()


if __name__ == "__main__":
    # 모듈 테스트
    print("GPU Utils 테스트")
    print_gpu_status()
    
    try:
        device, gpu_id = setup_gpu_device(preferred_gpu=1, verbose=True)
        print(f"\n최종 설정: {device}")
    except Exception as e:
        print(f"테스트 실패: {e}")