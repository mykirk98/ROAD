#!/usr/bin/env python3
"""
Autoencoder 모델 성능 비교 및 분석 스크립트
"""

import torch
import torch.nn as nn
from core.autoencoder import (
    get_autoencoder, 
    get_lightweight_autoencoder, 
    get_optimized_autoencoder
)
import time
import psutil
import os
from tools.constants import OUT_CHANNELS


def count_parameters(model):
    """모델의 파라미터 수 계산"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def measure_inference_time(model, device, num_runs=100):
    """추론 시간 측정"""
    model.eval()
    dummy_input = torch.randn(1, 3, 256, 256).to(device)
    
    # 워밍업
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)
    
    # 실제 측정
    torch.cuda.synchronize()
    start_time = time.time()
    
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(dummy_input)
    
    torch.cuda.synchronize()
    end_time = time.time()
    
    avg_time = (end_time - start_time) / num_runs
    return avg_time * 1000  # ms 단위로 반환


def measure_memory_usage(model, device):
    """메모리 사용량 측정"""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    dummy_input = torch.randn(1, 3, 256, 256).to(device)
    model.eval()
    
    with torch.no_grad():
        output = model(dummy_input)
    
    peak_memory = torch.cuda.max_memory_allocated() / (1024**2)  # MB 단위
    return peak_memory


def analyze_model_architecture(model):
    """모델 아키텍처 분석"""
    total_params = count_parameters(model)
    
    # 레이어별 파라미터 수 계산
    layer_info = {}
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:  # leaf module만
            num_params = sum(p.numel() for p in module.parameters())
            if num_params > 0:
                layer_info[name] = num_params
    
    return total_params, layer_info


def compare_autoencoders():
    """세 가지 autoencoder 모델 성능 비교"""
    
    device = torch.device('cuda:6' if torch.cuda.is_available() else 'cpu')
    print(f"🔧 디바이스: {device}")
    print("=" * 80)
    
    # 모델들 생성
    models = {
        "Original": get_autoencoder(OUT_CHANNELS),
        "Lightweight": get_lightweight_autoencoder(OUT_CHANNELS), 
        "Optimized": get_optimized_autoencoder(OUT_CHANNELS)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\n📊 {name} Autoencoder 분석:")
        print("-" * 40)
        
        model = model.to(device)
        
        # 1. 파라미터 수 계산
        total_params, layer_info = analyze_model_architecture(model)
        results[name] = {'params': total_params}
        
        print(f"  📈 총 파라미터 수: {total_params:,}")
        print(f"  💾 모델 크기: {total_params * 4 / (1024**2):.2f} MB")
        
        # 2. 추론 시간 측정
        try:
            inference_time = measure_inference_time(model, device)
            results[name]['inference_time'] = inference_time
            print(f"  ⏱️  추론 시간: {inference_time:.2f} ms")
        except Exception as e:
            print(f"  ❌ 추론 시간 측정 실패: {e}")
            results[name]['inference_time'] = None
        
        # 3. 메모리 사용량 측정
        try:
            memory_usage = measure_memory_usage(model, device)
            results[name]['memory'] = memory_usage
            print(f"  🧠 메모리 사용량: {memory_usage:.2f} MB")
        except Exception as e:
            print(f"  ❌ 메모리 측정 실패: {e}")
            results[name]['memory'] = None
        
        # 4. 출력 크기 확인
        try:
            model.eval()
            dummy_input = torch.randn(1, 3, 256, 256).to(device)
            with torch.no_grad():
                output = model(dummy_input)
            print(f"  📐 출력 크기: {tuple(output.shape)}")
            results[name]['output_shape'] = tuple(output.shape)
        except Exception as e:
            print(f"  ❌ 출력 크기 확인 실패: {e}")
            results[name]['output_shape'] = None
    
    # 비교 요약
    print("\n" + "=" * 80)
    print("📋 성능 비교 요약:")
    print("=" * 80)
    
    # 파라미터 수 비교
    print("\n🔢 파라미터 수 비교:")
    for name, result in results.items():
        if result['params']:
            print(f"  {name:12}: {result['params']:8,} 개")
    
    # 추론 시간 비교
    print("\n⚡ 추론 시간 비교:")
    inference_times = {name: result['inference_time'] 
                      for name, result in results.items() 
                      if result['inference_time'] is not None}
    
    if inference_times:
        fastest = min(inference_times.items(), key=lambda x: x[1])
        for name, time_ms in inference_times.items():
            speedup = fastest[1] / time_ms if time_ms > 0 else 0
            status = "🏆" if name == fastest[0] else f"({speedup:.1f}x 느림)"
            print(f"  {name:12}: {time_ms:6.2f} ms {status}")
    
    # 메모리 사용량 비교
    print("\n🧠 메모리 사용량 비교:")
    memory_usages = {name: result['memory'] 
                    for name, result in results.items() 
                    if result['memory'] is not None}
    
    if memory_usages:
        lowest = min(memory_usages.items(), key=lambda x: x[1])
        for name, memory_mb in memory_usages.items():
            ratio = memory_mb / lowest[1] if lowest[1] > 0 else 0
            status = "🏆" if name == lowest[0] else f"({ratio:.1f}x 큼)"
            print(f"  {name:12}: {memory_mb:6.2f} MB {status}")
    
    # 추천 사항
    print("\n💡 추천 사항:")
    print("-" * 40)
    
    if results['Lightweight']['params'] and results['Original']['params']:
        param_reduction = (1 - results['Lightweight']['params'] / results['Original']['params']) * 100
        print(f"  • Lightweight: 파라미터 {param_reduction:.1f}% 감소로 경량화")
    
    if results['Optimized']['params']:
        print(f"  • Optimized: ResNet + Attention으로 성능 향상 기대")
        
    print(f"  • 실제 성능은 전체 훈련으로 확인 필요")
    
    return results


if __name__ == "__main__":
    results = compare_autoencoders()