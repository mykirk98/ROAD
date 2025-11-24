import matplotlib.pyplot as plt
import pandas as pd

def plot_metric_vs_latency(df, ae, channels, metric, pdn_order=None, show_labels=False, save_path=None, baseline_pdn=None, baseline_style='--', baseline_for_latency=True):
    """
    필터: `ae`와 `channels` 값을 기준으로 PDN들을 선택하여 가로축에 나열하고,
    세로축에는 지정한 `metric`(예: 'auroc_mvtec')의 평균과 `latency` 평균을 twin-y 축으로 그립니다.
    변경사항:
      - `baseline_pdn`을 지정하면 해당 PDN의 값은 x축에서 제거하되,
        metric과 latency의 '실제 값'을 그대로 플롯합니다 (shift하지 않음).
      - baseline은 y=baseline_value 위치에 점선으로 표시하고, 레전드에 실제 baseline 값으로 표기합니다.
      - 왼쪽/오른쪽 축의 tick과 spine 색깔을 각 지표 색과 일치시킵니다.
    반환값: (group_original, group_plotted) — 원본 그룹(평균)과 플롯에 사용된 DataFrame(기준 제거 포함)
    """
    allowed_metrics = ['auroc_mvtec','aupro_mvtec','auroc_logical','auroc_struct','auroc_mean',
                       'aupro_logical','aupro_struct','aupro_mean']
    if metric not in allowed_metrics:
        raise ValueError(f"metric must be one of {allowed_metrics}, got: {metric}")
    # 필터 적용
    sub = df[(df['ae'] == ae) & (df['channels'] == channels)].copy()
    if sub.shape[0] == 0:
        print(f"No rows found for ae={ae} & channels={channels}")
        return None
    # PDN 순서 결정
    if pdn_order is None:
        pdn_order = []
        for v in sub['pdn']:
            if v not in pdn_order:
                pdn_order.append(v)
    # 그룹 후 평균 계산 및 reindex
    group = sub.groupby('pdn', sort=False).agg({metric:'mean','latency':'mean'}).reindex(pdn_order)
    group = group.dropna(how='all')
    if group.shape[0] == 0:
        print('No PDNs remain after reindexing with the provided pdn_order')
        return None
    # baseline 처리: baseline PDN은 x축에서 제거하지만 값은 shift하지 않음
    group_out = group.copy()
    baseline_exists = False
    baseline_vals = {}
    if baseline_pdn is not None:
        if baseline_pdn in group_out.index:
            baseline_exists = True
            baseline_vals['metric'] = group_out.loc[baseline_pdn, metric]
            baseline_vals['latency'] = group_out.loc[baseline_pdn, 'latency']
            # 플롯용 DataFrame: baseline PDN 행은 제거하여 x축에 표시되지 않게 함
            group_plot = group_out.drop(index=baseline_pdn).copy()
        else:
            print(f"Warning: baseline_pdn={baseline_pdn} not found in selected PDNs — ignoring baseline")
            group_plot = group_out.copy()
    else:
        group_plot = group_out.copy()
    # 색상 변수
    metric_color = 'tab:blue'
    latency_color = 'tab:red'
    # Plot
    fig, ax1 = plt.subplots(figsize=(12,5))
    ax2 = ax1.twinx()
    x = list(range(len(group_plot)))
    # Metric (왼쪽 축) — 실제 값 플롯
    ax1.plot(x, group_plot[metric], marker='o', color=metric_color, label=f"{metric} (mean)")
    # Latency (오른쪽 축) — 실제 값 플롯
    ax2.plot(x, group_plot['latency'], marker='s', color=latency_color, label='latency (mean)')
    # baseline 선 그리기(실제 값 위치에) — 색상을 각 지표와 맞춤
    if baseline_exists:
        ax1.axhline(baseline_vals['metric'], color=metric_color, linestyle=baseline_style, linewidth=1, label=f"{baseline_pdn} baseline ({metric}={baseline_vals['metric']:.2f})")
        if baseline_for_latency:
            ax2.axhline(baseline_vals['latency'], color=latency_color, linestyle=baseline_style, linewidth=1, label=f"{baseline_pdn} baseline (latency={baseline_vals['latency']:.3f})")
    # x ticks/labels
    ax1.set_xticks(x)
    ax1.set_xticklabels(group_plot.index, rotation=0, ha='center')
    ax1.set_xlabel('PDN')
    # 축 라벨 색 지정
    ax1.set_ylabel(f"{metric} (mean)", color=metric_color)
    ax2.set_ylabel('latency (ms, mean)', color=latency_color)
    # tick과 spine 색상도 지표 색과 맞추기
    ax1.tick_params(axis='y', colors=metric_color)
    ax2.tick_params(axis='y', colors=latency_color)
    try:
        ax1.spines['left'].set_color(metric_color)
        ax2.spines['right'].set_color(latency_color)
    except Exception:
        pass
    ax1.grid(True, axis='y', linestyle='--', alpha=0.5)
    # legend 합치기
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1+lines2, labels1+labels2, loc='upper left')
    # 값 라벨 표시 옵션 (실제 값)
    if show_labels:
        for i, (idx, row) in enumerate(group_plot.iterrows()):
            ax1.text(i, row[metric], f"{row[metric]:.2f}", fontsize=8, ha='left', va='bottom', color=metric_color)
            ax2.text(i, row['latency'], f"{row['latency']:.3f}", fontsize=8, ha='right', va='bottom', color=latency_color)
    plt.title(f"PDNs (ae={ae}, channels={channels})  &  {metric} vs latency " + (f' — baseline: {baseline_pdn}' if baseline_pdn else ''))
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200)
        print(f"Saved figure to {save_path}")
    plt.show()
    return group, group_plot

def plot_metric_vs_latency_with_baseline_compare(df, ae, channels, metric, pdn_order=None, show_labels=False, label_fontsize=10, save_path=None, baseline_style='--', baseline_for_latency=True, show_legend_title=True):
    """
    PDN-S (ae='original', channels=384)를 항상 baseline으로 사용하는 버전입니다.
    - baseline_pdn 인자는 사용하지 않습니다.
    - 사용자가 어떤 `ae`와 `channels`를 지정하든 관계없이, baseline 값은 전체 `df`에서
      `pdn=='PDN-S' & ae=='original' & channels==384`의 평균으로 계산됩니다.
    - 현재 선택이 baseline (ae=='original' & channels==384)인 경우, x축에서 PDN-S 행을 제거합니다.
    - 현재 선택이 baseline이 아닌 경우, PDN-S가 선택된 PDN 목록에 없으면 baseline 값을
      x축에 추가하여 직접 비교할 수 있도록 합니다.
    반환값: (group_original, group_plotted)
    """
    allowed_metrics = ['auroc_mvtec','aupro_mvtec','auroc_logical','auroc_struct','auroc_mean',
                       'aupro_logical','aupro_struct','aupro_mean']
    if metric not in allowed_metrics:
        raise ValueError(f"metric must be one of {allowed_metrics}, got: {metric}")

    # 선택된 서브셋
    sub = df[(df['ae'] == ae) & (df['channels'] == channels)].copy()
    if sub.shape[0] == 0:
        print(f"No rows found for ae={ae} & channels={channels}")
        return None

    # PDN 순서 결정 — 필요 시 PDN-S를 포함하도록 확장
    is_selection_baseline = (ae == 'original' and int(channels) == 384)
    if pdn_order is None:
        pdn_order = []
        for v in sub['pdn']:
            if v not in pdn_order:
                pdn_order.append(v)
    else:
        # 복사하여 수정
        pdn_order = list(pdn_order)
    if (not is_selection_baseline) and ('PDN-S' not in pdn_order):
        pdn_order.append('PDN-S')

    # 그룹화 및 평균
    group = sub.groupby('pdn', sort=False).agg({metric: 'mean', 'latency': 'mean'}).reindex(pdn_order)
    group = group.dropna(how='all')
    if group.shape[0] == 0:
        print('No PDNs remain after reindexing with the provided pdn_order')
        return None

    # baseline (PDN-S, original, channels=384) 값을 전체 df에서 계산
    baseline_df = df[(df['pdn'] == 'PDN-S') & (df['ae'] == 'original') & (df['channels'] == 384)]
    baseline_exists = False
    baseline_vals = {}
    if baseline_df.shape[0] > 0:
        baseline_exists = True
        baseline_vals['metric'] = baseline_df[metric].mean()
        baseline_vals['latency'] = baseline_df['latency'].mean()
    else:
        print("Warning: PDN-S baseline (ae='original', channels=384) not found in df — no baseline will be drawn")

    # 플롯용 DataFrame 준비
    group_plot = group.copy()
    # 선택이 baseline이면 x축에서 PDN-S 제거(있다면)
    if is_selection_baseline:
        if 'PDN-S' in group_plot.index:
            group_plot = group_plot.drop(index='PDN-S')
    else:
        # 선택이 baseline이 아니고 PDN-S가 없으면 baseline 값을 추가하여 직접 비교
        if baseline_exists and ('PDN-S' not in group_plot.index):
            rowdf = pd.DataFrame({metric: [baseline_vals['metric']], 'latency': [baseline_vals['latency']]}, index=['PDN-S'])
            group_plot = pd.concat([group_plot, rowdf])

    # 색상 변수
    metric_color = 'tab:blue'
    latency_color = 'tab:red'

    # Plot
    fig, ax1 = plt.subplots(figsize=(12,5))
    ax2 = ax1.twinx()
    x = list(range(len(group_plot)))
    # Metric (왼쪽 축) — 실제 값 플롯
    ax1.plot(x, group_plot[metric], marker='o', color=metric_color, label=f"{metric}")
    # Latency (오른쪽 축)
    ax2.plot(x, group_plot['latency'], marker='s', color=latency_color, label='latency')

    # baseline 선 그리기(항상 PDN-S 기준 실제 값)
    if baseline_exists:
        ax1.axhline(baseline_vals['metric'], color=metric_color, linestyle=baseline_style, linewidth=1,
                    label=f"PDN-S baseline ({metric}={baseline_vals['metric']:.2f})")
        if baseline_for_latency:
            ax2.axhline(baseline_vals['latency'], color=latency_color, linestyle=baseline_style, linewidth=1,
                        label=f"PDN-S baseline (latency={baseline_vals['latency']:.3f})")

    # x ticks/labels
    ax1.set_xticks(x)
    ax1.set_xticklabels(group_plot.index, rotation=0, ha='center')
    ax1.set_xlabel('PDN')
    # 축 라벨 색 지정
    ax1.set_ylabel(f"{metric}", color=metric_color)
    ax2.set_ylabel('latency (ms)', color=latency_color)
    # tick과 spine 색상도 지표 색과 맞추기
    ax1.tick_params(axis='y', colors=metric_color)
    ax2.tick_params(axis='y', colors=latency_color)
    try:
        ax1.spines['left'].set_color(metric_color)
        ax2.spines['right'].set_color(latency_color)
    except Exception:
        pass
    ax1.grid(True, axis='y', linestyle='--', alpha=0.5)

    # legend 합치기 또는 baseline 값을 y축 옆에 표시
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    if show_legend_title:
        ax1.legend(lines1+lines2, labels1+labels2, loc='upper left')
    else:
        # legend/title 비활성화 시, baseline 값이 있으면 점선의 왼쪽 끝(첫 x 위치) 근처에 표시
        if baseline_exists:
            try:
                # x 좌표(첫번째 플롯 위치)
                x_pos = x[0] if len(x) > 0 else 0
                # 작은 오프셋을 줘서 마커와 겹치지 않게 함 (data 단위)
                offset = 0.1
                ax1.text(x_pos + offset, baseline_vals['metric'], f"{baseline_vals['metric']:.2f}",
                         transform=ax1.transData, va='center', ha='left', color=metric_color, fontsize=label_fontsize, backgroundcolor='white')
                ax2.text(x_pos + offset, baseline_vals['latency'], f"{baseline_vals['latency']:.3f}",
                         transform=ax2.transData, va='center', ha='left', color=latency_color, fontsize=label_fontsize, backgroundcolor='white')
            except Exception:
                pass

    # 값 라벨 표시 옵션 (실제 값)
    if show_labels:
        for i, (idx, row) in enumerate(group_plot.iterrows()):
            ax1.text(i, row[metric], f"{row[metric]:.2f}", fontsize=label_fontsize, ha='left', va='bottom', color=metric_color)
            ax2.text(i, row['latency'], f"{row['latency']:.3f}", fontsize=label_fontsize, ha='right', va='bottom', color=latency_color)

    if show_legend_title:
        plt.title(f"PDNs (ae={ae} & channels={channels})  &  {metric} vs latency — baseline: PDN-S (original, 384)")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200)
        print(f"Saved figure to {save_path}")
    plt.show()
    return group, group_plot

if __name__ == "__main__":
    rows = [
    {"pdn": "PDN-RF27",
     "ae": "original",
     "channels": 384,
     "auroc_mvtec": 96.7,
     "aupro_mvtec": 94.1,
     "auroc_logical": 85.2,
     "auroc_struct": 92.6,
     "auroc_mean": 88.9,
     "aupro_logical": 74.7,
        "aupro_struct": 78.6,
        "aupro_mean": 76.6,
     "latency": 1.208,
        "latency_ratio":  -28.6
     },
    
    {"pdn": "PDN-RF27",
     "ae": "original",
     "channels": 256,
     "auroc_mvtec": 96.4,
     "aupro_mvtec": 94.2,
     "auroc_logical": 83.8,
     "auroc_struct": 91.0,
        "auroc_mean": 87.4,
        "aupro_logical": 75.1,
        "aupro_struct": 77.9,
        "aupro_mean": 76.5,
        "latency": 1.190,
        "latency_ratio":  -29.6
     },
    
    {"pdn": "PDN-RF27",
     "ae": "6down6up",
     "channels": 384,
     "auroc_mvtec": 96.1,
     "aupro_mvtec": 94.0,
        "auroc_logical": 77.5,
        "auroc_struct": 89.4,
        "auroc_mean": 83.5,
        "aupro_logical": 69.4,
        "aupro_struct": 76.1,
        "aupro_mean": 72.8,
        "latency": 1.157,
        "latency_ratio":  -31.6
     },
    
    {"pdn": "PDN-RF27",
     "ae": "6down6up",
     "channels": 256,
        "auroc_mvtec": 96.1,
        "aupro_mvtec": 94.0,
            "auroc_logical": 78.9,
            "auroc_struct": 92.2,
            "auroc_mean": 85.5,
            "aupro_logical": 69.7,
            "aupro_struct": 77.8,
            "aupro_mean": 73.7,
            "latency": 1.141,
            "latency_ratio":  -32.5
     },
    
    
    
    {"pdn": "PDN-RF31",
     "ae": "original",
     "channels": 384,
        "auroc_mvtec": 96.3,
        "aupro_mvtec": 94.8,
        "auroc_logical": 86.6,
        "auroc_struct": 92.6,
        "auroc_mean": 89.6,
        "aupro_logical": 77.1,
        "aupro_struct": 79.6,
        "aupro_mean": 78.3,
        "latency": 1.152,
        "latency_ratio":  -31.9
     },
    
    {"pdn": "PDN-RF31",
     "ae": "original",
     "channels": 256,
        "auroc_mvtec": 96.1,
        "aupro_mvtec": 94.6,
        "auroc_logical": 84.9,
        "auroc_struct": 91.4,
        "auroc_mean": 88.2,
        "aupro_logical": 76.7,
        "aupro_struct": 80.0,
        "aupro_mean": 78.3,
        "latency": 1.149,
        "latency_ratio":  -32.1
     },
    
    {"pdn": "PDN-RF31",
     "ae": "6down6up",
     "channels": 384,
     "auroc_mvtec": 95.9,
        "aupro_mvtec": 94.4,
        "auroc_logical": 80.4,
        "auroc_struct": 92.1,
        "auroc_mean": 86.3,
        "aupro_logical": 69.2,
        "aupro_struct": 78.3,
        "aupro_mean": 73.8,
        "latency": 1.106,
        "latency_ratio":  -34.6
     },
    
    {"pdn": "PDN-RF31",
     "ae": "6down6up",
     "channels": 256,
     "auroc_mvtec": 96.2,
        "aupro_mvtec": 94.6,
        "auroc_logical": 77.9,
        "auroc_struct": 89.5,
        "auroc_mean": 83.7,
        "aupro_logical": 70.0,
        "aupro_struct": 78.9,
        "aupro_mean": 74.5,
        "latency": 1.091,
        "latency_ratio":  -35.5
     },
    
    
    
   #  {"pdn": "conv3x3_rf35",
   #   "ae": "original",
   #   "channels": 384,
   #   "auroc_mvtec": 96.5,
   #      "aupro_mvtec": 94.6,
   #      "auroc_logical": 85.2,
   #      "auroc_struct": 91.4,
   #      "auroc_mean": 88.3,
   #      "aupro_logical": 74.9,
   #      "aupro_struct": 80.5,
   #      "aupro_mean": 77.7,
   #      "latency": 1.273,
   #      "latency_ratio":  -24.7
   #   },
    
   #  {"pdn": "conv3x3_rf35",
   #   "ae": "original",
   #   "channels": 256,
   #   "auroc_mvtec": 96.2,
   #   "aupro_mvtec": 94.5,
   #      "auroc_logical": 85.7,
   #      "auroc_struct": 93.1,
   #      "auroc_mean": 89.4,
   #      "aupro_logical": 74.0,
   #      "aupro_struct": 80.3,
   #      "aupro_mean": 77.1,
   #      "latency": 1.257,
   #      "latency_ratio":  -25.7
   #   },
    
   #  {"pdn": "conv3x3_rf35",
   #   "ae": "6down6up",
   #   "channels": 384,
   #      "auroc_mvtec": 95.5,
   #          "aupro_mvtec": 94.4,
   #          "auroc_logical": 81.4,
   #          "auroc_struct": 92.4,
   #          "auroc_mean": 86.9,
   #          "aupro_logical": 69.5,
   #          "aupro_struct": 79.6,
   #          "aupro_mean": 74.5,
   #          "latency": 1.225,
   #          "latency_ratio":  -27.6
   #   },
    
   #  {"pdn": "conv3x3_rf35",
   #   "ae": "6down6up",
   #   "channels": 256,
   #      "auroc_mvtec": 96.3,
   #          "aupro_mvtec": 94.3,
   #          "auroc_logical": 83.0,
   #          "auroc_struct": 92.8,
   #          "auroc_mean": 87.9,
   #          "aupro_logical": 69.0,
   #          "aupro_struct": 80.1,
   #          "aupro_mean": 74.5,
   #          "latency": 1.214,
   #          "latency_ratio":  -28.2
   #   },
    
    
    
    {"pdn": "PDN-RF39",
     "ae": "original",
     "channels": 384,
     "auroc_mvtec": 96.5,
     "aupro_mvtec": 94.7,
        "auroc_logical": 87.9,
        "auroc_struct": 92.5,
        "auroc_mean": 90.2,
        "aupro_logical": 76.5,
        "aupro_struct": 81.3,
        "aupro_mean": 78.9,
        "latency": 1.222,
        "latency_ratio":  -27.7
     },
    
    {"pdn": "PDN-RF39",
     "ae": "original",
     "channels": 256,
     "auroc_mvtec": 96.2,
     "aupro_mvtec": 95.0,
     "auroc_logical": 84.9,
        "auroc_struct": 92.1,
        "auroc_mean": 88.5,
        "aupro_logical": 75.7,
        "aupro_struct": 81.0,
        "aupro_mean": 78.3,
        "latency": 1.196,
        "latency_ratio":  -29.3
     },
    
    {"pdn": "PDN-RF39",
     "ae": "6down6up",
     "channels": 384,
     "auroc_mvtec": 96.5,
     "aupro_mvtec": 94.6,
        "auroc_logical": 84.6,
        "auroc_struct": 92.9,
        "auroc_mean": 88.7,
        "aupro_logical": 72.0,
        "aupro_struct": 80.7,
        "aupro_mean": 76.4,
        "latency": 1.153,
        "latency_ratio":  -31.8
     },
    
    {"pdn": "PDN-RF39",
     "ae": "6down6up",
     "channels": 256,
        "auroc_mvtec": 96.3,
            "aupro_mvtec": 94.9,
            "auroc_logical": 83.9,
            "auroc_struct": 92.1,
            "auroc_mean": 88.0,
            "aupro_logical": 71.0,
            "aupro_struct": 79.7,
            "aupro_mean": 75.4,
            "latency": 1.147,
            "latency_ratio":  -32.2
     },
    
    
    
    {"pdn": "PDN-RF43",
     "ae": "original",
     "channels": 384,
        "auroc_mvtec": 96.4,
        "aupro_mvtec": 95.0,
            "auroc_logical": 87.7,
            "auroc_struct": 92.7,
            "auroc_mean": 90.2,
            "aupro_logical": 74.1,
            "aupro_struct": 81.3,
            "aupro_mean": 77.7,
            "latency": 1.298,
            "latency_ratio":  -23.2
     },
    
    {"pdn": "PDN-RF43",
     "ae": "original",
     "channels": 256,
     "auroc_mvtec": 96.5,
        "aupro_mvtec": 94.7,
        "auroc_logical": 85.7,
        "auroc_struct": 91.7,
        "auroc_mean": 88.7,
        "aupro_logical": 75.9,
        "aupro_struct": 81.2,
        "aupro_mean": 78.5,
        "latency": 1.281,
        "latency_ratio":  -24.2
     },
    
    {"pdn": "PDN-RF43",
     "ae": "6down6up",
     "channels": 384,
        "auroc_mvtec": 95.8,
        "aupro_mvtec": 94.7,
            "auroc_logical": 83.3,
            "auroc_struct": 91.7,
            "auroc_mean": 87.5,
            "aupro_logical": 70.8,
            "aupro_struct": 80.3,
            "aupro_mean": 75.6,
            "latency": 1.272,
            "latency_ratio":  -24.8
     },
    
    {"pdn": "PDN-RF43",
     "ae": "6down6up",
     "channels": 256,
        "auroc_mvtec": 96.5,
            "aupro_mvtec": 94.7,
            "auroc_logical": 85.8,
            "auroc_struct": 93.3,
            "auroc_mean": 89.5,
            "aupro_logical": 72.0,
            "aupro_struct": 80.9,
            "aupro_mean": 76.4,
            "latency": 1.221,
            "latency_ratio":  -27.8
     },
    
    
    
    {"pdn": "PDN-RF51",
     "ae": "original",
     "channels": 384,
     "auroc_mvtec": 96.8,
        "aupro_mvtec": 94.9,
        "auroc_logical": 86.8,
        "auroc_struct": 93.2,
        "auroc_mean": 90.0,
        "aupro_logical": 74.8,
        "aupro_struct": 82.4,
        "aupro_mean": 78.6,
        "latency": 1.583,
        "latency_ratio":  -6.4
     
     },
    
    {"pdn": "PDN-RF51",
     "ae": "original",
     "channels": 256,
        "auroc_mvtec": 97.3,
            "aupro_mvtec": 94.9,
            "auroc_logical": 88.0,
            "auroc_struct": 92.6,
            "auroc_mean": 90.3,
            "aupro_logical": 75.9,
            "aupro_struct": 82.2,
            "aupro_mean": 79.1,
            "latency": 1.518,
            "latency_ratio":  -10.2
     },
    
    {"pdn": "PDN-RF51",
     "ae": "6down6up",
     "channels": 384,
        "auroc_mvtec": 97.0,
            "aupro_mvtec": 94.8,
            "auroc_logical": 85.6,
            "auroc_struct": 92.2,
            "auroc_mean": 88.9,
            "aupro_logical": 71.7,
            "aupro_struct": 80.8,
            "aupro_mean": 76.3,
            "latency": 1.501,
            "latency_ratio":  -11.2
     },
    
    {"pdn": "PDN-RF51",
     "ae": "6down6up",
     "channels": 256,
        "auroc_mvtec": 97.1,
            "aupro_mvtec": 94.5,
            "auroc_logical": 85.5,
            "auroc_struct": 93.2,
            "auroc_mean": 89.4,
            "aupro_logical": 71.8,
            "aupro_struct": 81.6,
            "aupro_mean": 76.7,
            "latency": 1.447,
            "latency_ratio":  -14.4
     },
    
    
    
    {"pdn": "PDN-RF59",
     "ae": "original",
     "channels": 384,
        "auroc_mvtec": 96.4,
            "aupro_mvtec": 94.5,
            "auroc_logical": 85.0,
            "auroc_struct": 93.3,
            "auroc_mean": 89.2,
            "aupro_logical": 75.1,
            "aupro_struct": 82.3,
            "aupro_mean": 78.7,
            "latency": 1.891,
            "latency_ratio":  11.8
     },
    
    {"pdn": "PDN-RF59",
     "ae": "original",
     "channels": 256,
        "auroc_mvtec": 96.8,
            "aupro_mvtec": 94.6,
            "auroc_logical": 86.6,
            "auroc_struct": 93.4,
            "auroc_mean": 90.0,
            "aupro_logical": 75.0,
            "aupro_struct": 82.3,
            "aupro_mean": 78.7,
            "latency": 1.833,
            "latency_ratio":  8.4
     },
    
    {"pdn": "PDN-RF59",
     "ae": "6down6up",
     "channels": 384,
        "auroc_mvtec": 96.7,
        "aupro_mvtec": 94.3,
            "auroc_logical": 84.3,
            "auroc_struct": 91.6,
            "auroc_mean": 88.0,
            "aupro_logical": 72.4,
            "aupro_struct": 80.3,
            "aupro_mean": 76.4,
            "latency": 1.807,
            "latency_ratio":  6.9
     },
    
    {"pdn": "PDN-RF59",
     "ae": "6down6up",
     "channels": 256,
        "auroc_mvtec": 96.8,
        "aupro_mvtec": 94.3,
            "auroc_logical": 84.7,
            "auroc_struct": 93.1,
            "auroc_mean": 88.9,
            "aupro_logical": 71.1,
            "aupro_struct": 82.1,
            "aupro_mean": 76.6,
            "latency": 1.755,
            "latency_ratio":  3.8
     },
    
    
   
    {"pdn": "PDN-S",
     "ae": "original",
     "channels": 384,
     "auroc_mvtec": 98.0,
     "aupro_mvtec": 95.0,
     "auroc_logical": 85.8,
     "auroc_struct": 92.7,
     "auroc_mean": 89.2,
     "aupro_logical": 75.9,
     "aupro_struct": 80.0,
     "aupro_mean": 78.0,
     "latency": 1.691,
     "latency_ratio":  0.0},
    
    {"pdn": "PDN-S",
     "ae": "original",
     "channels": 256,
     "auroc_mvtec": 97.9,
     "aupro_mvtec": 95.1,
     "auroc_logical": 86.2,
     "auroc_struct": 93.0,
     "auroc_mean": 89.6,
     "aupro_logical": 76.6,
     "aupro_struct": 80.7,
     "aupro_mean": 78.7,
     "latency": 1.522,
     "latency_ratio":  -10.0},
    
    {"pdn": "PDN-S",
     "ae": "6down6up",
     "channels": 384,
     "auroc_mvtec": 97.8,
     "aupro_mvtec": 94.9,
     "auroc_logical": 83.4,
     "auroc_struct": 91.6,
     "auroc_mean": 87.5,
     "aupro_logical": 72.0,
     "aupro_struct": 78.9,
     "aupro_mean": 75.5,
     "latency": 1.594,
     "latency_ratio":  -5.7},
    
    {"pdn": "PDN-S",
    "ae": "6down6up",
    "channels": 256,
    "auroc_mvtec": 97.3,
    "aupro_mvtec": 95.0,
    "auroc_logical": 80.8,
    "auroc_struct": 92.2,
    "auroc_mean": 86.5,
    "aupro_logical": 70.2,
    "aupro_struct": 79.4,
    "aupro_mean": 74.8,
    "latency": 1.446,
    "latency_ratio":  -14.5}
]