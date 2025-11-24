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
    import matplotlib.pyplot as plt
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