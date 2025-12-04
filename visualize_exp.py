import matplotlib.pyplot as plt
import pandas as pd

# 기본 metric -> 색상 매핑 (함수 인자로 받지 않고 내재적으로 사용)
# 필요한 경우 이 딕셔너리의 값을 수정하세요.
DEFAULT_METRIC_COLORS = {
    'MVTec AD AUROC': 'tab:green',
    'MVTec AD AUPRO': 'tab:green',
    'MVTec LOCO Logical AUROC': 'tab:blue',
    'MVTec LOCO Structural AUROC': 'tab:orange',
    'MVTec LOCO Mean AUROC': 'tab:purple',
    'MVTec LOCO Logical AUPRO': 'tab:blue',
    'MVTec LOCO Structural AUPRO': 'tab:orange',
    'MVTec LOCO Mean AUPRO': 'tab:purple',
    'latency': 'tab:red'
}

# y-axis label font sizes (module-level constants; not exposed as function parameters)
Y_AXIS_LABEL_FONTSIZE = 14
Y_AXIS_TICK_FONTSIZE = 10
# per-point label font size (module-level)
LABEL_FONT_SIZE = 10


def plot_two_metrics_with_baseline_compare(df, ae, ch, left_metric, right_metric, show_labels=True, label_fontsize=10, show_legend=False, show_title=False, show_baseline_labels=True):
    """
    왼쪽/오른쪽에 각각 하나의 metric만 표시하는 단순화된 버전.
    - 인자: `df, ae, ch, left_metric, right_metric, show_labels, label_fontsize, show_legend, show_title`
    - `right_metric`으로 `"latency"`를 넘기면 오른쪽 축에 latency를 표시합니다.
    - baseline_style은 내부에서 항상 `'--'`로 사용합니다.
    - PDN 순서는 입력 데이터의 순서를 따르고, 선택이 baseline이 아니면 PDN-S를 끝에 추가하여 비교합니다.
    반환값: (group, group_plot)
    """
    baseline_style = '--'
    allowed_metrics = ['MVTec AD AUROC','MVTec AD AUPRO','MVTec LOCO Logical AUROC','MVTec LOCO Structural AUROC','MVTec LOCO Mean AUROC',
                       'MVTec LOCO Logical AUPRO','MVTec LOCO Structural AUPRO','MVTec LOCO Mean AUPRO','latency']
    if left_metric not in allowed_metrics or right_metric not in allowed_metrics:
        raise ValueError(f"left_metric and right_metric must be one of {allowed_metrics}")

    # 선택된 서브셋
    sub = df[(df['AE'] == ae) & (df['ch'] == ch)].copy()
    if sub.shape[0] == 0:
        print(f"No rows found for AE={ae} & channels={ch}")
        return None

    # PDN 순서 결정
    pdn_order = []
    for v in sub['PDN']:
        if v not in pdn_order:
            pdn_order.append(v)

    is_selection_baseline = (ae == 'original' and int(ch) == 384)
    if (not is_selection_baseline) and ('PDN-S' not in pdn_order):
        pdn_order.append('PDN-S')

    # 대표값: 각 PDN의 첫 행 사용
    cols = [left_metric]
    if right_metric != 'latency':
        cols.append(right_metric)
    cols.append('latency')
    group = sub.drop_duplicates(subset='PDN', keep='first').set_index('PDN')[cols].reindex(pdn_order)
    group = group.dropna(how='all')
    if group.shape[0] == 0:
        print('No PDNs remain after reindexing with the provided pdn_order')
        return None

    # baseline (PDN-S original 384)
    baseline_df = df[(df['PDN'] == 'PDN-S') & (df['AE'] == 'original') & (df['ch'] == 384)]
    baseline_exists = False
    baseline_vals = {}
    if baseline_df.shape[0] > 0:
        # dataset contains single representative rows per PDN — avoid mean(), use first row directly
        baseline_exists = True
        b0 = baseline_df.iloc[0]
        baseline_vals[left_metric] = b0[left_metric]
        if right_metric == 'latency':
            baseline_vals['latency'] = b0['latency']
        else:
            baseline_vals[right_metric] = b0[right_metric]
    else:
        print("Warning: PDN-S baseline (AE='original', ch=384) not found in df — no baseline will be drawn")

    # 플롯용 DataFrame 준비
    group_plot = group.copy()
    if is_selection_baseline and 'PDN-S' in group_plot.index:
        group_plot = group_plot.drop(index='PDN-S')
    else:
        if baseline_exists and ('PDN-S' not in group_plot.index):
            row = {left_metric: baseline_vals.get(left_metric, float('nan'))}
            if right_metric == 'latency':
                row['latency'] = baseline_vals.get('latency', float('nan'))
            else:
                row[right_metric] = baseline_vals.get(right_metric, float('nan'))
            rowdf = pd.DataFrame(row, index=['PDN-S'])
            group_plot = pd.concat([group_plot, rowdf])

    # 색상: 모듈 레벨 DEFAULT_METRIC_COLORS를 사용하고, 없으면 prop_cycle에서 fallback
    prop_cycle = plt.rcParams['axes.prop_cycle'].by_key().get('color') or ['tab:blue', 'tab:orange']
    metric_colors = DEFAULT_METRIC_COLORS
    left_color = metric_colors.get(left_metric, prop_cycle[0])
    right_key = 'latency' if right_metric == 'latency' else right_metric
    right_color = metric_colors.get(right_key, prop_cycle[1] if len(prop_cycle) > 1 else 'tab:red')

    # Plot
    fig, ax1 = plt.subplots(figsize=(12,5))
    ax2 = ax1.twinx()
    n = len(group_plot)
    x = list(range(n))
    # Use numpy-like sequences for plotting values (pandas Series -> numpy array under the hood)
    left_vals = group_plot[left_metric].to_numpy()
    ax1.plot(x, left_vals, marker='o', color=left_color, label=left_metric)
    # right metric (could be latency)
    if right_metric == 'latency':
        right_vals = group_plot['latency'].to_numpy()
        ax2.plot(x, right_vals, marker='s', color=right_color, label='latency')
    else:
        right_vals = group_plot[right_metric].to_numpy()
        ax2.plot(x, right_vals, marker='s', color=right_color, label=right_metric)

    # baseline lines
    if baseline_exists:
        if left_metric in baseline_vals:
            # include baseline in legend by providing a label
            ax1.axhline(baseline_vals[left_metric], color=left_color, linestyle=baseline_style, linewidth=1,
                        label=f"EfficientAD-S {left_metric}")
        if 'latency' in baseline_vals and right_metric == 'latency':
            ax2.axhline(baseline_vals['latency'], color=right_color, linestyle=baseline_style, linewidth=1,
                        label="EfficientAD-S latency")
        elif right_metric in baseline_vals:
            ax2.axhline(baseline_vals[right_metric], color=right_color, linestyle=baseline_style, linewidth=1,
                        label=f"EfficientAD-S {right_metric}")

    # x ticks/labels
    ax1.set_xticks(x)
    ax1.set_xticklabels(group_plot.index, rotation=0, ha='center')
    # reduce gap between x-axis ticks and the x-axis label
    ax1.set_xlabel('PDN', labelpad=6)

    # 왼쪽/오른쪽에 metric 이름을 수직(세로)로 표시 (각 축 색상을 적용)
    # 왼쪽: ax1의 좌측 바깥에 수직으로 표시 (색상 적용)
    ax1.text(-0.08, 0.5, left_metric, transform=ax1.transAxes, va='center', ha='center', fontsize=Y_AXIS_LABEL_FONTSIZE, rotation=90, color=left_color)
    # 오른쪽: ax2 축의 우측 바깥에 수직으로 표시 (색상 적용)
    # 오른쪽 y축 라벨: latency일 경우 단위를 표기합니다.
    right_label = f"{right_metric} (ms)" if right_metric == 'latency' else right_metric
    ax2.text(1.08, 0.5, right_label, transform=ax2.transAxes, va='center', ha='center', fontsize=Y_AXIS_LABEL_FONTSIZE, rotation=90, color=right_color)

    # y축 틱 색 지정: 왼쪽/오른쪽 축 틱 레이블 색상을 각각 할당
    ax1.tick_params(axis='y', labelsize=Y_AXIS_TICK_FONTSIZE, colors=left_color)
    ax2.tick_params(axis='y', labelsize=Y_AXIS_TICK_FONTSIZE, colors=right_color)
    try:
        ax1.spines['left'].set_color(left_color)
        ax2.spines['right'].set_color(right_color)
    except Exception:
        pass
    ax1.grid(True, axis='y', linestyle='--', alpha=0.5)

    # legend (independent) -> place figure-level legend centered below the plot
    if show_legend:
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        handles = lines1 + lines2
        labels = labels1 + labels2
        ncol = min(len(labels), 4) if len(labels) > 0 else 1
        # create a figure-level legend below the axes and ensure bottom margin
        # place legend slightly closer to the axes to reduce gap to x-axis label
        fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.05), ncol=ncol, frameon=False)
        # reduce bottom margin accordingly
        fig.subplots_adjust(bottom=0.01)

    # baseline labels (independent of legend)
    if show_baseline_labels and baseline_exists:
        try:
            x_min, x_max = ax1.get_xlim()
            x_span = x_max - x_min if x_max > x_min else 1.0
            inset = x_span * 0.02
            left_pos = x_min + inset
            right_pos = x_max - inset

            # left metric label
            if left_metric in baseline_vals:
                y0 = baseline_vals[left_metric]
                # non-latency metrics: show 1 decimal place
                ax1.annotate(f"{y0:.1f}", xy=(left_pos, y0), xytext=(6, 0), textcoords='offset points',
                             va='center', ha='left', color=left_color, fontsize=label_fontsize,
                             bbox=dict(facecolor='white', edgecolor='none', alpha=0.85))

            # right metric label (on ax2) - place at left end of the dashed baseline
            if right_metric == 'latency' and 'latency' in baseline_vals:
                y0 = baseline_vals['latency']
                # place right-metric baseline annotation at the far right and align right
                ax2.annotate(f"{y0:.3f}", xy=(right_pos, y0), xytext=(-6, 0), textcoords='offset points',
                             va='center', ha='right', fontsize=label_fontsize, color=right_color,
                             bbox=dict(facecolor='white', edgecolor='none', alpha=0.85))
            elif right_metric in baseline_vals:
                y0 = baseline_vals[right_metric]
                # non-latency right metric: show 1 decimal place; align to right edge
                ax2.annotate(f"{y0:.1f}", xy=(right_pos, y0), xytext=(-6, 0), textcoords='offset points',
                             va='center', ha='right', fontsize=label_fontsize, color=right_color,
                             bbox=dict(facecolor='white', edgecolor='none', alpha=0.85))
        except Exception:
            pass

    # show per-point labels
    if show_labels:
        for i, (idx, row) in enumerate(group_plot.iterrows()):
            # non-latency left metric: 1 decimal
            ax1.text(i, row[left_metric], f"{row[left_metric]:.1f}", fontsize=label_fontsize, ha='left', va='bottom', color=left_color)
            if right_metric == 'latency':
                ax2.text(i, row['latency'], f"{row['latency']:.3f}", fontsize=label_fontsize, ha='left', va='bottom', color=right_color)
            else:
                # non-latency right metric: 1 decimal
                ax2.text(i, row[right_metric], f"{row[right_metric]:.1f}", fontsize=label_fontsize, ha='left', va='bottom', color=right_color)

    if show_title:
        plt.title(f"PDNs (AE={ae} & channels={ch})  &  {left_metric} vs {right_metric} — baseline: PDN-S (original, 384)")
    plt.tight_layout()
    plt.show()
    return group, group_plot


def compare_metric_ae(df, ch, metric):
    """
    Compare a single `metric` between `AE='original'` and `AE='light'` for the given `ch`.

    Internalized display options (not function parameters):
      - show_labels = True
      - label_fontsize = LABEL_FONT_SIZE
      - show_legend = False
      - show_title = False
      - show_baseline_labels = True

    Returns a DataFrame indexed by PDN with columns `original` and `light`.
    Also plots the comparison (calls plt.show()).
    """
    # internalized display settings
    show_labels = True
    label_fontsize = LABEL_FONT_SIZE
    show_legend = True
    show_title = False
    show_baseline_labels = True

    allowed_metrics = ['MVTec AD AUROC','MVTec AD AUPRO','MVTec LOCO Logical AUROC','MVTec LOCO Structural AUROC','MVTec LOCO Mean AUROC',
                       'MVTec LOCO Logical AUPRO','MVTec LOCO Structural AUPRO','MVTec LOCO Mean AUPRO','latency']
    if metric not in allowed_metrics:
        raise ValueError(f"metric must be one of {allowed_metrics}")

    # collect per-AE series (take first row per PDN)
    s_orig = df[(df['AE'] == 'original') & (df['ch'] == ch)].drop_duplicates(subset='PDN', keep='first').set_index('PDN')
    s_6d = df[(df['AE'] == 'light') & (df['ch'] == ch)].drop_duplicates(subset='PDN', keep='first').set_index('PDN')

    # PDN order: preserve appearance order across both sets
    pdn_order = []
    for idx in list(s_orig.index) + list(s_6d.index):
        if idx not in pdn_order:
            pdn_order.append(idx)

    s_orig_vals = s_orig.reindex(pdn_order)[metric] if not s_orig.empty else pd.Series(index=pdn_order, dtype=float)
    s_6d_vals = s_6d.reindex(pdn_order)[metric] if not s_6d.empty else pd.Series(index=pdn_order, dtype=float)

    group_plot = pd.DataFrame({'original': s_orig_vals, 'light': s_6d_vals})
    group_plot = group_plot.dropna(how='all')
    if group_plot.shape[0] == 0:
        print(f'No PDN values found for ch={ch} and metric={metric} (AE original / light)')
        return None

    # colors
    prop_cycle = plt.rcParams['axes.prop_cycle'].by_key().get('color') or ['tab:blue', 'tab:orange']
    metric_color = DEFAULT_METRIC_COLORS.get(metric, prop_cycle[0])
    # 'light' AE 시리즈는 기본적으로 분홍색으로 표시합니다. 모듈 레벨 매핑에 'light' 키가 있으면 그 값을 우선 사용합니다.
    other_color = DEFAULT_METRIC_COLORS.get('light', 'tab:pink')

    fig, ax = plt.subplots(figsize=(12, 5))
    x = list(range(len(group_plot)))

    ax.plot(x, group_plot['original'].to_numpy(), marker='o', color=metric_color, label='original')
    ax.plot(x, group_plot['light'].to_numpy(), marker='s', color=other_color, label='light')

    # baseline: PDN-S for AE='original' at this ch, if present
    baseline_df = df[(df['PDN'] == 'PDN-S') & (df['AE'] == 'original') & (df['ch'] == ch)]
    if baseline_df.shape[0] > 0:
        base_val = baseline_df.iloc[0][metric]
        # add baseline line with label so it appears in legend
        ax.axhline(base_val, color=metric_color, linestyle='--', linewidth=1, label=f"EfficientAD-S {metric}")
        if show_baseline_labels:
            try:
                x_min, x_max = ax.get_xlim()
                x_span = x_max - x_min if x_max > x_min else 1.0
                left_pos = x_min + x_span * 0.02
                if metric == 'latency':
                    ax.annotate(f"{base_val:.3f}", xy=(left_pos, base_val), xytext=(6, 0), textcoords='offset points',
                                va='center', ha='left', color=metric_color, fontsize=label_fontsize,
                                bbox=dict(facecolor='white', edgecolor='none', alpha=0.85))
                else:
                    ax.annotate(f"{base_val:.1f}", xy=(left_pos, base_val), xytext=(6, 0), textcoords='offset points',
                                va='center', ha='left', color=metric_color, fontsize=label_fontsize,
                                bbox=dict(facecolor='white', edgecolor='none', alpha=0.85))
            except Exception:
                pass

    # x ticks/labels
    ax.set_xticks(x)
    ax.set_xticklabels(group_plot.index, rotation=0, ha='center')
    # reduce gap between x-axis ticks and the x-axis label
    ax.set_xlabel('PDN', labelpad=6)

    # vertical metric label (left) - color removed
    ax.text(-0.08, 0.5, metric + (' (ms)' if metric == 'latency' else ''), transform=ax.transAxes, va='center', ha='center', fontsize=Y_AXIS_LABEL_FONTSIZE, rotation=90)
    ax.tick_params(axis='y', labelsize=Y_AXIS_TICK_FONTSIZE)
    ax.grid(True, axis='y', linestyle='--', alpha=0.5)

    # per-point labels
    if show_labels:
        for i, (idx, row) in enumerate(group_plot.iterrows()):
            v_orig = row['original']
            v_light = row['light']
            if pd.notna(v_orig):
                fmt = f"{v_orig:.3f}" if metric == 'latency' else f"{v_orig:.1f}"
                ax.text(i - 0.08, v_orig, fmt, fontsize=label_fontsize, ha='right', va='bottom', color=metric_color)
            if pd.notna(v_light):
                fmt = f"{v_light:.3f}" if metric == 'latency' else f"{v_light:.1f}"
                ax.text(i + 0.08, v_light, fmt, fontsize=label_fontsize, ha='left', va='bottom', color=other_color)

    if show_legend:
        handles, labels = ax.get_legend_handles_labels()
        ncol = min(len(labels), 4) if len(labels) > 0 else 1
        # place legend slightly closer to the axes to reduce gap to x-axis label
        fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.05), ncol=ncol, frameon=False)
        # reduce bottom margin accordingly
        fig.subplots_adjust(bottom=0.01)
    if show_title:
        plt.title(f"{metric} — ch={ch} original vs light")
    plt.tight_layout()
    plt.show()
    return group_plot


def compare_metric_channels(df, ae, metric):
    """
    Compare a single `metric` between `ch=384` and `ch=256` for the given `ae`.

    - Inputs: `df`, `ae`, `metric`.
    - Internalized options (not function parameters):
      - `show_labels=True`, `label_fontsize` internal, `show_legend=False`,
        `show_title=False`, `show_baseline_labels=True`.
    - Behavior: plots metric values for each PDN as two series (ch=384, ch=256).
    - Returns: `group_plot` DataFrame with columns `ch384`, `ch256` indexed by PDN.
    """
    # Internalized display options
    show_labels = True
    label_fontsize = LABEL_FONT_SIZE
    show_legend = True
    show_title = False
    show_baseline_labels = True

    allowed_metrics = ['MVTec AD AUROC','MVTec AD AUPRO','MVTec LOCO Logical AUROC','MVTec LOCO Structural AUROC','MVTec LOCO Mean AUROC',
                       'MVTec LOCO Logical AUPRO','MVTec LOCO Structural AUPRO','MVTec LOCO Mean AUPRO','latency']
    if metric not in allowed_metrics:
        raise ValueError(f"metric must be one of {allowed_metrics}")

    # collect per-channel series (take first row per PDN)
    s384 = df[(df['AE'] == ae) & (df['ch'] == 384)].drop_duplicates(subset='PDN', keep='first').set_index('PDN')
    s256 = df[(df['AE'] == ae) & (df['ch'] == 256)].drop_duplicates(subset='PDN', keep='first').set_index('PDN')

    # PDN order: preserve appearance order across both sets
    pdn_order = []
    for idx in list(s384.index) + list(s256.index):
        if idx not in pdn_order:
            pdn_order.append(idx)

    # reindex series to pdn_order
    s384_vals = s384.reindex(pdn_order)[metric] if not s384.empty else pd.Series(index=pdn_order, dtype=float)
    s256_vals = s256.reindex(pdn_order)[metric] if not s256.empty else pd.Series(index=pdn_order, dtype=float)

    group_plot = pd.DataFrame({'ch384': s384_vals, 'ch256': s256_vals})
    group_plot = group_plot.dropna(how='all')
    if group_plot.shape[0] == 0:
        print(f'No PDN values found for AE={ae} and metric={metric} (ch 384/256)')
        return None

    # colors
    prop_cycle = plt.rcParams['axes.prop_cycle'].by_key().get('color') or ['tab:blue','tab:orange']
    metric_color = DEFAULT_METRIC_COLORS.get(metric, prop_cycle[0])
    # other_color = prop_cycle[1] if len(prop_cycle) > 1 else 'tab:orange'
    other_color = DEFAULT_METRIC_COLORS.get('256', 'tab:cyan')

    fig, ax = plt.subplots(figsize=(12, 5))
    x = list(range(len(group_plot)))

    ax.plot(x, group_plot['ch384'].to_numpy(), marker='o', color=metric_color, label='ch=384')
    ax.plot(x, group_plot['ch256'].to_numpy(), marker='s', color=other_color, label='ch=256')

    # baseline: PDN-S (AE='original', ch=384) if available
    baseline_df = df[(df['PDN'] == 'PDN-S') & (df['AE'] == 'original') & (df['ch'] == 384)]
    if baseline_df.shape[0] > 0:
        base_val = baseline_df.iloc[0][metric]
        # add baseline line with label so it appears in legend
        ax.axhline(base_val, color=metric_color, linestyle='--', linewidth=1, label=f"EfficientAD-S {metric}")
        if show_baseline_labels:
            try:
                x_min, x_max = ax.get_xlim()
                x_span = x_max - x_min if x_max > x_min else 1.0
                inset = x_span * 0.02
                left_pos = x_min + inset
                if metric == 'latency':
                    ax.annotate(f"{base_val:.3f}", xy=(left_pos, base_val), xytext=(6, 0), textcoords='offset points',
                                va='center', ha='left', color=metric_color, fontsize=label_fontsize,
                                bbox=dict(facecolor='white', edgecolor='none', alpha=0.85))
                else:
                    ax.annotate(f"{base_val:.1f}", xy=(left_pos, base_val), xytext=(6, 0), textcoords='offset points',
                                va='center', ha='left', color=metric_color, fontsize=label_fontsize,
                                bbox=dict(facecolor='white', edgecolor='none', alpha=0.85))
            except Exception:
                pass

    # x ticks/labels
    ax.set_xticks(x)
    ax.set_xticklabels(group_plot.index, rotation=0, ha='center')
    # reduce gap between x-axis ticks and the x-axis label
    ax.set_xlabel('PDN', labelpad=6)

    # vertical metric label (left) - color removed (use default)
    ax.text(-0.08, 0.5, metric + (' (ms)' if metric == 'latency' else ''), transform=ax.transAxes, va='center', ha='center', fontsize=Y_AXIS_LABEL_FONTSIZE, rotation=90)
    ax.tick_params(axis='y', labelsize=Y_AXIS_TICK_FONTSIZE)
    ax.grid(True, axis='y', linestyle='--', alpha=0.5)

    # per-point labels
    if show_labels:
        for i, (idx, row) in enumerate(group_plot.iterrows()):
            v384 = row['ch384']
            v256 = row['ch256']
            if pd.notna(v384):
                fmt = f"{v384:.3f}" if metric == 'latency' else f"{v384:.1f}"
                ax.text(i - 0.08, v384, fmt, fontsize=label_fontsize, ha='right', va='bottom', color=metric_color)
            if pd.notna(v256):
                fmt = f"{v256:.3f}" if metric == 'latency' else f"{v256:.1f}"
                ax.text(i + 0.08, v256, fmt, fontsize=label_fontsize, ha='left', va='bottom', color=other_color)

    if show_legend:
        handles, labels = ax.get_legend_handles_labels()
        ncol = min(len(labels), 4) if len(labels) > 0 else 1
        # place legend slightly closer to the axes to reduce gap to x-axis label
        fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.05), ncol=ncol, frameon=False)
        # reduce bottom margin accordingly
        fig.subplots_adjust(bottom=0.01)
    if show_title:
        plt.title(f"{metric} — AE={ae} ch=384 vs ch=256")
    plt.tight_layout()
    plt.show()
    return group_plot


if __name__ == "__main__":
    rows = [
    {"PDN": "PDN-RF27",
     "AE": "original",
     "ch": 384,
     "MVTec AD AUROC": 96.7,
     "MVTec AD AUPRO": 94.1,
     "MVTec LOCO Logical AUROC": 85.2,
     "MVTec LOCO Structural AUROC": 92.6,
     "MVTec LOCO Mean AUROC": 88.9,
     "MVTec LOCO Logical AUPRO": 74.7,
     "MVTec LOCO Structural AUPRO": 78.6,
     "MVTec LOCO Mean AUPRO": 76.6,
     "latency": 1.208,
     "latency_ratio":  -28.6
     },
    
    {"PDN": "PDN-RF27",
     "AE": "original",
     "ch": 256,
     "MVTec AD AUROC": 96.4,
     "MVTec AD AUPRO": 94.2,
     "MVTec LOCO Logical AUROC": 83.8,
     "MVTec LOCO Structural AUROC": 91.0,
     "MVTec LOCO Mean AUROC": 87.4,
     "MVTec LOCO Logical AUPRO": 75.1,
     "MVTec LOCO Structural AUPRO": 77.9,
     "MVTec LOCO Mean AUPRO": 76.5,
     "latency": 1.190,
     "latency_ratio":  -29.6
     },
    
    {"PDN": "PDN-RF27",
     "AE": "light",
     "ch": 384,
     "MVTec AD AUROC": 96.1,
     "MVTec AD AUPRO": 94.0,
     "MVTec LOCO Logical AUROC": 77.5,
     "MVTec LOCO Structural AUROC": 89.4,
     "MVTec LOCO Mean AUROC": 83.5,
     "MVTec LOCO Logical AUPRO": 69.4,
     "MVTec LOCO Structural AUPRO": 76.1,
     "MVTec LOCO Mean AUPRO": 72.8,
     "latency": 1.157,
     "latency_ratio":  -31.6
     },
    
    {"PDN": "PDN-RF27",
     "AE": "light",
     "ch": 256,
     "MVTec AD AUROC": 96.1,
     "MVTec AD AUPRO": 94.0,
     "MVTec LOCO Logical AUROC": 78.9,
     "MVTec LOCO Structural AUROC": 92.2,
     "MVTec LOCO Mean AUROC": 85.5,
     "MVTec LOCO Logical AUPRO": 69.7,
     "MVTec LOCO Structural AUPRO": 77.8,
     "MVTec LOCO Mean AUPRO": 73.7,
     "latency": 1.141,
     "latency_ratio":  -32.5
     },
    
    
    
    {"PDN": "PDN-RF31",
     "AE": "original",
     "ch": 384,
     "MVTec AD AUROC": 96.3,
     "MVTec AD AUPRO": 94.8,
     "MVTec LOCO Logical AUROC": 86.6,
     "MVTec LOCO Structural AUROC": 92.6,
     "MVTec LOCO Mean AUROC": 89.6,
     "MVTec LOCO Logical AUPRO": 77.1,
     "MVTec LOCO Structural AUPRO": 79.6,
     "MVTec LOCO Mean AUPRO": 78.3,
     "latency": 1.152,
     "latency_ratio":  -31.9
     },
    
    {"PDN": "PDN-RF31",
     "AE": "original",
     "ch": 256,
     "MVTec AD AUROC": 96.1,
     "MVTec AD AUPRO": 94.6,
     "MVTec LOCO Logical AUROC": 84.9,
     "MVTec LOCO Structural AUROC": 91.4,
     "MVTec LOCO Mean AUROC": 88.2,
     "MVTec LOCO Logical AUPRO": 76.7,
     "MVTec LOCO Structural AUPRO": 80.0,
     "MVTec LOCO Mean AUPRO": 78.3,
     "latency": 1.149,
     "latency_ratio":  -32.1
     },
    
    {"PDN": "PDN-RF31",
     "AE": "light",
     "ch": 384,
     "MVTec AD AUROC": 95.9,
     "MVTec AD AUPRO": 94.4,
     "MVTec LOCO Logical AUROC": 80.4,
     "MVTec LOCO Structural AUROC": 92.1,
     "MVTec LOCO Mean AUROC": 86.3,
     "MVTec LOCO Logical AUPRO": 69.2,
     "MVTec LOCO Structural AUPRO": 78.3,
     "MVTec LOCO Mean AUPRO": 73.8,
     "latency": 1.106,
     "latency_ratio":  -34.6
     },
    
    {"PDN": "PDN-RF31",
     "AE": "light",
     "ch": 256,
     "MVTec AD AUROC": 96.2,
     "MVTec AD AUPRO": 94.6,
     "MVTec LOCO Logical AUROC": 77.9,
     "MVTec LOCO Structural AUROC": 89.5,
     "MVTec LOCO Mean AUROC": 83.7,
     "MVTec LOCO Logical AUPRO": 70.0,
     "MVTec LOCO Structural AUPRO": 78.9,
     "MVTec LOCO Mean AUPRO": 74.5,
     "latency": 1.091,
     "latency_ratio":  -35.5
     },
    
    
    
    {"PDN": "PDN-RF39",
     "AE": "original",
     "ch": 384,
     "MVTec AD AUROC": 96.5,
     "MVTec AD AUPRO": 94.7,
     "MVTec LOCO Logical AUROC": 87.9,
     "MVTec LOCO Structural AUROC": 92.5,
     "MVTec LOCO Mean AUROC": 90.2,
     "MVTec LOCO Logical AUPRO": 76.5,
     "MVTec LOCO Structural AUPRO": 81.3,
     "MVTec LOCO Mean AUPRO": 78.9,
     "latency": 1.222,
     "latency_ratio":  -27.7
     },
    
    {"PDN": "PDN-RF39",
     "AE": "original",
     "ch": 256,
     "MVTec AD AUROC": 96.2,
     "MVTec AD AUPRO": 95.0,
     "MVTec LOCO Logical AUROC": 84.9,
     "MVTec LOCO Structural AUROC": 92.1,
     "MVTec LOCO Mean AUROC": 88.5,
     "MVTec LOCO Logical AUPRO": 75.7,
     "MVTec LOCO Structural AUPRO": 81.0,
     "MVTec LOCO Mean AUPRO": 78.3,
     "latency": 1.196,
     "latency_ratio":  -29.3
     },
    
    {"PDN": "PDN-RF39",
     "AE": "light",
     "ch": 384,
     "MVTec AD AUROC": 96.5,
     "MVTec AD AUPRO": 94.6,
     "MVTec LOCO Logical AUROC": 84.6,
     "MVTec LOCO Structural AUROC": 92.9,
     "MVTec LOCO Mean AUROC": 88.7,
     "MVTec LOCO Logical AUPRO": 72.0,
     "MVTec LOCO Structural AUPRO": 80.7,
     "MVTec LOCO Mean AUPRO": 76.4,
     "latency": 1.153,
     "latency_ratio":  -31.8
     },
    
    {"PDN": "PDN-RF39",
     "AE": "light",
     "ch": 256,
     "MVTec AD AUROC": 96.3,
     "MVTec AD AUPRO": 94.9,
     "MVTec LOCO Logical AUROC": 83.9,
     "MVTec LOCO Structural AUROC": 92.1,
     "MVTec LOCO Mean AUROC": 88.0,
     "MVTec LOCO Logical AUPRO": 71.0,
     "MVTec LOCO Structural AUPRO": 79.7,
     "MVTec LOCO Mean AUPRO": 75.4,
     "latency": 1.147,
     "latency_ratio":  -32.2
     },
    
    
    
    {"PDN": "PDN-RF43",
     "AE": "original",
     "ch": 384,
     "MVTec AD AUROC": 96.4,
     "MVTec AD AUPRO": 95.0,
     "MVTec LOCO Logical AUROC": 87.7,
     "MVTec LOCO Structural AUROC": 92.7,
     "MVTec LOCO Mean AUROC": 90.2,
     "MVTec LOCO Logical AUPRO": 74.1,
     "MVTec LOCO Structural AUPRO": 81.3,
     "MVTec LOCO Mean AUPRO": 77.7,
     "latency": 1.298,
     "latency_ratio":  -23.2
     },
    
    {"PDN": "PDN-RF43",
     "AE": "original",
     "ch": 256,
     "MVTec AD AUROC": 96.5,
     "MVTec AD AUPRO": 94.7,
     "MVTec LOCO Logical AUROC": 85.7,
     "MVTec LOCO Structural AUROC": 91.7,
     "MVTec LOCO Mean AUROC": 88.7,
     "MVTec LOCO Logical AUPRO": 75.9,
     "MVTec LOCO Structural AUPRO": 81.2,
     "MVTec LOCO Mean AUPRO": 78.5,
     "latency": 1.281,
     "latency_ratio":  -24.2
     },
    
    {"PDN": "PDN-RF43",
     "AE": "light",
     "ch": 384,
     "MVTec AD AUROC": 95.8,
     "MVTec AD AUPRO": 94.7,
     "MVTec LOCO Logical AUROC": 83.3,
     "MVTec LOCO Structural AUROC": 91.7,
     "MVTec LOCO Mean AUROC": 87.5,
     "MVTec LOCO Logical AUPRO": 70.8,
     "MVTec LOCO Structural AUPRO": 80.3,
     "MVTec LOCO Mean AUPRO": 75.6,
     "latency": 1.272,
     "latency_ratio":  -24.8
     },
    
    {"PDN": "PDN-RF43",
     "AE": "light",
     "ch": 256,
     "MVTec AD AUROC": 96.5,
     "MVTec AD AUPRO": 94.7,
     "MVTec LOCO Logical AUROC": 85.8,
     "MVTec LOCO Structural AUROC": 93.3,
     "MVTec LOCO Mean AUROC": 89.5,
     "MVTec LOCO Logical AUPRO": 72.0,
     "MVTec LOCO Structural AUPRO": 80.9,
     "MVTec LOCO Mean AUPRO": 76.4,
     "latency": 1.221,
     "latency_ratio":  -27.8
     },
    
    
    
    {"PDN": "PDN-RF51",
     "AE": "original",
     "ch": 384,
     "MVTec AD AUROC": 96.8,
     "MVTec AD AUPRO": 94.9,
     "MVTec LOCO Logical AUROC": 86.8,
     "MVTec LOCO Structural AUROC": 93.2,
     "MVTec LOCO Mean AUROC": 90.0,
     "MVTec LOCO Logical AUPRO": 74.8,
     "MVTec LOCO Structural AUPRO": 82.4,
     "MVTec LOCO Mean AUPRO": 78.6,
     "latency": 1.583,
     "latency_ratio":  -6.4
     },
    
    {"PDN": "PDN-RF51",
     "AE": "original",
     "ch": 256,
     "MVTec AD AUROC": 97.3,
     "MVTec AD AUPRO": 94.9,
     "MVTec LOCO Logical AUROC": 88.0,
     "MVTec LOCO Structural AUROC": 92.6,
     "MVTec LOCO Mean AUROC": 90.3,
     "MVTec LOCO Logical AUPRO": 75.9,
     "MVTec LOCO Structural AUPRO": 82.2,
     "MVTec LOCO Mean AUPRO": 79.1,
     "latency": 1.518,
     "latency_ratio":  -10.2
     },
    
    {"PDN": "PDN-RF51",
     "AE": "light",
     "ch": 384,
     "MVTec AD AUROC": 97.0,
     "MVTec AD AUPRO": 94.8,
     "MVTec LOCO Logical AUROC": 85.6,
     "MVTec LOCO Structural AUROC": 92.2,
     "MVTec LOCO Mean AUROC": 88.9,
     "MVTec LOCO Logical AUPRO": 71.7,
     "MVTec LOCO Structural AUPRO": 80.8,
     "MVTec LOCO Mean AUPRO": 76.3,
     "latency": 1.501,
     "latency_ratio":  -11.2
     },
    
    {"PDN": "PDN-RF51",
     "AE": "light",
     "ch": 256,
     "MVTec AD AUROC": 97.1,
     "MVTec AD AUPRO": 94.5,
     "MVTec LOCO Logical AUROC": 85.5,
     "MVTec LOCO Structural AUROC": 93.2,
     "MVTec LOCO Mean AUROC": 89.4,
     "MVTec LOCO Logical AUPRO": 71.8,
     "MVTec LOCO Structural AUPRO": 81.6,
     "MVTec LOCO Mean AUPRO": 76.7,
     "latency": 1.447,
     "latency_ratio":  -14.4
     },
    
    
    
    {"PDN": "PDN-RF59",
     "AE": "original",
     "ch": 384,
     "MVTec AD AUROC": 96.4,
     "MVTec AD AUPRO": 94.5,
     "MVTec LOCO Logical AUROC": 85.0,
     "MVTec LOCO Structural AUROC": 93.3,
     "MVTec LOCO Mean AUROC": 89.2,
     "MVTec LOCO Logical AUPRO": 75.1,
     "MVTec LOCO Structural AUPRO": 82.3,
     "MVTec LOCO Mean AUPRO": 78.7,
     "latency": 1.891,
     "latency_ratio":  11.8
     },
    
    {"PDN": "PDN-RF59",
     "AE": "original",
     "ch": 256,
     "MVTec AD AUROC": 96.8,
     "MVTec AD AUPRO": 94.6,
     "MVTec LOCO Logical AUROC": 86.6,
     "MVTec LOCO Structural AUROC": 93.4,
     "MVTec LOCO Mean AUROC": 90.0,
     "MVTec LOCO Logical AUPRO": 75.0,
     "MVTec LOCO Structural AUPRO": 82.3,
     "MVTec LOCO Mean AUPRO": 78.7,
     "latency": 1.833,
     "latency_ratio":  8.4
     },
    
    {"PDN": "PDN-RF59",
     "AE": "light",
     "ch": 384,
     "MVTec AD AUROC": 96.7,
     "MVTec AD AUPRO": 94.3,
     "MVTec LOCO Logical AUROC": 84.3,
     "MVTec LOCO Structural AUROC": 91.6,
     "MVTec LOCO Mean AUROC": 88.0,
     "MVTec LOCO Logical AUPRO": 72.4,
     "MVTec LOCO Structural AUPRO": 80.3,
     "MVTec LOCO Mean AUPRO": 76.4,
     "latency": 1.807,
     "latency_ratio":  6.9
     },
    
    {"PDN": "PDN-RF59",
     "AE": "light",
     "ch": 256,
     "MVTec AD AUROC": 96.8,
     "MVTec AD AUPRO": 94.3,
     "MVTec LOCO Logical AUROC": 84.7,
     "MVTec LOCO Structural AUROC": 93.1,
     "MVTec LOCO Mean AUROC": 88.9,
     "MVTec LOCO Logical AUPRO": 71.1,
     "MVTec LOCO Structural AUPRO": 82.1,
     "MVTec LOCO Mean AUPRO": 76.6,
     "latency": 1.755,
     "latency_ratio":  3.8
     },
    
    
   
    {"PDN": "PDN-S",
     "AE": "original",
     "ch": 384,
     "MVTec AD AUROC": 98.0,
     "MVTec AD AUPRO": 95.0,
     "MVTec LOCO Logical AUROC": 85.8,
     "MVTec LOCO Structural AUROC": 92.7,
     "MVTec LOCO Mean AUROC": 89.2,
     "MVTec LOCO Logical AUPRO": 75.9,
     "MVTec LOCO Structural AUPRO": 80.0,
     "MVTec LOCO Mean AUPRO": 78.0,
     "latency": 1.691,
     "latency_ratio":  0.0},
    
    {"PDN": "PDN-S",
     "AE": "original",
     "ch": 256,
     "MVTec AD AUROC": 97.9,
     "MVTec AD AUPRO": 95.1,
     "MVTec LOCO Logical AUROC": 86.2,
     "MVTec LOCO Structural AUROC": 93.0,
     "MVTec LOCO Mean AUROC": 89.6,
     "MVTec LOCO Logical AUPRO": 76.6,
     "MVTec LOCO Structural AUPRO": 80.7,
     "MVTec LOCO Mean AUPRO": 78.7,
     "latency": 1.522,
     "latency_ratio":  -10.0},
    
    {"PDN": "PDN-S",
     "AE": "light",
     "ch": 384,
     "MVTec AD AUROC": 97.8,
     "MVTec AD AUPRO": 94.9,
     "MVTec LOCO Logical AUROC": 83.4,
     "MVTec LOCO Structural AUROC": 91.6,
     "MVTec LOCO Mean AUROC": 87.5,
     "MVTec LOCO Logical AUPRO": 72.0,
     "MVTec LOCO Structural AUPRO": 78.9,
     "MVTec LOCO Mean AUPRO": 75.5,
     "latency": 1.594,
     "latency_ratio":  -5.7},
    
    {"PDN": "PDN-S",
    "AE": "light",
    "ch": 256,
    "MVTec AD AUROC": 97.3,
    "MVTec AD AUPRO": 95.0,
    "MVTec LOCO Logical AUROC": 80.8,
    "MVTec LOCO Structural AUROC": 92.2,
    "MVTec LOCO Mean AUROC": 86.5,
    "MVTec LOCO Logical AUPRO": 70.2,
    "MVTec LOCO Structural AUPRO": 79.4,
    "MVTec LOCO Mean AUPRO": 74.8,
    "latency": 1.446,
    "latency_ratio":  -14.5}
]