"""Chinese presentation labels; retain original machine tables as evidence."""

import csv
import re

WINDOWS_ZH = {'three_years': '3年', 'five_years': '5年', 'six_years': '6年'}
METHODS_ZH = {'full158': '全部158因子', 'gain': '增益筛选', 'rankic': 'RankIC筛选',
              'redundancy': '去冗余筛选', 'ridge': '岭回归', 'signed_equal': '因子方向等权'}
FIELDS_ZH = {
    'account_reconciliation_max_cny_error': '账户核对最大误差（元）',
    'annualized_arithmetic_intercept': '年化算术截距', 'annualized_log_volatility': '年化对数波动率',
    'annualized_sharpe': '年化夏普（无风险利率为0）',
    'artifact': '模型文件路径', 'bench': '基准日收益', 'benchmark_cagr': '基准复合年化收益率',
    'benchmark_total_return': '基准累计收益', 'best_iteration': '最佳迭代轮数',
    'beta_lower': '市场贝塔系数区间下界', 'beta_upper': '市场贝塔系数区间上界',
    'block_length': '分块长度', 'cagr': '复合年化收益率', 'case_id': '方案名称',
    'cash_weight': '现金权重', 'confidence': '置信水平', 'datetime': '交易日期', 'days': '有效天数',
    'executed_cost_cny': '实际扣除费用（元）', 'family': '模型类别', 'filled_orders': '成交订单数',
    'hac_lag': '稳健协方差滞后阶数', 'ic': 'IC', 'id': '模型名称',
    'intercept_lower': '截距区间下界', 'intercept_upper': '截距区间上界', 'k': '特征数',
    'lambda': '正则强度', 'left': '左侧模型', 'lower': '区间下界', 'market_beta': '市场贝塔系数',
    'max_drawdown': '最大回撤', 'max_industry_weight': '最大单行业权重',
    'max_missing_size_weight': '市值信息缺失最大权重', 'mean_buy_plus_sell_turnover': '日均买卖合计换手率',
    'mean_cash_weight': '平均现金权重', 'mean_difference': '平均差值',
    'mean_weighted_size_z_proxy': '加权市值标准分代理均值', 'method': '方法', 'metric': '评价指标',
    'net_nav': '扣费净值', 'net_return': '扣费日收益', 'no_ranking_days_in_nav': '净值期内无排序信号天数',
    'passed': '审计是否通过', 'penalty': '冗余惩罚系数', 'quarter': '季度', 'r_squared': '决定系数',
    'rank_ic': 'RankIC', 'raw_share_cap_audit_passed': '原始股数容量审计通过',
    'relative_wealth_cagr': '相对财富复合年化收益率', 'repetitions': '重采样次数',
    'right': '右侧模型', 'scenario': '费用情景',
    'terminal_zero_recovery_total_return': '期末零回收压力累计收益',
    'test_ic': '2025年评价IC', 'test_rank_ic': '2025年评价RankIC',
    'total_return': '模拟净累计收益', 'trading_days': '交易天数', 'train_rows': '训练样本数',
    'unfilled_requested_orders': '未成交申请订单数', 'upper': '区间上界',
    'validation_ic': '2024年验证IC', 'validation_rank_ic': '2024年验证RankIC', 'window': '训练窗口'}


def model_name(value):
    for window, zh_window in WINDOWS_ZH.items():
        for separator in ['/', '_']:
            prefix = window + separator
            if value.startswith(prefix):
                method = value[len(prefix):]
                if method.startswith('ridge_l'):
                    return f'{zh_window} 岭回归（λ={method[7:]}）'
                return f'{zh_window} {METHODS_ZH.get(method, method)}'
    return value


def display_value(field, value):
    if field == 'window':
        return WINDOWS_ZH.get(value, value)
    if field == 'method':
        return METHODS_ZH.get(value, value)
    if field in ['id', 'case_id', 'left', 'right']:
        return model_name(value)
    if field == 'scenario':
        return {'zero': '零费用', 'official_fee_proxy': '主费用代理',
                'plus_five_bps_each_side': '每边额外5基点'}.get(value, value)
    if field == 'family':
        return {'tree': '树模型', 'linear_control': '线性对照'}.get(value, value)
    if field == 'metric':
        return {'ic': 'IC', 'rank_ic': 'RankIC'}.get(value, value)
    if field == 'quarter':
        return re.sub(r'^(\d{4})Q(\d)$', r'\1年第\2季度', value)
    if field in ['passed', 'raw_share_cap_audit_passed']:
        return {'True': '通过', 'False': '未通过'}.get(value, value)
    return value


def localize_tables(destination):
    """Translate only display fields, leaving every numeric string intact."""
    public = destination / 'tables'
    public.mkdir(exist_ok=True)
    for source in sorted((destination / 'evidence/data').glob('*.csv')):
        with source.open(encoding='utf-8', newline='') as stream:
            reader = csv.DictReader(stream)
            fields, rows = reader.fieldnames, list(reader)
        missing = set(fields) - set(FIELDS_ZH)
        if missing:
            raise ValueError(f'Missing Chinese column labels: {missing}')
        with (public / source.name).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=[FIELDS_ZH[f] for f in fields])
            writer.writeheader()
            writer.writerows({FIELDS_ZH[f]: display_value(f, row[f]) for f in fields} for row in rows)
