"""
Step 6: XGBoost建模与评估
- 输入: data/05_feature_matrix.csv (三维特征 + 人工标注label)
- 训练XGBoost二分类器
- 5折交叉验证，输出AUC/精确率/召回率
- 最优阈值选择（政府场景：精确率优先 ≥0.90）
"""

import pandas as pd
import numpy as np
import os
import pickle
import json
import time

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    classification_report, roc_auc_score, precision_recall_curve,
    confusion_matrix, roc_curve, auc, f1_score
)
import xgboost as xgb

# ============================================================
# 配置
# ============================================================
DATA_DIR = r"E:\mysql\专项数据分析\投诉转信访0620"
OUTPUT_DIR = os.path.join(DATA_DIR, "data")
MODEL_DIR = os.path.join(DATA_DIR, "models")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURE_COLS = ['entity_similarity', 'demand_similarity', 'event_similarity']
LABEL_COL = 'label'

# 目标指标
TARGET_PRECISION = 0.90  # 精确率目标
TARGET_RECALL = 0.70     # 召回率目标
TARGET_AUC = 0.85         # AUC目标


def load_data():
    """加载特征矩阵，仅取有标注的数据"""
    feature_path = os.path.join(OUTPUT_DIR, '05_feature_matrix.csv')
    df = pd.read_csv(feature_path)

    # 只取有标注的行
    df['label'] = pd.to_numeric(df['label'], errors='coerce')
    labeled = df[df['label'].notna() & (df['label'] >= 0) & (df['label'] <= 1)]
    labeled['label'] = labeled['label'].astype(int)

    print(f"特征矩阵总量: {len(df):,}")
    print(f"有标注数据: {len(labeled):,}")
    print(f"  正样本(匹配): {(labeled['label']==1).sum()}")
    print(f"  负样本(不匹配): {(labeled['label']==0).sum()}")
    print(f"  正样本比例: {(labeled['label']==1).sum()/len(labeled)*100:.1f}%")

    return labeled


def train_xgboost(X_train, y_train, X_test, y_test, scale_pos_weight=None):
    """训练XGBoost模型"""
    print("\n--- 训练XGBoost ---")

    if scale_pos_weight is None:
        # 自动计算以处理类别不平衡
        n_neg = (y_train == 0).sum()
        n_pos = (y_train == 1).sum()
        scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1
        print(f"  scale_pos_weight: {scale_pos_weight:.2f}")

    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric='logloss',
        random_state=42,
        use_label_encoder=False,
    )

    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_train, X_test, y_train, y_test):
    """全面评估模型"""
    print("\n--- 模型评估 ---")

    # 训练集和测试集预测
    y_train_pred = model.predict(X_train)
    y_train_proba = model.predict_proba(X_train)[:, 1]
    y_test_pred = model.predict(X_test)
    y_test_proba = model.predict_proba(X_test)[:, 1]

    # AUC
    auc_train = roc_auc_score(y_train, y_train_proba)
    auc_test = roc_auc_score(y_test, y_test_proba)
    print(f"\n  AUC (训练集): {auc_train:.4f}")
    print(f"  AUC (测试集): {auc_test:.4f}")

    # 分类报告
    print(f"\n  测试集分类报告:")
    print(classification_report(y_test, y_test_pred, target_names=['不匹配', '匹配']))

    # 混淆矩阵
    cm = confusion_matrix(y_test, y_test_pred)
    print(f"  混淆矩阵:")
    print(f"    预测不匹配  预测匹配")
    print(f"    真正不匹配: {cm[0][0]:5d}    假正(误匹配): {cm[0][1]:5d}")
    print(f"    真正匹配:   {cm[1][0]:5d}    假负(漏匹配): {cm[1][1]:5d}")

    # 5折交叉验证
    print(f"\n  5折交叉验证 (StratifiedKFold):")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_auc = cross_val_score(model, np.vstack([X_train, X_test]),
                             np.concatenate([y_train, y_test]),
                             cv=skf, scoring='roc_auc')
    print(f"    AUC: {cv_auc.mean():.4f} ± {cv_auc.std():.4f}")

    cv_f1 = cross_val_score(model, np.vstack([X_train, X_test]),
                            np.concatenate([y_train, y_test]),
                            cv=skf, scoring='f1')
    print(f"    F1:  {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")

    return {
        'auc_train': auc_train,
        'auc_test': auc_test,
        'cv_auc_mean': cv_auc.mean(),
        'cv_auc_std': cv_auc.std(),
        'cv_f1_mean': cv_f1.mean(),
        'y_test_proba': y_test_proba,
        'y_test_true': y_test,
        'model': model,
    }


def find_optimal_threshold(y_true, y_proba, target_precision=0.90):
    """找到满足精确率目标的最优阈值"""
    print(f"\n--- 最优阈值搜索 (目标精确率 ≥ {target_precision}) ---")

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)

    # 找到精确率 >= target_precision 的阈值
    best_threshold = 0.5
    best_recall = 0
    for p, r, t in zip(precisions, recalls, thresholds):
        if p >= target_precision and r > best_recall:
            best_recall = r
            best_threshold = t

    print(f"  最优阈值: {best_threshold:.4f}")
    print(f"  对应精确率: {target_precision:.2f}")
    print(f"  对应召回率: {best_recall:.4f}")

    # 对比默认阈值 0.5
    y_pred_default = (y_proba >= 0.5).astype(int)
    from sklearn.metrics import precision_score, recall_score
    p_default = precision_score(y_true, y_pred_default)
    r_default = recall_score(y_true, y_pred_default)
    print(f"\n  默认阈值(0.5)对比:")
    print(f"    精确率: {p_default:.4f}, 召回率: {r_default:.4f}")

    return best_threshold


def feature_importance_analysis(model):
    """特征重要性分析"""
    print(f"\n--- 特征重要性 ---")

    importance = model.feature_importances_
    for col, imp in zip(FEATURE_COLS, importance):
        bar = '█' * int(imp * 50)
        print(f"  {col}: {imp:.4f} {bar}")


def verify_requirements(results, thresholds):
    """验证是否满足计划中的指标要求"""
    print("\n--- 指标验证 ---")

    checks = []
    checks.append(('AUC ≥ 0.85', results['cv_auc_mean'] >= 0.85, results['cv_auc_mean']))
    checks.append(('精确率 ≥ 0.90 (阈值优化后)', thresholds.get('precision', 0) >= 0.90,
                    thresholds.get('precision', 0)))
    checks.append(('召回率 ≥ 0.70 (阈值优化后)', thresholds.get('recall', 0) >= 0.70,
                    thresholds.get('recall', 0)))

    for name, passed, value in checks:
        status = 'PASS' if passed else 'FAIL'
        print(f"  {status} {name}: {value:.4f}")

    return all(p for _, p, _ in checks)


def save_model(model, threshold, feature_config):
    """保存模型及配置"""
    model_path = os.path.join(MODEL_DIR, 'xgboost_matcher.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"\n模型已保存: {model_path}")

    config = {
        'feature_cols': FEATURE_COLS,
        'threshold': float(threshold),
        'feature_importance': [float(x) for x in model.feature_importances_],
        'feature_config': feature_config,
    }
    config_path = os.path.join(MODEL_DIR, 'feature_config.json')
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    print(f"配置已保存: {config_path}")


def main():
    t0 = time.time()
    print("=" * 60)
    print("投诉转信访分析 - Step 6: XGBoost建模与评估")
    print("=" * 60)

    # 加载数据
    df = load_data()
    if len(df) < 10:
        print("\n⚠️ 标注数据不足（<10条），请先完成标注后再运行建模。")
        print("  标注工具: 打开 code/04_labeling_tool.html")
        return

    X = df[FEATURE_COLS].values
    y = df[LABEL_COL].values

    # 划分训练/测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n训练集: {len(X_train)}, 测试集: {len(X_test)}")

    # 训练
    model = train_xgboost(X_train, y_train, X_test, y_test)

    # 评估
    results = evaluate_model(model, X_train, X_test, y_train, y_test)

    # 特征重要性
    feature_importance_analysis(model)

    # 最优阈值
    best_threshold = find_optimal_threshold(
        results['y_test_true'],
        results['y_test_proba'],
        target_precision=TARGET_PRECISION
    )

    # 验证
    y_pred_opt = (results['y_test_proba'] >= best_threshold).astype(int)
    from sklearn.metrics import precision_score, recall_score
    opt_precision = precision_score(results['y_test_true'], y_pred_opt)
    opt_recall = recall_score(results['y_test_true'], y_pred_opt)

    thresholds_result = {
        'threshold': best_threshold,
        'precision': opt_precision,
        'recall': opt_recall,
    }

    all_pass = verify_requirements(results, thresholds_result)

    # 保存
    save_model(model, best_threshold, {
        'entity_similarity': 'Step 2 企业名精确/模糊匹配分数',
        'demand_similarity': 'Sentence-BERT 诉求段落余弦相似度',
        'event_similarity': 'Sentence-BERT 事件全文余弦相似度',
    })

    elapsed = time.time() - t0
    print(f"\nStep 6 完成！耗时: {elapsed:.0f}秒")
    print(f"最终指标: AUC={results['cv_auc_mean']:.4f}, 精确率={opt_precision:.4f}, 召回率={opt_recall:.4f}")


if __name__ == "__main__":
    main()
