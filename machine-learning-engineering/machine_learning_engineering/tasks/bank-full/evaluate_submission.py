import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 加载提交文件和测试文件
def evaluate_submission():
    # 加载submission.csv（预测结果）
    submission_file = './final/submission.csv'
    try:
        submission_df = pd.read_csv(submission_file)
        print(f"成功加载提交文件: {submission_file}")
        print(f"提交文件形状: {submission_df.shape}")
        print(f"提交文件前5行:\n{submission_df.head()}")
    except FileNotFoundError:
        print(f"错误: 找不到提交文件 {submission_file}")
        return
    except Exception as e:
        print(f"加载提交文件时出错: {str(e)}")
        return
    
    # 加载test.csv（包含真实标签）
    test_file = './test.csv'
    try:
        # 注意：test.csv使用分号分隔
        test_df = pd.read_csv(test_file, sep=';')
        print(f"\n成功加载测试文件: {test_file}")
        print(f"测试文件形状: {test_df.shape}")
        print(f"测试文件前5行:\n{test_df.head()}")
    except FileNotFoundError:
        print(f"错误: 找不到测试文件 {test_file}")
        return
    except Exception as e:
        print(f"加载测试文件时出错: {str(e)}")
        return
    
    # 检查列名
    print(f"\n提交文件列名: {submission_df.columns.tolist()}")
    print(f"测试文件列名: {test_df.columns.tolist()}")
    
    # 数据对齐问题处理
    # 假设submission.csv中的数据顺序与test.csv中的数据顺序一致
    # 但需要确保两个文件的行数相同
    if len(submission_df) != len(test_df):
        print(f"\n警告: 提交文件和测试文件的行数不同 ({len(submission_df)} vs {len(test_df)})")
        print("尝试使用交集进行评估...")
        # 如果有id列，可以尝试基于id进行对齐
        if 'id' in submission_df.columns and 'id' in test_df.columns:
            # 基于id进行合并
            merged_df = pd.merge(submission_df, test_df, on='id', how='inner')
            y_pred = merged_df['y_x']  # 提交的预测值
            y_true = merged_df['y_y']  # 真实标签
            print(f"基于ID合并后的数据行数: {len(merged_df)}")
        else:
            # 如果没有id列，或者id列不匹配，则使用最小行数
            min_len = min(len(submission_df), len(test_df))
            y_pred = submission_df['y'].iloc[:min_len]
            y_true = test_df['y'].iloc[:min_len]
            print(f"使用前 {min_len} 行进行评估")
    else:
        # 行数相同，直接使用
        y_pred = submission_df['y']
        y_true = test_df['y']
    
    # 确保预测值和真实标签的格式一致
    print(f"\n预测值的唯一值: {y_pred.unique()}")
    print(f"真实标签的唯一值: {y_true.unique()}")
    
    # 计算准确率
    accuracy = accuracy_score(y_true, y_pred)
    print(f"\n准确率 (Accuracy): {accuracy:.4f}")
    
    # 生成详细的分类报告
    print("\n分类报告:")
    print(classification_report(y_true, y_pred))
    
    # 生成混淆矩阵
    print("\n混淆矩阵:")
    cm = confusion_matrix(y_true, y_pred)
    cm_df = pd.DataFrame(cm, 
                         index=['实际: no', '实际: yes'], 
                         columns=['预测: no', '预测: yes'])
    print(cm_df)
    
    # 计算其他指标
    # 计算精确率、召回率和F1分数
    from sklearn.metrics import precision_score, recall_score, f1_score
    
    # 针对'yes'类别的指标
    precision_yes = precision_score(y_true, y_pred, pos_label='yes')
    recall_yes = recall_score(y_true, y_pred, pos_label='yes')
    f1_yes = f1_score(y_true, y_pred, pos_label='yes')
    
    print(f"\n'yes'类别的指标:")
    print(f"精确率 (Precision): {precision_yes:.4f}")
    print(f"召回率 (Recall): {recall_yes:.4f}")
    print(f"F1分数: {f1_yes:.4f}")
    
    # 计算准确率的95%置信区间
    import numpy as np
    from scipy import stats
    
    n = len(y_pred)
    z_score = 1.96  # 95%置信区间
    std_error = np.sqrt(accuracy * (1 - accuracy) / n)
    ci_lower = accuracy - z_score * std_error
    ci_upper = accuracy + z_score * std_error
    
    print(f"\n准确率的95%置信区间: [{ci_lower:.4f}, {ci_upper:.4f}]")

if __name__ == "__main__":
    print("开始评估submission.csv的准确率...")
    evaluate_submission()
    print("\n评估完成！")