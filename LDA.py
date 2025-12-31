import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

root_dir = r'数据总目录' 

def get_data(mode=None, concat=False):
    X, y, idlist = [], [], []
    for person in os.listdir(root_dir):
        folder = os.path.join(root_dir, person)
        if not os.path.isdir(folder): continue
        if concat:
            gf_folder = os.path.join(folder, 'GF')
            ga_folder = os.path.join(folder, 'GA')
            if not (os.path.isdir(gf_folder) and os.path.isdir(ga_folder)): continue
            gf_files = sorted([f for f in os.listdir(gf_folder) if f.endswith('.csv')])
            ga_files = sorted([f for f in os.listdir(ga_folder) if f.endswith('.csv')])
            gf_nums = [f.split('-')[-1].split('.')[0] for f in gf_files]
            ga_nums = [f.split('-')[-1].split('.')[0] for f in ga_files]
            common_nums = sorted(list(set(gf_nums) & set(ga_nums)))
            for num in common_nums:
                gf_file = [f for f in gf_files if f'-{num}.csv' in f][0]
                ga_file = [f for f in ga_files if f'-{num}.csv' in f][0]
                gf_curve = pd.read_csv(os.path.join(gf_folder, gf_file), header=None).iloc[:, 1].values
                ga_curve = pd.read_csv(os.path.join(ga_folder, ga_file), header=None).iloc[:, 1].values
                minlen = min(len(gf_curve), len(ga_curve))
                merged = np.concatenate([gf_curve[:minlen], ga_curve[:minlen]])
                X.append(merged)
                y.append(person)
                idlist.append(f'{person}_No{num}')
        else:
            sub_folder = os.path.join(folder, mode)
            if not os.path.isdir(sub_folder): continue
            for file in sorted(os.listdir(sub_folder)):
                if file.endswith('.csv'):
                    curve = pd.read_csv(os.path.join(sub_folder, file), header=None).iloc[:, 1].values
                    X.append(curve)
                    y.append(person)
                    idlist.append(file.split('.')[0])
    if len(X) == 0: return None, None, None
    minlen = min(len(x) for x in X)
    X = np.array([x[:minlen] for x in X])
    return X, np.array(y), idlist

def save_class_report_to_csv(y_true, y_pred, label_list, outpath):
    cr = classification_report(y_true, y_pred, labels=label_list, output_dict=True)
    cr_df = pd.DataFrame(cr).T
    acc = np.mean(np.array(y_true) == np.array(y_pred))
    cr_df.loc['overall_accuracy'] = [acc] + [None] * (len(cr_df.columns)-1)
    cr_df.to_csv(outpath, encoding='utf-8-sig')
    print(f"分类报告导出到: {outpath}")

def save_confusion_matrix_to_csv(y_true, y_pred, label_list, outpath):
    cm = confusion_matrix(y_true, y_pred, labels=label_list)
    cm_df = pd.DataFrame(cm, index=label_list, columns=label_list)
    cm_df.to_csv(outpath, encoding='utf-8-sig')
    print(f"混淆矩阵导出到: {outpath}")
    return cm_df

def plot_confusion_matrix(cm_df, title, outpng):
    plt.figure(figsize=(7,6))
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues")
    plt.title(title)
    plt.xlabel("预测类别")
    plt.ylabel("真实类别")
    plt.tight_layout()
    plt.savefig(outpng, dpi=200)
    plt.close()
    print(f"混淆矩阵热力图保存到: {outpng}")

def lda_classify_and_plot(X, y, idlist, title, outcsv, outcm_csv, outcr_csv, outcm_png):
    label_list = sorted(list(set(y)))
    lda = LinearDiscriminantAnalysis(n_components=3)
    X_lda = lda.fit_transform(X, y)
    y_pred = lda.predict(X)
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    for group in np.unique(y):
        idx = (y == group)
        ax.scatter(X_lda[idx, 0], X_lda[idx, 1], X_lda[idx, 2], label=group, s=80, alpha=0.8)
    ax.set_xlabel('LDA 1')
    ax.set_ylabel('LDA 2')
    ax.set_zlabel('LDA 3')
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.show()
   
    df = pd.DataFrame({
        "ID": idlist,
        "True": y,
        "Pred": y_pred,
        "LDA1": X_lda[:, 0],
        "LDA2": X_lda[:, 1],
        "LDA3": X_lda[:, 2]
    })
    df.to_csv(outcsv, index=False, encoding='utf-8-sig')
    print(f"主分类结果导出到: {outcsv}")
   
    cm_df = save_confusion_matrix_to_csv(y, y_pred, label_list, outcm_csv)
    save_class_report_to_csv(y, y_pred, label_list, outcr_csv)
    plot_confusion_matrix(pd.read_csv(outcm_csv, index_col=0), title + ' 混淆矩阵', outcm_png)
  
    acc = np.mean(y == y_pred)
    print(f"{title} 分类准确率: {acc:.3f}")


X_ga, y_ga, id_ga = get_data(mode='GA')
if X_ga is not None:
    lda_classify_and_plot(
        X_ga, y_ga, id_ga,
        "仅GA LDA三维分类",
        "GA_lda_result.csv", "GA_confusion_matrix.csv", "GA_class_report.csv", "GA_confusion_matrix.png"
    )


X_gf, y_gf, id_gf = get_data(mode='GF')
if X_gf is not None:
    lda_classify_and_plot(
        X_gf, y_gf, id_gf,
        "仅GF LDA三维分类",
        "GF_lda_result.csv", "GF_confusion_matrix.csv", "GF_class_report.csv", "GF_confusion_matrix.png"
    )


X_cat, y_cat, id_cat = get_data(concat=True)
if X_cat is not None:
    lda_classify_and_plot(
        X_cat, y_cat, id_cat,
        "GF+GA拼接 LDA三维分类",
        "GFGA_concat_lda_result.csv", "GFGA_confusion_matrix.csv", "GFGA_class_report.csv", "GFGA_confusion_matrix.png"
    )
