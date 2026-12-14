"""
Task 4: Advanced Feature Engineering Pipeline
Implements comprehensive feature engineering techniques including mathematical transformations,
categorical encoding, interaction features, polynomial features, and feature selection.
"""

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import (
    OneHotEncoder, LabelEncoder, PolynomialFeatures, StandardScaler
)
from sklearn.feature_selection import (
    SelectKBest, f_classif, mutual_info_classif, RFE
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from typing import List, Dict, Tuple, Optional, Union
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineeringPipeline:
    """
    Comprehensive feature engineering pipeline for creating, transforming,
    and selecting features to improve model performance.
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize the feature engineering pipeline.
        
        Parameters:
        -----------
        random_state : int
            Random seed for reproducibility
        """
        self.random_state = random_state
        self.feature_catalog = {}
        self.encoders = {}
        self.original_features = []
        self.engineered_features = []
        self.feature_importance_scores = {}
        
    def create_mathematical_features(
        self,
        df: pd.DataFrame,
        columns: List[str],
        operations: List[str] = ['log', 'sqrt', 'square', 'cube', 'reciprocal']
    ) -> pd.DataFrame:
        """
        Create new features using mathematical transformations with automatic negative/zero handling.
        """
        df_out = df.copy()
        for col in columns:
            if col not in df_out.columns:
                continue
            for op in operations:
                new_col = f"{col}_{op}"
                if op == 'log':
                    val = np.log1p(np.maximum(0, df_out[col]))
                elif op == 'sqrt':
                    val = np.sqrt(np.maximum(0, df_out[col]))
                elif op == 'square':
                    val = df_out[col] ** 2
                elif op == 'cube':
                    val = df_out[col] ** 3
                elif op == 'reciprocal':
                    val = 1.0 / np.where(df_out[col] == 0, 1e-5, df_out[col])
                elif op == 'exp':
                    val = np.exp(df_out[col])
                else:
                    continue
                df_out[new_col] = val
                self.feature_catalog[new_col] = f"{op.capitalize()} transformation of {col}"
                self.engineered_features.append(new_col)
        return df_out
    
    def create_interaction_features(
        self,
        df: pd.DataFrame,
        column_pairs: List[Tuple[str, str]],
        operations: List[str] = ['multiply', 'add', 'subtract', 'divide', 'ratio']
    ) -> pd.DataFrame:
        """
        Create interaction features between pairs of columns.
        """
        df_out = df.copy()
        for col1, col2 in column_pairs:
            if col1 not in df_out.columns or col2 not in df_out.columns:
                continue
            for op in operations:
                if op in ['add', 'plus']:
                    new_col = f"{col1}_plus_{col2}"
                    val = df_out[col1] + df_out[col2]
                elif op in ['subtract', 'minus', 'sub']:
                    new_col = f"{col1}_minus_{col2}"
                    val = df_out[col1] - df_out[col2]
                elif op in ['multiply', 'mult']:
                    new_col = f"{col1}_x_{col2}"
                    val = df_out[col1] * df_out[col2]
                elif op in ['divide', 'div']:
                    new_col = f"{col1}_div_{col2}"
                    val = df_out[col1] / (df_out[col2] + 1e-5)
                elif op == 'ratio':
                    new_col = f"{col1}_ratio_{col2}"
                    val = df_out[col1] / (df_out[col2] + 1e-5)
                else:
                    continue
                df_out[new_col] = val
                self.feature_catalog[new_col] = f"{op} interaction between {col1} and {col2}"
                self.engineered_features.append(new_col)
        return df_out
    
    def create_aggregation_features(
        self,
        df: pd.DataFrame,
        group_by: str,
        agg_columns: List[str],
        agg_functions: List[str] = ['mean', 'std', 'min', 'max', 'count']
    ) -> pd.DataFrame:
        """
        Create aggregation features based on groupby operations.
        """
        df_out = df.copy()
        if group_by not in df_out.columns:
            return df_out
        for col in agg_columns:
            if col not in df_out.columns:
                continue
            for func in agg_functions:
                new_col = f"{col}_{func}_by_{group_by}"
                val = df_out.groupby(group_by)[col].transform(func)
                df_out[new_col] = val
                self.feature_catalog[new_col] = f"{func.capitalize()} of {col} grouped by {group_by}"
                self.engineered_features.append(new_col)
        return df_out
    
    def encode_onehot(
        self,
        df: pd.DataFrame,
        columns: List[str],
        drop_first: bool = False,
        max_categories: int = 10
    ) -> pd.DataFrame:
        """
        Apply one-hot encoding to categorical columns with max_categories limit and drop_first option.
        """
        df_out = df.copy()
        for col in columns:
            if col not in df_out.columns:
                continue
            series = df_out[col].copy()
            top_cats = series.value_counts().index[:max_categories]
            series = series.apply(lambda x: x if x in top_cats else 'Other')
            dummies = pd.get_dummies(series, prefix=col, drop_first=drop_first, dtype=int)
            for dummy_col in dummies.columns:
                df_out[dummy_col] = dummies[dummy_col]
                self.feature_catalog[dummy_col] = f"One-hot encoded indicator for {col}"
                self.engineered_features.append(dummy_col)
            self.encoders[col] = top_cats
            self.encoders[f"{col}_onehot"] = top_cats
            df_out = df_out.drop(columns=[col])
        return df_out
    
    def encode_label(
        self,
        df: pd.DataFrame,
        columns: List[str]
    ) -> pd.DataFrame:
        """
        Apply label encoding to categorical columns, preserving original columns.
        """
        df_out = df.copy()
        for col in columns:
            if col not in df_out.columns:
                continue
            le = LabelEncoder()
            new_col = f"{col}_label"
            df_out[new_col] = le.fit_transform(df_out[col].astype(str))
            self.encoders[col] = le
            self.encoders[new_col] = le
            self.feature_catalog[new_col] = f"Label encoded feature for {col}"
            self.engineered_features.append(new_col)
        return df_out
    
    def encode_target(
        self,
        df: pd.DataFrame,
        columns: List[str],
        target: str,
        smoothing: float = 0.0
    ) -> pd.DataFrame:
        """
        Apply target encoding to categorical columns with smoothing parameter.
        """
        df_out = df.copy()
        if target not in df_out.columns:
            return df_out
        global_mean = df_out[target].mean()
        for col in columns:
            if col not in df_out.columns:
                continue
            stats = df_out.groupby(col)[target].agg(['count', 'mean'])
            counts = stats['count']
            means = stats['mean']
            smooth = (counts * means + smoothing * global_mean) / (counts + smoothing)
            new_col = f"{col}_target"
            df_out[new_col] = df_out[col].map(smooth)
            target_map = smooth.to_dict()
            self.encoders[col] = target_map
            self.encoders[new_col] = target_map
            self.feature_catalog[new_col] = f"Target encoded feature for {col}"
            self.engineered_features.append(new_col)
        return df_out
    
    def encode_frequency(
        self,
        df: pd.DataFrame,
        columns: List[str]
    ) -> pd.DataFrame:
        """
        Apply frequency encoding (normalized category frequencies).
        """
        df_out = df.copy()
        for col in columns:
            if col not in df_out.columns:
                continue
            freq_map = df_out[col].value_counts(normalize=True).to_dict()
            new_col = f"{col}_freq"
            df_out[new_col] = df_out[col].map(freq_map)
            self.encoders[col] = freq_map
            self.encoders[new_col] = freq_map
            self.feature_catalog[new_col] = f"Frequency encoded feature for {col}"
            self.engineered_features.append(new_col)
        return df_out
    
    def create_polynomial_features(
        self,
        df: pd.DataFrame,
        columns: List[str],
        degree: int = 2,
        include_bias: bool = False
    ) -> pd.DataFrame:
        """
        Create polynomial features with sklearn PolynomialFeatures integration.
        """
        df_out = df.copy()
        valid_cols = [c for c in columns if c in df_out.columns]
        if not valid_cols:
            return df_out
        poly = PolynomialFeatures(degree=degree, include_bias=include_bias)
        poly_matrix = poly.fit_transform(df_out[valid_cols])
        feature_names = poly.get_feature_names_out(valid_cols)
        for i, name in enumerate(feature_names):
            new_col = f"poly_{name}"
            if new_col not in df_out.columns:
                df_out[new_col] = poly_matrix[:, i]
                self.feature_catalog[new_col] = f"Polynomial feature ({name})"
                self.engineered_features.append(new_col)
        return df_out
    
    def select_features_univariate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        k: int = 10,
        score_func=f_classif
    ) -> Tuple[List[str], np.ndarray]:
        """
        Select top k features using univariate statistical tests (f_classif, mutual_info_classif).
        """
        selector = SelectKBest(score_func=score_func, k=min(k, X.shape[1]))
        selector.fit(X, y)
        
        selected_mask = selector.get_support()
        selected_features = X.columns[selected_mask].tolist()
        scores = selector.scores_
        
        self.feature_importance_scores['univariate'] = dict(zip(X.columns, scores))
        return selected_features, scores
    
    def select_features_rfe(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        n_features: int = 10,
        step: int = 1
    ) -> List[str]:
        """
        Select features using Recursive Feature Elimination (RFE with Logistic Regression).
        """
        estimator = LogisticRegression(
            max_iter=1000,
            random_state=self.random_state,
            solver='lbfgs'
        )
        
        selector = RFE(
            estimator=estimator,
            n_features_to_select=min(n_features, X.shape[1]),
            step=step
        )
        selector.fit(X, y)
        
        selected_mask = selector.get_support()
        selected_features = X.columns[selected_mask].tolist()
        
        rankings = dict(zip(X.columns, selector.ranking_))
        self.feature_importance_scores['rfe'] = rankings
        return selected_features
    
    def select_features_model_based(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        n_features: int = 10
    ) -> Tuple[List[str], np.ndarray]:
        """
        Select features using Random Forest model-based feature importance.
        """
        rf = RandomForestClassifier(
            n_estimators=100,
            random_state=self.random_state,
            n_jobs=-1
        )
        rf.fit(X, y)
        
        importances = rf.feature_importances_
        indices = np.argsort(importances)[::-1]
        top_indices = indices[:n_features]
        selected_features = X.columns[top_indices].tolist()
        
        self.feature_importance_scores['random_forest'] = dict(
            zip(X.columns, importances)
        )
        return selected_features, importances
    
    def get_feature_catalog(self) -> pd.DataFrame:
        """
        Get feature catalog DataFrame with descriptions for all engineered features.
        """
        catalog_df = pd.DataFrame([
            {'Feature': k, 'Description': v, 'Type': 'Engineered'}
            for k, v in self.feature_catalog.items()
        ])
        return catalog_df
    
    def evaluate_feature_impact(
        self,
        X_original: pd.DataFrame,
        X_engineered: pd.DataFrame,
        y: pd.Series,
        cv: int = 5
    ) -> Dict[str, float]:
        """
        Performance evaluation comparing original vs. engineered features with cross-validation.
        """
        model = LogisticRegression(
            max_iter=1000,
            random_state=self.random_state,
            solver='lbfgs'
        )
        
        scores_original = cross_val_score(
            model, X_original, y, cv=cv, scoring='accuracy'
        )
        
        scores_engineered = cross_val_score(
            model, X_engineered, y, cv=cv, scoring='accuracy'
        )
        
        return {
            'original_mean': scores_original.mean(),
            'original_std': scores_original.std(),
            'engineered_mean': scores_engineered.mean(),
            'engineered_std': scores_engineered.std(),
            'improvement': scores_engineered.mean() - scores_original.mean()
        }


def create_sample_dataset(
    n_samples: int = 1000,
    n_features: int = 5,
    n_categorical: int = 2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Create a sample dataset for feature engineering demonstration.
    """
    np.random.seed(random_state)
    
    data = {}
    for i in range(n_features):
        data[f'num_feature_{i+1}'] = np.random.randn(n_samples) * 10 + 50
    
    categories_list = [
        ['A', 'B', 'C', 'D'],
        ['X', 'Y', 'Z'],
        ['Low', 'Medium', 'High'],
        ['Type1', 'Type2', 'Type3', 'Type4']
    ]
    
    for i in range(n_categorical):
        categories = categories_list[i % len(categories_list)]
        data[f'cat_feature_{i+1}'] = np.random.choice(categories, size=n_samples)
    
    data['group'] = np.random.choice(['Group1', 'Group2', 'Group3'], size=n_samples)
    
    df = pd.DataFrame(data)
    
    target = (
        0.5 * df['num_feature_1'] +
        0.3 * df['num_feature_2'] +
        0.2 * df['num_feature_1'] * df['num_feature_2'] +
        np.random.randn(n_samples) * 5
    )
    
    y = (target > target.median()).astype(int)
    return df, y


def visualize_feature_importance(
    importance_scores: Dict[str, float],
    top_n: int = 15,
    title: str = 'Feature Importance',
    output_path: str = 'feature_importance.png'
):
    """
    Visualize feature importance bar charts (Top 15 features).
    """
    sorted_features = sorted(
        importance_scores.items(),
        key=lambda x: abs(x[1]),
        reverse=True
    )[:top_n]
    
    features, scores = zip(*sorted_features)
    
    plt.figure(figsize=(10, 8))
    colors = plt.cm.viridis(np.linspace(0, 1, len(features)))
    plt.barh(range(len(features)), scores, color=colors)
    plt.yticks(range(len(features)), features)
    plt.xlabel('Importance Score')
    plt.title(title)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def visualize_feature_correlations(
    df: pd.DataFrame,
    features: List[str],
    title: str = 'Feature Correlation Matrix',
    output_path: str = 'feature_correlations.png'
):
    """
    Correlation heatmap showing correlation structure of top 20 selected features.
    """
    valid_features = [f for f in features if f in df.columns]
    if not valid_features:
        return
    
    corr = df[valid_features].corr()
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        corr,
        annot=False,
        cmap='coolwarm',
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5
    )
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def visualize_pairplot(
    df: pd.DataFrame,
    features: List[str],
    target: Optional[pd.Series] = None,
    output_path: str = 'feature_pairplot.png'
):
    """
    Pair plots to visualize relationships between interaction features, colored by target class.
    """
    features = features[:5]
    valid_features = [f for f in features if f in df.columns]
    if not valid_features:
        return
    
    plot_df = df[valid_features].copy()
    hue = None
    if target is not None:
        plot_df['Target'] = target.values
        hue = 'Target'
    
    pair_plot = sns.pairplot(
        plot_df,
        hue=hue,
        diag_kind='kde',
        plot_kws={'alpha': 0.6},
        height=2.5
    )
    pair_plot.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def visualize_polynomial_impact(
    X_original: np.ndarray,
    X_poly: np.ndarray,
    y: np.ndarray,
    feature_name: str = 'Feature',
    output_path: str = 'polynomial_features.png'
):
    """
    Polynomial impact plot showing polynomial fit capturing non-linear patterns.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].scatter(X_original, y, alpha=0.5, s=20)
    axes[0].set_xlabel(feature_name)
    axes[0].set_ylabel('Target')
    axes[0].set_title('Original Feature vs Target')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].scatter(X_original, y, alpha=0.5, s=20, label='Data')
    
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.linear_model import LinearRegression
    
    poly = PolynomialFeatures(degree=2)
    X_poly_fit = poly.fit_transform(X_original.reshape(-1, 1))
    model = LinearRegression()
    model.fit(X_poly_fit, y)
    
    X_plot = np.linspace(X_original.min(), X_original.max(), 100).reshape(-1, 1)
    X_plot_poly = poly.transform(X_plot)
    y_pred = model.predict(X_plot_poly)
    
    axes[1].plot(X_plot, y_pred, 'r-', linewidth=2, label='Polynomial Fit')
    axes[1].set_xlabel(feature_name)
    axes[1].set_ylabel('Target')
    axes[1].set_title('Polynomial Features (Degree 2)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def visualize_encoding_comparison(
    performance_dict: Dict[str, float],
    output_path: str = 'encoding_comparison.png'
):
    """
    Encoding comparison bar chart across Label, One-Hot, and Frequency encoding.
    """
    methods = list(performance_dict.keys())
    scores = list(performance_dict.values())
    
    plt.figure(figsize=(10, 6))
    colors = plt.cm.Set3(np.linspace(0, 1, len(methods)))
    bars = plt.bar(range(len(methods)), scores, color=colors, edgecolor='black', linewidth=1.5)
    
    for i, (bar, score) in enumerate(zip(bars, scores)):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f'{score:.4f}',
            ha='center',
            va='bottom',
            fontsize=10,
            fontweight='bold'
        )
    
    plt.xticks(range(len(methods)), methods, rotation=45, ha='right')
    plt.ylabel('Model Accuracy')
    plt.title('Performance Comparison: Different Encoding Techniques')
    plt.ylim(0, max(scores) * 1.15)
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def visualize_feature_network(
    interaction_pairs: List[Tuple[str, str]],
    importance_scores: Dict[str, float],
    output_path: str = 'feature_network.png'
):
    """
    Feature network graph visualizing feature interaction dependencies using NetworkX.
    """
    try:
        import networkx as nx
    except ImportError:
        print("NetworkX is not installed. Skipping network visualization.")
        return
    
    G = nx.Graph()
    all_features = set()
    for f1, f2 in interaction_pairs:
        all_features.add(f1)
        all_features.add(f2)
    
    for feature in all_features:
        importance = importance_scores.get(feature, 0.5)
        G.add_node(feature, importance=importance)
    
    for f1, f2 in interaction_pairs:
        G.add_edge(f1, f2)
    
    plt.figure(figsize=(12, 10))
    pos = nx.spring_layout(G, k=0.5, iterations=50)
    
    node_sizes = [
        G.nodes[node].get('importance', 0.5) * 2000
        for node in G.nodes()
    ]
    
    nx.draw_networkx_nodes(
        G, pos,
        node_size=node_sizes,
        node_color='lightblue',
        edgecolors='black',
        linewidths=2
    )
    nx.draw_networkx_edges(G, pos, alpha=0.5, width=2)
    nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold')
    
    plt.title('Feature Interaction Network', fontsize=16)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    print("=" * 80)
    print("Task 4: Advanced Feature Engineering Pipeline")
    print("=" * 80)
    
    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
    output_dir = os.path.join(script_dir, 'Task4_Images')
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Create sample dataset
    df, y = create_sample_dataset(n_samples=1000, n_features=5, n_categorical=2)
    
    # 2. Initialize pipeline
    pipeline = FeatureEngineeringPipeline(random_state=42)
    original_numerical = ['num_feature_1', 'num_feature_2', 'num_feature_3']
    original_categorical = ['cat_feature_1', 'cat_feature_2']
    
    # 3. Mathematical features
    df = pipeline.create_mathematical_features(
        df, columns=original_numerical[:2], operations=['log', 'sqrt', 'square', 'reciprocal']
    )
    
    # 4. Interaction features
    interaction_pairs = [
        ('num_feature_1', 'num_feature_2'),
        ('num_feature_1', 'num_feature_3'),
        ('num_feature_2', 'num_feature_3')
    ]
    df = pipeline.create_interaction_features(
        df, column_pairs=interaction_pairs, operations=['multiply', 'add', 'subtract', 'divide', 'ratio']
    )
    
    # 5. Aggregation features
    df = pipeline.create_aggregation_features(
        df, group_by='group', agg_columns=original_numerical[:2], agg_functions=['mean', 'std', 'min', 'max', 'count']
    )
    
    # 6. Categorical Encodings
    df['target_temp'] = y
    df = pipeline.encode_target(df, columns=['cat_feature_1'], target='target_temp', smoothing=10.0)
    df = pipeline.encode_target(df, columns=['cat_feature_2'], target='target_temp', smoothing=10.0)
    df = df.drop(columns=['target_temp'])
    
    df = pipeline.encode_frequency(df, columns=['group'])
    df = pipeline.encode_label(df, columns=original_categorical)
    df = pipeline.encode_onehot(df, columns=original_categorical + ['group'], drop_first=True, max_categories=10)
    
    # 7. Polynomial features
    df = pipeline.create_polynomial_features(df, columns=original_numerical[:2], degree=2, include_bias=False)
    
    # 8. Feature selections
    selected_univariate, _ = pipeline.select_features_univariate(df, y, k=20, score_func=f_classif)
    selected_rf, _ = pipeline.select_features_model_based(df, y, n_features=20)
    selected_rfe = pipeline.select_features_rfe(df, y, n_features=20, step=5)
    
    # 9. Feature catalog
    catalog = pipeline.get_feature_catalog()
    
    # 10. Performance evaluation
    X_original = df[original_numerical].copy()
    X_engineered = df[selected_rf].copy()
    impact = pipeline.evaluate_feature_impact(X_original, X_engineered, y, cv=5)
    
    # 11. Data Visualizations
    visualize_feature_importance(
        pipeline.feature_importance_scores['random_forest'],
        top_n=15, title='Top 15 Features by Random Forest Importance',
        output_path=os.path.join(output_dir, 'task4_feature_importance.png')
    )
    visualize_feature_importance(
        pipeline.feature_importance_scores['univariate'],
        top_n=15, title='Top 15 Features by Univariate F-Score',
        output_path=os.path.join(output_dir, 'task4_univariate_importance.png')
    )
    visualize_feature_correlations(
        df, features=selected_rf[:20], title='Correlation Matrix of Top 20 Features',
        output_path=os.path.join(output_dir, 'task4_feature_correlations.png')
    )
    interaction_feature_names = [f'{col1}_x_{col2}' for col1, col2 in interaction_pairs]
    visualize_pairplot(
        df, features=interaction_feature_names, target=y,
        output_path=os.path.join(output_dir, 'task4_interaction_pairplot.png')
    )
    visualize_polynomial_impact(
        df['num_feature_1'].values, df[['num_feature_1', 'poly_num_feature_1^2']].values, y.values,
        feature_name='num_feature_1', output_path=os.path.join(output_dir, 'task4_polynomial_impact.png')
    )
    
    # 12. Encoding comparison visualization
    encoding_performance = {}
    df_temp, y_temp = create_sample_dataset(n_samples=1000, random_state=42)
    
    # Label encoding
    df_label = df_temp.copy()
    le1, le2 = LabelEncoder(), LabelEncoder()
    df_label['cat_feature_1_encoded'] = le1.fit_transform(df_label['cat_feature_1'])
    df_label['cat_feature_2_encoded'] = le2.fit_transform(df_label['cat_feature_2'])
    X_label = df_label[['num_feature_1', 'num_feature_2', 'num_feature_3', 'cat_feature_1_encoded', 'cat_feature_2_encoded']]
    model = LogisticRegression(max_iter=1000, random_state=42)
    encoding_performance['Label Encoding'] = cross_val_score(model, X_label, y_temp, cv=5).mean()
    
    # One-hot encoding
    df_onehot = pd.get_dummies(df_temp, columns=['cat_feature_1', 'cat_feature_2'], drop_first=True)
    X_onehot = df_onehot.drop(columns=['group'])
    encoding_performance['One-Hot Encoding'] = cross_val_score(model, X_onehot, y_temp, cv=5).mean()
    
    # Frequency encoding
    freq1 = df_temp['cat_feature_1'].value_counts(normalize=True).to_dict()
    freq2 = df_temp['cat_feature_2'].value_counts(normalize=True).to_dict()
    df_freq = df_temp.copy()
    df_freq['cat_feature_1_freq'] = df_freq['cat_feature_1'].map(freq1)
    df_freq['cat_feature_2_freq'] = df_freq['cat_feature_2'].map(freq2)
    X_freq = df_freq[['num_feature_1', 'num_feature_2', 'num_feature_3', 'cat_feature_1_freq', 'cat_feature_2_freq']]
    encoding_performance['Frequency Encoding'] = cross_val_score(model, X_freq, y_temp, cv=5).mean()
    
    visualize_encoding_comparison(
        encoding_performance, output_path=os.path.join(output_dir, 'task4_encoding_comparison.png')
    )
    
    visualize_feature_network(
        interaction_pairs, pipeline.feature_importance_scores['random_forest'],
        output_path=os.path.join(output_dir, 'task4_feature_network.png')
    )
    
    print("Feature Engineering Pipeline Complete! All visuals saved to Task4_Images/")