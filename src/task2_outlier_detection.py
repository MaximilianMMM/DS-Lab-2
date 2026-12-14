"""
Task 2: Outlier Detection and Treatment with Advanced Visualization

This module implements various outlier detection and treatment techniques,
including statistical methods, machine learning-based detection, and 
comprehensive visualization of outliers and their impact.

Author: MLDS Course
Date: December 2025
"""

import matplotlib
matplotlib.use('Agg')  

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import PowerTransformer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from scipy import stats
from typing import Tuple, Dict, List, Optional
import warnings

warnings.filterwarnings('ignore')


class OutlierAnalyzer:
    """
    A comprehensive outlier analyzer that detects and treats outliers using
    multiple methods and provides detailed visualizations.
    """
    
    def __init__(self, data: pd.DataFrame):
        """
        Initialize the analyzer with a dataset.
        
        Parameters:
            data (pd.DataFrame): Input DataFrame to analyze
        """
        self.data = data.copy()
        self.original_data = data.copy()
        self.outlier_masks = {}
        self.treated_datasets = {}
        
    def _get_numeric_cols(self) -> pd.Index:
        return self.data.select_dtypes(include=[np.number]).columns
        
    def detect_outliers_zscore(self, threshold: float = 3.0) -> pd.DataFrame:
        """
        Detect outliers using Z-score method.
        
        Parameters:
            threshold (float): Z-score threshold for outlier detection
            
        Returns:
            pd.DataFrame: Boolean mask indicating outliers
        """
        numeric_cols = self._get_numeric_cols()
        if len(numeric_cols) == 0:
            mask = pd.DataFrame(index=self.data.index)
        else:
            z_scores = np.abs(stats.zscore(self.data[numeric_cols], nan_policy='omit'))
            mask = pd.DataFrame(z_scores > threshold, index=self.data.index, columns=numeric_cols)
            
        self.outlier_masks['zscore'] = mask
        return mask
    
    def detect_outliers_iqr(self, multiplier: float = 1.5) -> pd.DataFrame:
        """
        Detect outliers using Interquartile Range (IQR) method.
        
        Parameters:
            multiplier (float): IQR multiplier for boundary calculation
            
        Returns:
            pd.DataFrame: Boolean mask indicating outliers
        """
        numeric_cols = self._get_numeric_cols()
        if len(numeric_cols) == 0:
            mask = pd.DataFrame(index=self.data.index)
        else:
            Q1 = self.data[numeric_cols].quantile(0.25)
            Q3 = self.data[numeric_cols].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - multiplier * IQR
            upper_bound = Q3 + multiplier * IQR
            mask = (self.data[numeric_cols] < lower_bound) | (self.data[numeric_cols] > upper_bound)
            
        self.outlier_masks['iqr'] = mask
        return mask
    
    def detect_outliers_isolation_forest(self, contamination: float = 0.1, random_state: int = 42) -> pd.DataFrame:
        """
        Detect outliers using Isolation Forest algorithm.
        
        Parameters:
            contamination (float): Expected proportion of outliers in the dataset
            random_state (int): Random seed for reproducibility
            
        Returns:
            pd.DataFrame: Boolean mask indicating outliers
        """
        numeric_cols = self._get_numeric_cols()
        mask = pd.DataFrame(False, index=self.data.index, columns=numeric_cols)
        
        if len(numeric_cols) > 0:
            iso = IsolationForest(contamination=contamination, random_state=random_state)
            X = self.data[numeric_cols].fillna(self.data[numeric_cols].median())
            preds = iso.fit_predict(X)
            is_outlier = (preds == -1)
            for col in numeric_cols:
                mask[col] = is_outlier
                
        self.outlier_masks['isolation_forest'] = mask
        return mask
    
    def detect_outliers_lof(self, n_neighbors: int = 20, contamination: float = 0.1) -> pd.DataFrame:
        """
        Detect outliers using Local Outlier Factor (LOF) algorithm.
        
        Parameters:
            n_neighbors (int): Number of neighbors to consider
            contamination (float): Expected proportion of outliers
            
        Returns:
            pd.DataFrame: Boolean mask indicating outliers
        """
        numeric_cols = self._get_numeric_cols()
        mask = pd.DataFrame(False, index=self.data.index, columns=numeric_cols)
        
        if len(numeric_cols) > 0:
            k = min(n_neighbors, len(self.data) - 1) if len(self.data) > 1 else 1
            lof = LocalOutlierFactor(n_neighbors=k, contamination=contamination)
            X = self.data[numeric_cols].fillna(self.data[numeric_cols].median())
            preds = lof.fit_predict(X)
            is_outlier = (preds == -1)
            for col in numeric_cols:
                mask[col] = is_outlier
                
        self.outlier_masks['lof'] = mask
        return mask
    
    def get_outlier_summary(self) -> pd.DataFrame:
        """
        Get summary statistics of outliers detected by different methods.
        
        Returns:
            DataFrame with outlier counts for each method
        """
        summary = {}
        for method, mask in self.outlier_masks.items():
            summary[method] = mask.sum()
        df_summary = pd.DataFrame(summary)
        return df_summary
    
    def remove_outliers(self, method: str = 'iqr') -> pd.DataFrame:
        """
        Remove outliers from the dataset.
        
        Parameters:
            method (str): Detection method to use
            
        Returns:
            pd.DataFrame: Dataset with outliers removed
        """
        valid_methods = ['iqr', 'zscore', 'isolation_forest', 'lof']
        if method not in valid_methods and method not in self.outlier_masks:
            raise ValueError(f"Method '{method}' not recognized. Choose from {valid_methods}")

        if method not in self.outlier_masks:
            if method == 'iqr':
                self.detect_outliers_iqr()
            elif method == 'zscore':
                self.detect_outliers_zscore()
            elif method == 'isolation_forest':
                self.detect_outliers_isolation_forest()
            elif method == 'lof':
                self.detect_outliers_lof()

        mask = self.outlier_masks[method].any(axis=1)
        cleaned_df = self.data[~mask].copy()
        
        key_name = f"removed_{method}" if not method.startswith('removed_') else method
        self.treated_datasets[key_name] = cleaned_df
        return cleaned_df
    
    def cap_outliers(self, method: str = 'iqr', multiplier: float = 1.5) -> pd.DataFrame:
        """
        Cap outliers using winsorization.
        
        Parameters:
            method (str): Detection method to use
            multiplier (float): IQR multiplier for bounds
            
        Returns:
            pd.DataFrame: Dataset with capped outliers
        """
        capped_df = self.data.copy()
        numeric_cols = self._get_numeric_cols()
        
        for col in numeric_cols:
            if method == 'zscore':
                mean = capped_df[col].mean()
                std = capped_df[col].std()
                lower = mean - multiplier * std
                upper = mean + multiplier * std
            else:
                Q1 = capped_df[col].quantile(0.25)
                Q3 = capped_df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - multiplier * IQR
                upper = Q3 + multiplier * IQR
                
            capped_df[col] = capped_df[col].clip(lower=lower, upper=upper)
            
        self.treated_datasets['capped'] = capped_df
        return capped_df
    
    def transform_outliers_log(self) -> pd.DataFrame:
        """
        Transform data using log transformation.
        
        Returns:
            pd.DataFrame: Dataset with log-transformed values
        """
        log_df = self.data.copy()
        numeric_cols = self._get_numeric_cols()
        
        for col in numeric_cols:
            min_val = log_df[col].min()
            if min_val <= 0:
                shift = abs(min_val) + 1.0
                log_df[col] = np.log1p(log_df[col] + shift)
            else:
                log_df[col] = np.log1p(log_df[col])
                
        self.treated_datasets['log_transform'] = log_df
        return log_df
    
    def transform_outliers_boxcox(self) -> pd.DataFrame:
        """
        Transform data using Box-Cox/Yeo-Johnson transformation.
        
        Returns:
            pd.DataFrame: Dataset with power-transformed values
        """
        boxcox_df = self.data.copy()
        numeric_cols = self._get_numeric_cols()
        
        if len(numeric_cols) > 0:
            pt = PowerTransformer(method='yeo-johnson')
            boxcox_df[numeric_cols] = pt.fit_transform(boxcox_df[numeric_cols])
            
        self.treated_datasets['boxcox_transform'] = boxcox_df
        return boxcox_df
    
    def evaluate_model_performance(self, target_col: str, 
                                   dataset_name: str = 'original') -> Dict[str, float]:
        """
        Evaluate model performance with and without outliers.
        
        Args:
            target_col: Name of target column
            dataset_name: Dataset to evaluate ('original' or treated dataset name)
            
        Returns:
            Dictionary with performance metrics
        """
        if dataset_name == 'original':
            eval_data = self.original_data.copy()
        elif dataset_name in self.treated_datasets:
            eval_data = self.treated_datasets[dataset_name].copy()
        else:
            found_key = None
            for key in self.treated_datasets:
                if dataset_name in key or key in dataset_name:
                    found_key = key
                    break
            if found_key:
                eval_data = self.treated_datasets[found_key].copy()
            else:
                raise ValueError(f"Dataset '{dataset_name}' not found in treated_datasets")
            
        if target_col not in eval_data.columns:
            raise ValueError(f"Target column '{target_col}' not found")
            
        X = eval_data.drop(columns=[target_col]).select_dtypes(include=[np.number])
        y = eval_data[target_col]
        
        X = X.fillna(X.median())
        
        cv_splits = min(5, len(eval_data)) if len(eval_data) >= 2 else 2
        model = LinearRegression()
        cv_scores = cross_val_score(model, X, y, cv=cv_splits, scoring='r2')
        
        mean_score = float(np.mean(cv_scores))
        std_score = float(np.std(cv_scores))
        
        return {
            'mean_cv_score': mean_score,
            'std_cv_score': std_score,
            'r2_score': mean_score,
            'r2_std': std_score
        }
    
    def visualize_outliers_boxplot(self, figsize: Tuple[int, int] = (15, 10)):
        """
        Create box plots showing outliers.
        
        Parameters:
            figsize (Tuple[int, int]): Figure size for plots
            
        Returns:
            matplotlib.figure.Figure: The generated figure object
        """
        numeric_cols = self._get_numeric_cols()[:6]
        if len(numeric_cols) == 0:
            return plt.figure()
            
        n_cols = min(3, len(numeric_cols))
        n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = np.array(axes).flatten() if len(numeric_cols) > 1 else [axes]
        
        for idx, col in enumerate(numeric_cols):
            ax = axes[idx]
            sns.boxplot(y=self.data[col], ax=ax, color='skyblue')
            ax.set_title(f'Boxplot: {col}', fontweight='bold')
            ax.grid(alpha=0.3)
            
        for idx in range(len(numeric_cols), len(axes)):
            axes[idx].axis('off')
            
        plt.suptitle('Box Plots for Outlier Identification', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        return fig
    
    def visualize_outliers_violin(self, figsize: Tuple[int, int] = (15, 10)):
        """
        Create violin plots showing distribution with outliers.
        
        Args:
            figsize: Figure size for plots
        """
        numeric_cols = self._get_numeric_cols()[:6]
        if len(numeric_cols) == 0:
            return plt.figure()
            
        n_cols = min(3, len(numeric_cols))
        n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = np.array(axes).flatten() if len(numeric_cols) > 1 else [axes]
        
        for idx, col in enumerate(numeric_cols):
            ax = axes[idx]
            sns.violinplot(y=self.data[col], ax=ax, color='lightgreen', inner='quartile')
            ax.set_title(f'Violin Plot: {col}', fontweight='bold')
            ax.grid(alpha=0.3)
            
        for idx in range(len(numeric_cols), len(axes)):
            axes[idx].axis('off')
            
        plt.suptitle('Violin Plots for Distribution Density and Outliers', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        return fig
    
    def visualize_outliers_scatter(self, x_col: str, y_col: str, figsize: Tuple[int, int] = (15, 5)):
        """
        Create scatter plots showing outliers detected by different methods.
        
        Args:
            x_col: Column for x-axis
            y_col: Column for y-axis
            figsize: Figure size for plots
        """
        if x_col not in self.data.columns or y_col not in self.data.columns:
            print(f"Column not found: {x_col} or {y_col}")
            return None

        fig, axes = plt.subplots(1, 3, figsize=figsize)
        methods = ['zscore', 'iqr', 'isolation_forest']
        
        for idx, method in enumerate(methods):
            ax = axes[idx]
            if method not in self.outlier_masks:
                if method == 'zscore':
                    self.detect_outliers_zscore()
                elif method == 'iqr':
                    self.detect_outliers_iqr()
                elif method == 'isolation_forest':
                    self.detect_outliers_isolation_forest()
                    
            mask = self.outlier_masks[method]
            is_outlier = mask[x_col] | mask[y_col] if (x_col in mask.columns and y_col in mask.columns) else pd.Series(False, index=self.data.index)
            
            ax.scatter(self.data[~is_outlier][x_col], self.data[~is_outlier][y_col], color='blue', alpha=0.6, label='Normal')
            ax.scatter(self.data[is_outlier][x_col], self.data[is_outlier][y_col], color='red', alpha=0.8, label='Outlier')
            ax.set_title(f'Method: {method.upper()}', fontweight='bold')
            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)
            ax.legend()
            ax.grid(alpha=0.3)
            
        plt.suptitle(f'Outlier Detection Comparison: {x_col} vs {y_col}', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        return fig
    
    def visualize_3d_outliers(self, x_col: str, y_col: str, z_col: str, method: str = 'isolation_forest', figsize: Tuple[int, int] = (12, 8)):
        """
        Create three-dimensional scatter plot showing multivariate outliers.
        
        Args:
            x_col, y_col, z_col: Columns for three-dimensional axes
            method: Detection method to use
            figsize: Figure size for plot
        """
        if any(col not in self.data.columns for col in [x_col, y_col, z_col]):
            print(f"Column not found: one or more of [{x_col}, {y_col}, {z_col}]")
            return None

        if method not in self.outlier_masks:
            print(f"Outlier detection not found for method '{method}'")
            return None

        from mpl_toolkits.mplot3d import Axes3D
        
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')
        
        mask = self.outlier_masks[method]
        is_outlier = mask[x_col] | mask[y_col] | mask[z_col] if all(c in mask.columns for c in [x_col, y_col, z_col]) else pd.Series(False, index=self.data.index)
        
        ax.scatter(self.data[~is_outlier][x_col], self.data[~is_outlier][y_col], self.data[~is_outlier][z_col], c='blue', alpha=0.6, label='Normal')
        ax.scatter(self.data[is_outlier][x_col], self.data[is_outlier][y_col], self.data[is_outlier][z_col], c='red', alpha=0.9, s=50, label='Outlier')
        
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_zlabel(z_col)
        ax.set_title(f'3D Outlier Detection ({method.upper()})', fontweight='bold')
        ax.legend()
        return fig
    
    def visualize_treatment_comparison(self, column: str, figsize: Tuple[int, int] = (15, 10)):
        """
        Compare distributions before and after different treatments.
        
        Args:
            column: Column to visualize
            figsize: Figure size for plots
        """
        if column not in self.data.columns:
            print(f"Column '{column}' not found")
            return None
        
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        axes = axes.flatten()
        
        # Original data
        ax = axes[0]
        self.original_data[column].hist(bins=30, ax=ax, color='skyblue', edgecolor='black', alpha=0.7)
        ax.axvline(self.original_data[column].mean(), color='red', linestyle='--', linewidth=2, label='Mean')
        ax.set_title('Original Data', fontweight='bold')
        ax.set_xlabel(column)
        ax.set_ylabel('Frequency')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        # Treated datasets
        treatment_names = list(self.treated_datasets.keys())[:5]
        for idx, name in enumerate(treatment_names, start=1):
            ax = axes[idx]
            treated_data = self.treated_datasets[name]
            if column in treated_data.columns:
                treated_data[column].hist(bins=30, ax=ax, color='lightcoral', 
                                          edgecolor='black', alpha=0.7)
                ax.axvline(treated_data[column].mean(), color='red', 
                          linestyle='--', linewidth=2, label='Mean')
                ax.set_title(f'{name.replace("_", " ").title()}', fontweight='bold')
                ax.set_xlabel(column)
                ax.set_ylabel('Frequency')
                ax.legend()
                ax.grid(axis='y', alpha=0.3)
        
        # Hide unused subplots
        for idx in range(len(treatment_names) + 1, len(axes)):
            axes[idx].axis('off')
        
        plt.suptitle(f'Treatment Comparison: {column}', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        return fig
    
    def visualize_qq_plots(self, figsize: Tuple[int, int] = (15, 10)):
        """
        Create Q-Q plots to assess normality before and after treatment.
        
        Args:
            figsize: Figure size for plots
        """
        numeric_cols = self._get_numeric_cols()[:6]
        
        if len(numeric_cols) == 0:
            print("No numeric columns to visualize")
            return None
        
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        axes = axes.flatten()
        
        for idx, col in enumerate(numeric_cols):
            ax = axes[idx]
            
            stats.probplot(self.data[col].dropna(), dist="norm", plot=ax)
            ax.set_title(f'Q-Q Plot: {col}', fontweight='bold')
            ax.grid(alpha=0.3)
        
        # Hide unused subplots
        for idx in range(len(numeric_cols), len(axes)):
            axes[idx].axis('off')
        
        plt.suptitle('Q-Q Plots for Normality Assessment', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        return fig


def create_sample_dataset_with_outliers() -> pd.DataFrame:
    """
    Create a sample dataset with outliers for demonstration.
    
    Returns:
        pd.DataFrame: Dataset with outliers
    """
    np.random.seed(42)
    n_samples = 300
    
    # Create base data
    data = {
        'feature1': np.random.normal(100, 15, n_samples),
        'feature2': np.random.exponential(50, n_samples),
        'feature3': np.random.normal(500, 100, n_samples),
        'feature4': np.random.uniform(0, 100, n_samples),
        'target': np.random.normal(200, 30, n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Add synthetic target relationship
    df['target'] = 0.5 * df['feature1'] + 0.3 * df['feature2'] + np.random.normal(0, 10, n_samples)
    
    # Inject outliers
    # Extreme high values in feature1
    outlier_indices = np.random.choice(df.index, size=15, replace=False)
    df.loc[outlier_indices, 'feature1'] = np.random.uniform(200, 300, len(outlier_indices))
    
    # Extreme low values in feature2
    outlier_indices = np.random.choice(df.index, size=10, replace=False)
    df.loc[outlier_indices, 'feature2'] = np.random.uniform(200, 400, len(outlier_indices))
    
    # Random extreme values in feature3
    outlier_indices = np.random.choice(df.index, size=20, replace=False)
    # Split outliers into low and high
    low_outliers = outlier_indices[:len(outlier_indices)//2]
    high_outliers = outlier_indices[len(outlier_indices)//2:]
    df.loc[low_outliers, 'feature3'] = np.random.uniform(0, 100, len(low_outliers))
    df.loc[high_outliers, 'feature3'] = np.random.uniform(1000, 1500, len(high_outliers))
    
    return df


def main():
    """
    Main function demonstrating the complete Task 2 workflow.
    
    Returns:
        OutlierAnalyzer: Configured analyzer object
    """
    print("=" * 80)
    print("Task 2: Outlier Detection and Treatment with Advanced Visualization")
    print("=" * 80)
    print()
    
    # Визначення директорії скрипту та створення директорії Task2_Images
    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
    output_dir = os.path.join(script_dir, 'Task2_Images')
    os.makedirs(output_dir, exist_ok=True)
    
    # Create sample dataset
    print("Creating sample dataset with outliers...")
    df = create_sample_dataset_with_outliers()
    print(f"Dataset created: {df.shape[0]} rows, {df.shape[1]} columns")
    print()
    
    # Initialize analyzer
    analyzer = OutlierAnalyzer(df)
    
    # Detect outliers using different methods
    print("1. OUTLIER DETECTION")
    print("-" * 80)
    
    print("  a) Z-Score Detection...")
    zscore_outliers = analyzer.detect_outliers_zscore(threshold=3.0)
    print(f"     Outliers detected: {zscore_outliers.sum().sum()}")
    
    print("  b) IQR Detection...")
    iqr_outliers = analyzer.detect_outliers_iqr(multiplier=1.5)
    print(f"     Outliers detected: {iqr_outliers.sum().sum()}")
    
    print("  c) Isolation Forest Detection...")
    iso_outliers = analyzer.detect_outliers_isolation_forest(contamination=0.1)
    print(f"     Outliers detected: {iso_outliers.sum().sum()}")
    
    print("  d) Local Outlier Factor Detection...")
    lof_outliers = analyzer.detect_outliers_lof(n_neighbors=20, contamination=0.1)
    print(f"     Outliers detected: {lof_outliers.sum().sum()}")
    print()
    
    # Get outlier summary
    print("2. OUTLIER SUMMARY")
    print("-" * 80)
    summary = analyzer.get_outlier_summary()
    print(summary)
    print()
    
    # Apply different treatment strategies
    print("3. OUTLIER TREATMENT")
    print("-" * 80)
    
    print("  a) Removing outliers (IQR method)...")
    removed_data = analyzer.remove_outliers(method='iqr')
    print(f"     Rows after removal: {len(removed_data)} (removed {len(df) - len(removed_data)})")
    
    print("  b) Capping outliers (Winsorization)...")
    capped_data = analyzer.cap_outliers(multiplier=1.5)
    print(f"     Data capped at IQR bounds")
    
    print("  c) Log transformation...")
    log_data = analyzer.transform_outliers_log()
    print(f"     Log transformation applied")
    
    print("  d) Box-Cox transformation...")
    boxcox_data = analyzer.transform_outliers_boxcox()
    print(f"     Box-Cox/Yeo-Johnson transformation applied")
    print()
    
    # Evaluate model performance
    print("4. MODEL PERFORMANCE COMPARISON")
    print("-" * 80)
    
    datasets_to_evaluate = ['original', 'removed_iqr', 'capped', 'log_transform']
    for dataset_name in datasets_to_evaluate:
        try:
            performance = analyzer.evaluate_model_performance('target', dataset_name)
            print(f"  {dataset_name.replace('_', ' ').title()}:")
            print(f"    R² Score: {performance['r2_score']:.4f} (±{performance['r2_std']:.4f})")
        except Exception as e:
            print(f"  {dataset_name}: Could not evaluate - {str(e)}")
    print()
    
    # Generate visualizations
    print("5. GENERATING VISUALIZATIONS")
    print("-" * 80)
    
    print("  Creating box plots...")
    analyzer.visualize_outliers_boxplot()
    path_box = os.path.join(output_dir, 'task2_boxplots.png')
    plt.savefig(path_box, dpi=300, bbox_inches='tight')
    print(f"  Saved: {path_box}")
    
    print("  Creating violin plots...")
    analyzer.visualize_outliers_violin()
    path_violin = os.path.join(output_dir, 'task2_violin_plots.png')
    plt.savefig(path_violin, dpi=300, bbox_inches='tight')
    print(f"  Saved: {path_violin}")
    
    print("  Creating scatter plots with outlier detection...")
    analyzer.visualize_outliers_scatter('feature1', 'feature2')
    path_scatter = os.path.join(output_dir, 'task2_scatter_outliers.png')
    plt.savefig(path_scatter, dpi=300, bbox_inches='tight')
    print(f"  Saved: {path_scatter}")
    
    print("  Creating 3D outlier visualization...")
    analyzer.visualize_3d_outliers('feature1', 'feature2', 'feature3', method='isolation_forest')
    path_3d = os.path.join(output_dir, 'task2_3d_outliers.png')
    plt.savefig(path_3d, dpi=300, bbox_inches='tight')
    print(f"  Saved: {path_3d}")
    
    print("  Creating treatment comparison plots...")
    analyzer.visualize_treatment_comparison('feature1')
    path_treatment = os.path.join(output_dir, 'task2_treatment_comparison.png')
    plt.savefig(path_treatment, dpi=300, bbox_inches='tight')
    print(f"  Saved: {path_treatment}")
    
    print("  Creating Q-Q plots...")
    analyzer.visualize_qq_plots()
    path_qq = os.path.join(output_dir, 'task2_qq_plots.png')
    plt.savefig(path_qq, dpi=300, bbox_inches='tight')
    print(f"  Saved: {path_qq}")
    print()
    
    print("=" * 80)
    print("Task 2 completed successfully!")
    print("=" * 80)
    
    return analyzer


if __name__ == "__main__":
    analyzer = main()