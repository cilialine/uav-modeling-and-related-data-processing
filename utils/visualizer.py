"""
Visualization utilities - used to display the optimization process and results
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # Non-GUI backend

# Font settings (support for international characters)
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class Visualizer:
    """Visualization utility class"""

    def __init__(self, save_dir='results/plots'):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Style settings
        sns.set_style("whitegrid")
        sns.set_palette("husl")

    def plot_fitness_evolution(self, logger, algorithm_name='GA'):
        """Plot fitness evolution curve"""
        df = logger.get_results_dataframe()
        if df.empty:
            return

        generations = []
        best_fitness = []
        avg_fitness = []
        worst_fitness = []

        # Assume individual_id format: "gen_X_ind_Y"
        df['generation'] = df['individual_id'].str.extract(r'gen_(\d+)')[0].astype(int)

        for gen in sorted(df['generation'].unique()):
            gen_df = df[df['generation'] == gen]
            generations.append(gen)
            best_fitness.append(gen_df['fitness'].max())
            avg_fitness.append(gen_df['fitness'].mean())
            worst_fitness.append(gen_df['fitness'].min())

        fig, ax = plt.subplots(figsize=(12, 6))

        ax.plot(generations, best_fitness, 'o-', label='Best Fitness', linewidth=2, markersize=8)
        ax.plot(generations, avg_fitness, 's-', label='Average Fitness', linewidth=2, markersize=6)
        ax.fill_between(generations, worst_fitness, best_fitness, alpha=0.2)

        ax.set_xlabel('Generation', fontsize=12)
        ax.set_ylabel('Fitness', fontsize=12)
        ax.set_title(f'{algorithm_name} - Fitness Evolution Curve', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = self.save_dir / f'fitness_evolution_{algorithm_name}.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✓ Fitness evolution curve saved to: {save_path}")

    def plot_parameter_distribution(self, logger):
        """Plot parameter distribution"""
        df = logger.get_results_dataframe()
        if df.empty:
            return

        param_cols = [col for col in df.columns if col.startswith('param_')]
        if not param_cols:
            return

        n_params = len(param_cols)
        n_cols = 3
        n_rows = (n_params + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 4))
        axes = axes.flatten() if n_params > 1 else [axes]

        for idx, param_col in enumerate(param_cols):
            ax = axes[idx]
            param_name = param_col.replace('param_', '')

            if pd.api.types.is_numeric_dtype(df[param_col]):
                scatter = ax.scatter(
                    df[param_col], df['fitness'],
                    c=df['fitness'], cmap='viridis',
                    s=100, alpha=0.6, edgecolors='black'
                )
                ax.set_xlabel(param_name, fontsize=11)
                ax.set_ylabel('Fitness', fontsize=11)
                plt.colorbar(scatter, ax=ax, label='Fitness')
            else:
                df_plot = df[[param_col, 'fitness']].copy()
                df_plot.boxplot(by=param_col, ax=ax, patch_artist=True)
                ax.set_xlabel(param_name, fontsize=11)
                ax.set_ylabel('Fitness', fontsize=11)
                ax.set_title('')

            ax.set_title(f'Parameter: {param_name}', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)

        for idx in range(n_params, len(axes)):
            axes[idx].axis('off')

        plt.suptitle(
            'Relationship Between Parameter Distribution and Fitness',
            fontsize=16, fontweight='bold', y=1.00
        )
        plt.tight_layout()
        save_path = self.save_dir / 'parameter_distribution.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✓ Parameter distribution plot saved to: {save_path}")

    def plot_metrics_comparison(self, logger):
        """Plot metric comparison for top individuals"""
        df = logger.get_results_dataframe()
        if df.empty:
            return

        metric_cols = [col for col in df.columns if col.startswith('metric_')]
        if not metric_cols:
            return

        metric_names = [col.replace('metric_', '') for col in metric_cols]
        top10 = df.nlargest(min(10, len(df)), 'fitness')

        fig, ax = plt.subplots(figsize=(12, 6))

        x = np.arange(len(metric_names))
        width = 0.15

        for idx, row in enumerate(top10.itertuples()):
            values = [getattr(row, col) for col in metric_cols]
            offset = (idx - len(top10) / 2) * width
            ax.bar(
                x + offset, values, width,
                label=f'Top {idx + 1} (Fitness: {row.fitness:.3f})',
                alpha=0.8
            )

        ax.set_xlabel('Metrics', fontsize=12)
        ax.set_ylabel('Value', fontsize=12)
        ax.set_title(
            'Top-10 Individuals: Multi-Metric Comparison',
            fontsize=14, fontweight='bold'
        )
        ax.set_xticks(x)
        ax.set_xticklabels(metric_names, rotation=45, ha='right')
        ax.legend(fontsize=9, ncol=2)
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        save_path = self.save_dir / 'metrics_comparison.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✓ Metrics comparison plot saved to: {save_path}")

    def plot_correlation_matrix(self, logger):
        """Plot parameter-metric correlation matrix"""
        df = logger.get_results_dataframe()
        if df.empty:
            return

        param_cols = [col for col in df.columns if col.startswith('param_')]
        metric_cols = [col for col in df.columns if col.startswith('metric_')]

        numeric_cols = [
            col for col in param_cols + metric_cols + ['fitness']
            if pd.api.types.is_numeric_dtype(df[col])
        ]

        if len(numeric_cols) < 2:
            return

        corr_data = df[numeric_cols].corr()

        fig, ax = plt.subplots(figsize=(14, 12))
        sns.heatmap(
            corr_data, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, square=True, linewidths=1,
            cbar_kws={'label': 'Correlation Coefficient'}, ax=ax
        )

        labels = [
            col.replace('param_', 'Param_').replace('metric_', 'Metric_')
            for col in numeric_cols
        ]
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_yticklabels(labels, rotation=0)

        ax.set_title(
            'Parameter-Metric Correlation Heatmap',
            fontsize=14, fontweight='bold', pad=20
        )

        plt.tight_layout()
        save_path = self.save_dir / 'correlation_matrix.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✓ Correlation matrix saved to: {save_path}")

    def plot_best_vs_worst(self, logger):
        """Plot best vs worst individual comparison"""
        df = logger.get_results_dataframe()
        if df.empty or len(df) < 2:
            return

        best = df.nlargest(1, 'fitness').iloc[0]
        worst = df.nsmallest(1, 'fitness').iloc[0]

        metric_cols = [col for col in df.columns if col.startswith('metric_')]
        metric_names = [col.replace('metric_', '') for col in metric_cols]

        best_values = [best[col] for col in metric_cols]
        worst_values = [worst[col] for col in metric_cols]

        fig, ax = plt.subplots(figsize=(12, 6))

        x = np.arange(len(metric_names))
        width = 0.35

        ax.bar(
            x - width / 2, best_values, width,
            label=f'Best (Fitness: {best["fitness"]:.4f})',
            alpha=0.8
        )
        ax.bar(
            x + width / 2, worst_values, width,
            label=f'Worst (Fitness: {worst["fitness"]:.4f})',
            alpha=0.8
        )

        ax.set_xlabel('Metrics', fontsize=12)
        ax.set_ylabel('Value', fontsize=12)
        ax.set_title(
            'Best vs Worst Individual Comparison',
            fontsize=14, fontweight='bold'
        )
        ax.set_xticks(x)
        ax.set_xticklabels(metric_names, rotation=45, ha='right')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        save_path = self.save_dir / 'best_vs_worst.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✓ Best vs worst comparison saved to: {save_path}")

    def create_summary_report(self, logger, algorithm_name='GA'):
        """Generate full visualization report"""
        print("\n" + "=" * 60)
        print("Generating visualization report...")
        print("=" * 60)

        self.plot_fitness_evolution(logger, algorithm_name)
        self.plot_parameter_distribution(logger)
        self.plot_metrics_comparison(logger)
        self.plot_correlation_matrix(logger)
        self.plot_best_vs_worst(logger)

        print("\n" + "=" * 60)
        print(f"All figures have been saved to: {self.save_dir}")
        print("=" * 60 + "\n")
