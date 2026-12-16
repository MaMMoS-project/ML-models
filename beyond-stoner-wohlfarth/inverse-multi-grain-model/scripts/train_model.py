#!/usr/bin/env python
"""
Script for model training and evaluation.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os
import yaml
import argparse
import importlib
import json
from typing import Dict, Tuple, Any
from sklearn.model_selection import train_test_split
import pickle
import torch

# Add the src directory to the Python path
# src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src'))
# sys.path.append(src_dir)

from src.utils.data_preprocessing import preprocess_data
from src.utils.clustering_hardsoft import get_hard_soft_clusters, threshold_clustering, kmeans_clustering
from src.utils.supervised_clustering import apply_inverse_supervised_hardsoft_clustering
from src.utils.labels_preprocessing import add_magnetic_properties
from src.utils.log_to_file import log_output
from src.models.evaluator import Evaluator
from src.models.scalers import scale_data
from src.models.train_rf import calculate_jackknife_variance

import mammos_entity as me
import mammos_units as u

# Create log directory 
log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'logs')
os.makedirs(log_dir, exist_ok=True)

class MLPipeline:
    """Main class for running the ML pipeline with consistent data handling."""
    
    def __init__(self, config_path: str):
        """Initialize with configuration file path."""

        self.config = self._load_config(config_path)
        self.evaluator = Evaluator(self.config)
        
        # Initialize results directory from config
        results_dir = self.config.get('data', {}).get('results_dir', 'results')
        self.results_dir = Path(results_dir)
        
        # Create results directory if it doesn't exist
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
    @log_output('logs/run_ml_pipeline.txt')
    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
            print("\nLoaded configurations:")
            print(json.dumps(config['preprocessing']['configurations'], indent=2))
            return config

    def _report_physical(self) -> bool:
        """Whether to additionally report physical-unit metrics (expm1 inverse of log1p).

        Default False -> only log-space metrics, consistent with the single-grain pipeline.
        Enable with `evaluation: {report_physical: true}` in the config."""
        return bool((self.config.get('evaluation', {}) or {}).get('report_physical', False))

    def process_dataset(self, df: pd.DataFrame, cluster_name: str = "") -> Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]:
        """Process a dataset with different preprocessing configurations."""
        all_datasets = {}
        
        for config_name, config_params in self.config['preprocessing']['configurations'].items():
            # Process dataset with current configuration
            X_processed, y_processed = preprocess_data(
                df,
                input_columns=self.config['preprocessing']['input_columns'],
                output_columns=self.config['preprocessing']['output_columns'],
                **config_params
            )
            
            dataset_name = f"{config_name}{cluster_name}"
            all_datasets[dataset_name] = (X_processed, y_processed)
            
            print(f"Processed dataset: {dataset_name}")
        
        return all_datasets
    
    def train_and_evaluate_model(self, model_name: str, model_config: dict, datasets: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]):
        """Train and evaluate a specific model."""
        try:
            # Import model module
            module = importlib.import_module(f"src.models.{model_config['module']}")
            train_func = getattr(module, model_config['function'])
            
            results = {}
            for dataset_name, (X, y) in datasets.items():
                print(f"\nTraining {model_name} on {dataset_name}...")
                
                # Create train/test split 
                X_train_raw, X_test_raw, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                
                for scaler_type in self.config['scaling']['enabled_scalers']:
                    print(f"Using scaler: {scaler_type}")
                    
                    # Scale data for both training and evaluation
                    X_train_np = X_train_raw.to_numpy() if hasattr(X_train_raw, 'to_numpy') else X_train_raw
                    X_test_np = X_test_raw.to_numpy() if hasattr(X_test_raw, 'to_numpy') else X_test_raw
                    X_train_scaled, X_test_scaled, scaler = scale_data(X_train_np, X_test_np, scaler_type)
                    
                    # Always preserve feature names if they existed in original data
                    feature_names = None
                    if hasattr(X_train_raw, 'columns'):
                        feature_names = X_train_raw.columns
                        X_train = pd.DataFrame(X_train_scaled, columns=feature_names, index=X_train_raw.index)
                        X_test = pd.DataFrame(X_test_scaled, columns=feature_names, index=X_test_raw.index)
                    else:
                        X_train = X_train_scaled
                        X_test = X_test_scaled
                    
                    # Add cross-validation config to model parameters
                    model_params = model_config.get('params', {})
                    model_params['cv_config'] = self.config['cross_validation']

                    # Optional per-split FIXED hyper-parameters: when the model config provides
                    # `fixed_best_params: {<dataset_name>: {...}}`, this split's grid collapses to
                    # the single chosen configuration (no re-search). Used by the held-out
                    # validation to reproduce the originally-selected model exactly.
                    fixed_bp = (model_config.get('fixed_best_params') or {}).get(dataset_name)
                    if fixed_bp:
                        model_params = dict(model_params)                       # don't mutate shared config
                        model_params['param_grid'] = {k: [v] for k, v in fixed_bp.items()}
                        print(f"  using FIXED params for {dataset_name}: {fixed_bp}")
                    
                    # Add additional parameters for feature importance plotting
                    if model_config['module'] == 'train_rf' and model_params.get('show_feature_importance', False):
                        model_params['results_dir'] = self.config['data']['results_dir']
                        model_params['dataset_name'] = dataset_name
                        model_params['scaler_type'] = scaler_type
                    
                    # Train on the scaled training data
                    model, best_params = train_func(X_train, y_train, **model_params)
                    print(f"Best parameters: {best_params}")
                    
                    # Calculate jackknife variance for Random Forest models
                    errors = None
                    if model_config['module'] == 'train_rf':
                        errors = calculate_jackknife_variance(model, X_train, X_test, y_train)
                        
                        # Store errors in results for later use
                        if errors is not None:
                            if 'rf_errors' not in results:
                                results['rf_errors'] = {}
                            results['rf_errors'][f"{dataset_name}_{scaler_type}"] = errors
                    
                    # Physical-unit metrics (expm1 inverse of log1p) are reported only when the
                    # targets were log-transformed AND evaluation.report_physical is enabled.
                    # Default off -> log-space metrics only, consistent with the single-grain code.
                    log_transformed = any(
                        dataset_name.startswith(cn) and bool(cp.get('apply_log_transform', False))
                        for cn, cp in self.config['preprocessing']['configurations'].items())
                    apply_log = log_transformed and self._report_physical()

                    # Evaluate the model using our evaluator with the scaled data
                    metrics = self.evaluator.evaluate_model(
                        model, X_train, y_train, X_test, y_test, dataset_name, model_name,
                        errors=errors, scaler=scaler, apply_log=apply_log
                    )
                    
                    # Store results
                    results[f"{dataset_name}_{scaler_type}"] = {
                        'model': model,
                        'best_params': best_params,
                        'scaler': scaler,
                        'metrics': metrics
                    }
                    
                    # Add errors if available
                    if errors is not None:
                        results[f"{dataset_name}_{scaler_type}"]['errors'] = errors
            
            return results
        
        except Exception as e:
            print(f"Error training {model_name}: {str(e)}")
            import traceback
            traceback.print_exc()
            return None
    
    #@log_output('logs/run_ml_pipeline.txt')
    def run(self):
        """Run the complete pipeline."""
        
        print(f"Using config file: {self.config}")
        
        # Create results directory
        results_dir = Path(self.config['data']['results_dir'])
        results_dir.mkdir(exist_ok=True)
        
        # Read the dataset
        try:
            #df = pd.read_csv(self.config['data']['input_file'])
            content = me.from_csv(self.config['data']['input_file'])
            df = content.to_dataframe(include_units=False)
            df = df.dropna()
            # Drop non-feature auxiliary/id columns if present. The single-grain CSV carries
            # a constant 'D' (demagnetizing factor) and a 'filepath'; the multigrain CSV
            # carries a 'sample_id' and no 'D'. Only Ms/A/K1/Hc/Mr/BHmax must remain.
            df = df.drop(columns=[c for c in ('D', 'sample_id', 'filepath', 'file_path')
                                  if c in df.columns])

            df = df.rename(columns={"Ms": "Ms (A/m)", "A": "A (J/m)", "K1": "K (J/m^3)", "Hc": "Hc (A/m)", "Mr": "Mr (A/m)", "BHmax": "BHmax (J/m^3)"})

            print("Datasize before droping: \n", df.shape[0])
            df = df[df['Mr (A/m)'] >= 1e4]
            df = df[df['Hc (A/m)'] >= 1e4]
            print("Datasize after droping: \n", df.shape[0])

            print("Dataset loaded successfully")
            print(f"Dataset shape: {df.shape}")
        except FileNotFoundError:
            print(f"Error: Could not find the dataset at {self.config['data']['input_file']}")
            return
        
        # Check if computation of analytical magnetic properties and differences is needed
        compute_difference = self.config.get('data', {}).get('compute_difference', False)
        
        if compute_difference:
            print("\nAdding computed magnetic properties and calculating differences...")
            output_columns = self.config['preprocessing']['output_columns']
            df = add_magnetic_properties(df, output_columns=output_columns, compute_differences=True)
            
            # Get the list of difference columns added
            diff_columns = [f"{col.split(' ')[0]}_diff {col.split(' ')[1]}" for col in output_columns 
                           if col in df.columns and f"{col.split(' ')[0]}_diff {col.split(' ')[1]}" in df.columns]
            
            print(f"Added difference columns: {diff_columns}")
            
            # Get the list of analytical columns added
            analyt_columns = [f"{col.split(' ')[0]}_analyt {col.split(' ')[1]}" for col in output_columns 
                             if f"{col.split(' ')[0]}_analyt {col.split(' ')[1]}" in df.columns]
            
            print(f"Added analytical columns: {analyt_columns}")
            
            # Change the output columns to use the difference columns for training and evaluation
            print(f"\nChanging output columns from original values to differences...")
            print(f"Original output columns: {self.config['preprocessing']['output_columns']}")
            self.config['preprocessing']['output_columns'] = diff_columns
            print(f"New output columns: {self.config['preprocessing']['output_columns']}")
            
            # Save the original and analytical columns for reference
            self.config['preprocessing']['original_output_columns'] = output_columns
            self.config['preprocessing']['analytical_output_columns'] = analyt_columns
        
        # Get clusters based on the specified clustering method
        clustering_method = self.config.get('clustering', {}).get('method', 'supervised')
        clustering_model_path = self.config.get('clustering', {}).get('model_path', None)
        
        print(f"\nUsing clustering method: {clustering_method}")
        
        if clustering_method == 'threshold':
            # Use threshold-based clustering
            df_clusters = threshold_clustering(df)
            df_cluster0 = df_clusters[df_clusters['Clusters'] == 0]
            df_cluster1 = df_clusters[df_clusters['Clusters'] == 1]
            cluster_col = 'Clusters'
        elif clustering_method == 'kmeans':
            # Use k-means clustering
            df_clusters = kmeans_clustering(df)
            df_cluster0 = df_clusters[df_clusters['Clusters_KMeans'] == 0]
            df_cluster1 = df_clusters[df_clusters['Clusters_KMeans'] == 1]
            cluster_col = 'Clusters_KMeans'
        else:  # Default to supervised
            # Use supervised clustering (either train new model or apply existing one)
            try:
                # Try to apply an existing model
                df_clusters = apply_inverse_supervised_hardsoft_clustering(df, model_path=clustering_model_path)
                print("Applied pre-trained supervised clustering model")
            except Exception as e:
                print(f"Could not apply pre-trained model: {str(e)}")
                print("Falling back to get_hard_soft_clusters with supervised method")
                # Fall back to get_hard_soft_clusters with supervised method
                cluster_dict = get_hard_soft_clusters(df, method='supervised')
                df_clusters = cluster_dict['all']
            
            df_cluster0 = df_clusters[df_clusters['pred_clusters'] == 0]
            df_cluster1 = df_clusters[df_clusters['pred_clusters'] == 1]
            cluster_col = 'Clusters_Supervised'
        
        print(f"Total samples: {len(df)}")
        print(f"Cluster 0 samples: {len(df_cluster0)}")
        print(f"Cluster 1 samples: {len(df_cluster1)}")
        
        # Process datasets
        datasets = {
            'all': self.process_dataset(df, "_all"),
            'cluster0': self.process_dataset(df_cluster0, "_cluster0"),
            'cluster1': self.process_dataset(df_cluster1, "_cluster1")
        }
        
        # Train and evaluate enabled models
        all_results = {}
        for model_name, model_config in self.config['models'].items():
            if model_config['enabled']:
                print(f"\nTraining and evaluating {model_name}...")
                model_results = {}
                
                for dataset_type, dataset_dict in datasets.items():
                    print(f"\nProcessing {dataset_type} dataset...")
                    results = self.train_and_evaluate_model(
                        model_name, model_config, dataset_dict
                    )
                    if results:
                        model_results[dataset_type] = results
                
                all_results[model_name] = model_results

        # ---- EXTRA VALIDATION (guarded; never breaks the main training) ----
        val_cfg = self.config.get('validation', {}) or {}
        scaler0 = self.config['scaling']['enabled_scalers'][0]

        def _apply_log_for(ds_name):
            # physical-unit R^2 in robustness/routing: only when log-transformed AND toggle on
            return self._report_physical() and any(
                ds_name.startswith(cn) and bool(cp.get('apply_log_transform', False))
                for cn, cp in self.config['preprocessing']['configurations'].items())

        # (1) Repeated-CV robustness: retrain each selected model (fixed best params) across folds
        if val_cfg.get('repeated_cv', True):
            try:
                from src.models.validation_extras import repeated_cv_score
                rcfg = self.config.get('cross_validation', {})
                n_splits = int(val_cfg.get('repeated_cv_splits', 5))
                n_repeats = int(val_cfg.get('repeated_cv_repeats', 1))
                robustness = {}
                for model_name, model_config in self.config['models'].items():
                    if not model_config['enabled']:
                        continue
                    try:
                        module = importlib.import_module(f"src.models.{model_config['module']}")
                        train_func = getattr(module, model_config['function'])
                        ds_name, (Xp, yp) = next(iter(datasets['all'].items()))
                        key = f"{ds_name}_{scaler0}"
                        bp = all_results[model_name]['all'][key]['best_params']
                        robustness[model_name] = repeated_cv_score(
                            train_func, model_config['module'], bp, Xp, yp,
                            _apply_log_for(ds_name), rcfg, n_splits=n_splits, n_repeats=n_repeats)
                        r = robustness[model_name]
                        print(f"[robustness] {model_name}: log R2 = {r['r2_log_mean']:.4f} +/- "
                              f"{r['r2_log_std']:.4f}" +
                              (f" | phys R2 = {r['r2_phys_mean']:.4f} +/- {r['r2_phys_std']:.4f}"
                               if 'r2_phys_mean' in r else ""))
                    except Exception as e:
                        print(f"[robustness] {model_name} failed: {e}")
                        robustness[model_name] = {'error': str(e)}
                with open(self.results_dir / 'robustness_cv.json', 'w') as f:
                    json.dump(robustness, f, indent=2)
                print(f"Repeated-CV robustness saved to {self.results_dir / 'robustness_cv.json'}")
            except Exception as e:
                print(f"[robustness] skipped: {e}")

        # (2) Hard-vs-soft routing evaluation on the held-out 'all' test split
        if val_cfg.get('routing_eval', True):
            try:
                from src.models.validation_extras import routing_evaluation
                clf_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                        'plots', 'inverse_supervised_hardsoft_clustering_pipeline.joblib')
                routing = {}
                for model_name, model_config in self.config['models'].items():
                    if not model_config['enabled']:
                        continue
                    try:
                        def _grab(dtype):
                            node = all_results[model_name][dtype]
                            k = [kk for kk in node if kk.endswith(scaler0)][0]
                            return node[k]['model'], node[k]['scaler']
                        ds_name, ds_all = next(iter(datasets['all'].items()))
                        routing[model_name] = routing_evaluation(
                            ds_all, {'all': _grab('all'), 'soft': _grab('cluster0'), 'hard': _grab('cluster1')},
                            clf_path, _apply_log_for(ds_name), self.config['preprocessing']['input_columns'],
                            output_columns=self.config['preprocessing']['output_columns'])
                        r = routing[model_name]
                        key = 'r2' if 'r2' in r['single_all_model'] else 'r2_log'
                        print(f"[routing] {model_name}: single={r['single_all_model'][key]:.4f} "
                              f"hard={r['hard_routing'][key]:.4f} soft={r['soft_routing'][key]:.4f} "
                              f"(clf acc {r['classifier']['accuracy_pct']}%)")
                    except Exception as e:
                        print(f"[routing] {model_name} failed: {e}")
                        routing[model_name] = {'error': str(e)}
                with open(self.results_dir / 'routing_eval.json', 'w') as f:
                    json.dump(routing, f, indent=2)
                print(f"Routing evaluation saved to {self.results_dir / 'routing_eval.json'}")
            except Exception as e:
                print(f"[routing] skipped: {e}")

        # Save overall results
        results_file = self.results_dir / 'overall_results.json'
        
        # Convert results to a serializable format
        serializable_results = {}
        for model_name, model_data in all_results.items():
            serializable_results[model_name] = {}
            for dataset_type, dataset_results in model_data.items():
                serializable_results[model_name][dataset_type] = {}
                for result_key, result_data in dataset_results.items():
                    result_dict = {'metrics': result_data.get('metrics', {})}  
                    
                    # Only add best_params if they exist
                    if 'best_params' in result_data:
                        result_dict['best_params'] = result_data['best_params']
                    
                    serializable_results[model_name][dataset_type][result_key] = result_dict
        
        with open(results_file, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"\nResults saved to {results_file}")
        print("Pipeline execution completed.")


def main(argv=None):
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Train and evaluate ML models.')
    parser.add_argument(
        '--config',
        type=str,
        default='config/ml_config_test.yaml',
        help='Path to the configuration file'
    )
    
    args = parser.parse_args(args=argv)
    pipeline = MLPipeline(args.config)
    pipeline.run()

if __name__ == "__main__":
    main()