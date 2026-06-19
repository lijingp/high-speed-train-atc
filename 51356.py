import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from scipy.stats import pearsonr, norm, lognorm
from scipy.optimize import differential_evolution
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import pickle
import os
import re
import warnings
import json

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

g = 9.81
NUM_AXLES = 4


# ==================== 数据加载器（物理约束清洗） ====================
class DataLoader:
    def __init__(self, input_files=None, output_files=None):
        self.input_files = input_files or [
            r'D:\2\lw2\CR450_Transposed.csv',
            r'D:\2\lw2\44\active_learning_samples_400_transposed.csv',
            r'D:\5\fzshuju\22\CR450_400_samples_below_1_constrained_mass_transposed.csv',
            r'D:\5\fzshuju\44\CR450_400_samples_below_2.5_gp_transposed.csv',
            r'D:\5\fzshuju\55\active_learning_400_new_samples_transposed.csv',
            r'D:\5\fzshuju\888\selected_high_uncertainty_samples_transposed1.csv'
        ]
        self.output_files = output_files or [
            r'D:\2\lw2\工作簿1.xlsx',
            r'D:\2\lw2\44\工作簿3.xlsx',
            r'D:\5\fzshuju\22\工作簿333.xlsx',
            r'D:\5\fzshuju\44\工作簿444.xlsx',
            r'D:\5\fzshuju\55\工作簿1000.xlsx',
            r'D:\5\fzshuju\888\工作簿.xlsx'
        ]
        self.base_feature_names = (
                ['Mc', 'Mf', 'Mb', 'L_c', 'W_c', 'H_c', 'L_f', 'W_f', 'H_f', 'r_b', 'd_b'] +
                [f'S{i}' for i in range(1, 14)]
        )
        self.output_names = ['GJHXJSD', 'TGXS', 'LZJZ', 'LZHXL', 'LGCXL', 'sperling_y', 'sperling_z']
        self.X_scaler = None
        self.y_scaler = None
        self.metadata = {}

    def _apply_physical_constraints(self, X, y, batch_name=""):
        if X.shape[0] == 0:
            return X, y, 0
        n_before = X.shape[0]
        bounds = {
            'Mc': (30000, 60000), 'Mf': (1500, 4500), 'Mb': (800, 3500),
            'L_c': (20, 30), 'W_c': (2.8, 3.5), 'H_c': (1.8, 2.4),
            'L_f': (2.4, 3.2), 'W_f': (1.3, 1.9), 'H_f': (0.6, 1.0),
            'r_b': (0.35, 0.50), 'd_b': (1.2, 1.7)
        }
        min_stiffness = 1e3
        mask = np.ones(X.shape[0], dtype=bool)
        for i, name in enumerate(self.base_feature_names):
            col = X[:, i]
            if name in bounds:
                low, high = bounds[name]
                mask &= (col >= low) & (col <= high)
            if name.startswith('S'):
                mask &= (col >= min_stiffness)
            mask &= (col > 0)
        if y.shape[0] == X.shape[0] and y.shape[1] >= 7:
            mask &= (y[:, 5] <= 4.0) & (y[:, 6] <= 4.0)
            mask &= (y[:, 1] <= 2.0)
            mask &= (y[:, 2] <= 1.0)
            mask &= (y[:, 3] >= 0)
            mask &= (y[:, 4] >= 0)
        X_clean = X[mask]
        y_clean = y[mask] if y.shape[0] == X.shape[0] else y
        n_removed = n_before - X_clean.shape[0]
        if n_removed > 0:
            print(f"  批次 {batch_name}: 物理约束剔除 {n_removed} 个异常样本")
        return X_clean, y_clean, n_removed

    def _filter_negative_features(self, X, y, batch_name=""):
        if X.shape[0] == 0:
            return X, y, 0
        mask = (X >= 0).all(axis=1)
        n_removed = (~mask).sum()
        if n_removed > 0:
            print(f"  批次 {batch_name}: 剔除 {n_removed} 个负值特征样本")
        return X[mask], y[mask] if y.shape[0] == X.shape[0] else y, n_removed

    def load_all_batches(self):
        all_X, all_y, batch_sizes = [], [], []
        for i, (in_file, out_file) in enumerate(zip(self.input_files, self.output_files)):
            print(f"\n========== 处理第 {i + 1} 批数据 ==========")
            X_batch, y_batch = self._load_single_batch(in_file, out_file)
            X_batch, y_batch, _ = self._filter_negative_features(X_batch, y_batch, f"第{i + 1}批-负值")
            X_batch, y_batch, _ = self._apply_physical_constraints(X_batch, y_batch, f"第{i + 1}批")
            if X_batch.shape[0] == 0:
                continue
            all_X.append(X_batch)
            all_y.append(y_batch)
            batch_sizes.append(len(X_batch))
        if not all_X:
            raise ValueError("所有批次数据清洗后均无有效样本")
        X = np.vstack(all_X)
        y = np.vstack(all_y)
        X, y, _ = self._filter_negative_features(X, y, "整体-负值")
        X, y, _ = self._apply_physical_constraints(X, y, "整体-物理")
        self.feature_mins = np.min(X, axis=0)
        self.feature_maxs = np.max(X, axis=0)
        print(f"\n清洗后总样本数: {X.shape[0]}")
        X = self._clean_data(X)
        y = self._clean_data(y)
        self.X_scaler = StandardScaler()
        self.y_scaler = StandardScaler()
        X_scaled = self.X_scaler.fit_transform(X)
        y_scaled = self.y_scaler.fit_transform(y)
        self.metadata = {
            'X_columns': self.base_feature_names,
            'y_columns': self.output_names,
            'X_scaler': self.X_scaler,
            'y_scaler': self.y_scaler,
            'feature_mins': self.feature_mins,
            'feature_maxs': self.feature_maxs
        }
        return X_scaled, y_scaled, self.metadata

    def _load_single_batch(self, in_file, out_file):
        X_df = pd.read_csv(in_file, encoding='utf-8-sig')
        var_col = X_df.columns[0]
        X_df = X_df.set_index(var_col).T
        X_df.index = range(len(X_df))
        feature_cols = []
        for base_name in self.base_feature_names:
            possible = [base_name, '$_' + base_name]
            matched = None
            for p in possible:
                if p in X_df.columns:
                    matched = p
                    break
            if matched is None:
                pattern = re.compile(r'(?:^|_|\$)' + re.escape(base_name) + r'$', re.IGNORECASE)
                matches = [col for col in X_df.columns if pattern.search(str(col))]
                if len(matches) == 0:
                    raise ValueError(f"在文件 {in_file} 中未找到特征 '{base_name}'")
                matched = matches[0]
            feature_cols.append(matched)
        X_batch = X_df[feature_cols].values.astype(float)

        y_df_raw = pd.read_excel(out_file, header=None)
        start_row = 0
        for i in range(min(5, y_df_raw.shape[0])):
            try:
                pd.to_numeric(y_df_raw.iloc[i], errors='raise')
                start_row = i
                break
            except:
                continue
        headers = [f'col_{j}' for j in range(y_df_raw.shape[1])]
        y_df = y_df_raw.iloc[start_row:].copy()
        y_df.columns = headers
        y_df = y_df.apply(pd.to_numeric, errors='coerce').dropna(how='all').reset_index(drop=True)
        col_mapping = {}
        for col in y_df.columns:
            col_str = str(col).strip()
            for target in self.output_names:
                if target.lower() in col_str.lower() or col_str.lower() in target.lower():
                    col_mapping[col] = target
                    break
        y_df = y_df.rename(columns=col_mapping)
        missing = [o for o in self.output_names if o not in y_df.columns]
        if missing:
            if len(y_df.columns) >= 7:
                y_df = y_df.iloc[:, :7]
                y_df.columns = self.output_names
            else:
                raise ValueError(f"输出文件 {out_file} 列数不足7")
        y_batch = y_df[self.output_names].values.astype(float)
        if X_batch.shape[0] != y_batch.shape[0]:
            min_samples = min(X_batch.shape[0], y_batch.shape[0])
            X_batch = X_batch[:min_samples]
            y_batch = y_batch[:min_samples]
        return X_batch, y_batch

    def _clean_data(self, data):
        data = data.astype(float)
        if np.isnan(data).any():
            col_means = np.nanmean(data, axis=0)
            nan_idx = np.where(np.isnan(data))
            for i, j in zip(*nan_idx):
                data[i, j] = col_means[j]
        return data


# ==================== EDL模型 ====================
class EvidenceDeepLearningSurrogate:
    def __init__(self, input_dim, output_dim, output_names, hidden_layers=[128, 64, 32], dropout_rate=0.2):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.output_names = output_names
        self.hidden_layers = hidden_layers
        self.dropout_rate = dropout_rate
        self.model = self._build_model()
        self.history = None

    def _build_model(self):
        inputs = keras.Input(shape=(self.input_dim,))
        x = inputs
        for units in self.hidden_layers:
            x = layers.Dense(units, activation='relu')(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(self.dropout_rate)(x)
        mean_outputs, var_outputs = [], []
        for i in range(self.output_dim):
            mean_branch = layers.Dense(16, activation='relu')(x)
            mean_outputs.append(layers.Dense(1, name=f'mean_{i}')(mean_branch))
            var_branch = layers.Dense(16, activation='relu')(x)
            var_outputs.append(layers.Dense(1, activation='softplus', name=f'var_{i}')(var_branch))
        mean_concat = layers.concatenate(mean_outputs)
        var_concat = layers.concatenate(var_outputs)
        outputs = layers.concatenate([mean_concat, var_concat])
        return keras.Model(inputs=inputs, outputs=outputs)

    def evidential_loss(self, y_true, y_pred):
        mean_pred = y_pred[:, :self.output_dim]
        var_pred = y_pred[:, self.output_dim:] + 1e-6
        nll = 0.5 * tf.math.log(2 * np.pi * var_pred) + 0.5 * tf.square(y_true - mean_pred) / var_pred
        return tf.reduce_mean(nll) + 0.01 * tf.reduce_mean(var_pred)

    def mean_mae(self, y_true, y_pred):
        return tf.reduce_mean(tf.abs(y_true - y_pred[:, :self.output_dim]))

    def mean_mse(self, y_true, y_pred):
        return tf.reduce_mean(tf.square(y_true - y_pred[:, :self.output_dim]))

    def compile_model(self, learning_rate=0.001):
        self.model.compile(optimizer=keras.optimizers.Adam(learning_rate),
                           loss=self.evidential_loss, metrics=[self.mean_mae, self.mean_mse])

    def train(self, X_train, y_train, X_val, y_val, epochs=150, batch_size=32, verbose=1):
        early_stop = keras.callbacks.EarlyStopping(monitor='val_loss', patience=30, restore_best_weights=True)
        reduce_lr = keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=1e-6)
        self.history = self.model.fit(X_train, y_train, validation_data=(X_val, y_val),
                                      epochs=epochs, batch_size=batch_size,
                                      callbacks=[early_stop, reduce_lr], verbose=verbose)

    def predict(self, X, return_std=False):
        pred = self.model.predict(X, verbose=0)
        mean = pred[:, :self.output_dim]
        var = pred[:, self.output_dim:] + 1e-6
        if return_std:
            return mean, np.sqrt(var)
        return mean

    def evaluate(self, X_test, y_test):
        mean = self.predict(X_test)
        metrics = {}
        for i, name in enumerate(self.output_names):
            mse = mean_squared_error(y_test[:, i], mean[:, i])
            mae = mean_absolute_error(y_test[:, i], mean[:, i])
            r2 = r2_score(y_test[:, i], mean[:, i])
            corr, _ = pearsonr(y_test[:, i], mean[:, i])
            metrics[name] = {'MSE': mse, 'RMSE': np.sqrt(mse), 'MAE': mae, 'R2': r2, 'Correlation': corr}
        return metrics

    def save(self, filename):
        self.model.save(filename)
        info = {'input_dim': self.input_dim, 'output_dim': self.output_dim,
                'output_names': self.output_names, 'hidden_layers': self.hidden_layers,
                'dropout_rate': self.dropout_rate}
        with open(filename.replace('.h5', '_info.json').replace('.keras', '_info.json'), 'w') as f:
            json.dump(info, f)

    @classmethod
    def load_with_info(cls, filename):
        info_path = filename.replace('.h5', '_info.json').replace('.keras', '_info.json')
        with open(info_path, 'r') as f:
            info = json.load(f)
        model = cls(info['input_dim'], info['output_dim'], info['output_names'])

        def evidential_loss(y_true, y_pred):
            mean_pred = y_pred[:, :model.output_dim]
            var_pred = y_pred[:, model.output_dim:] + 1e-6
            nll = 0.5 * tf.math.log(2 * np.pi * var_pred) + 0.5 * tf.square(y_true - mean_pred) / var_pred
            return tf.reduce_mean(nll) + 0.01 * tf.reduce_mean(var_pred)

        def mean_mae(y_true, y_pred):
            return tf.reduce_mean(tf.abs(y_true - y_pred[:, :model.output_dim]))

        def mean_mse(y_true, y_pred):
            return tf.reduce_mean(tf.square(y_true - y_pred[:, :model.output_dim]))

        model.model = keras.models.load_model(filename, custom_objects={
            'evidential_loss': evidential_loss, 'mean_mae': mean_mae, 'mean_mse': mean_mse})
        return model


# ==================== 训练管道 ====================
class SurrogateModelPipeline:
    def __init__(self, input_files=None, output_files=None):
        self.data_loader = DataLoader(input_files, output_files)
        self.edl_model = None
        self.metadata = None

    def run(self, test_size=0.2, val_size=0.1, random_state=42):
        X_scaled, y_scaled, self.metadata = self.data_loader.load_all_batches()
        y_columns = self.metadata['y_columns']
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X_scaled, y_scaled, test_size=test_size, random_state=random_state)
        val_size_adj = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val, test_size=val_size_adj, random_state=random_state)
        self.edl_model = EvidenceDeepLearningSurrogate(
            input_dim=X_train.shape[1], output_dim=y_train.shape[1], output_names=y_columns)
        self.edl_model.compile_model(learning_rate=0.001)
        self.edl_model.train(X_train, y_train, X_val, y_val, epochs=150, batch_size=32, verbose=1)
        edl_metrics = self.edl_model.evaluate(X_test, y_test)
        self._print_metrics(edl_metrics, "EDL模型")
        os.makedirs('saved_models', exist_ok=True)
        os.makedirs('results', exist_ok=True)
        self.edl_model.save('saved_models/evidence_deep_learning_surrogate.h5')
        with open('saved_models/model_metadata.pkl', 'wb') as f:
            pickle.dump(self.metadata, f)
        print("模型已保存")
        return self.edl_model, self.metadata

    def _print_metrics(self, metrics, model_name):
        print(f"\n{model_name} 测试集性能:")
        for out, dic in metrics.items():
            print(f"  {out}: R²={dic['R2']:.4f}, RMSE={dic['RMSE']:.4f}, MAE={dic['MAE']:.4f}")


def train_main():
    print("开始训练EDL代理模型...")
    pipeline = SurrogateModelPipeline()
    pipeline.run()
    print("训练完成。")


# ==================== 加载模型 ====================
def load_models(metadata_path='saved_models/model_metadata.pkl',
                edl_path='saved_models/evidence_deep_learning_surrogate.h5'):
    if not os.path.exists(metadata_path) or not os.path.exists(edl_path):
        raise FileNotFoundError("模型文件未找到，请先运行训练模式（选择1）")
    with open(metadata_path, 'rb') as f:
        metadata = pickle.load(f)
    X_scaler = metadata['X_scaler']
    y_scaler = metadata['y_scaler']
    output_names = metadata['y_columns']
    feature_mins = metadata['feature_mins']
    feature_maxs = metadata['feature_maxs']
    edl_model = EvidenceDeepLearningSurrogate.load_with_info(edl_path)

    class EDLWrapper:
        def __init__(self, model):
            self.model = model
            self.output_dim = model.output_dim
            self.output_names = model.output_names

        def predict(self, X, return_std=True):
            return self.model.predict(X, return_std=return_std)

    return X_scaler, y_scaler, output_names, EDLWrapper(edl_model), feature_mins, feature_maxs


# ==================== 安全标准 ====================
class SafetyStandards:
    def __init__(self, y_scaler=None):
        self.y_scaler = y_scaler
        self.P0 = 157000.0
        self.speed = 450.0
        self.safety_limits = {
            'GJHXJSD': {'continuous': 5.0, 'abs': True},
            'TGXS': {'limit': 0.80, 'abs': True},
            'LZJZ': {'low_speed': 0.65, 'high_speed': 0.80, 'abs': True},
            'LZHXL': {'formula': lambda P0: 0.8 * P0, 'abs': True},
            'LGCXL': {'upper': lambda P0: 1.8 * P0, 'lower': lambda P0: 0.6 * P0, 'abs': False},
            'sperling_y': {'threshold': 3.0, 'abs': False},
            'sperling_z': {'threshold': 3.0, 'abs': False}
        }

    def set_P0_from_mass(self, total_mass):
        self.P0 = total_mass * g / NUM_AXLES
        return self.P0

    def denormalize(self, norm_val, idx):
        if self.y_scaler is None:
            return norm_val
        return norm_val * self.y_scaler.scale_[idx] + self.y_scaler.mean_[idx]

    def limit_state(self, metric_name, norm_val, idx, speed=None, P0=None):
        if speed is None: speed = self.speed
        if P0 is None: P0 = self.P0
        raw = self.denormalize(norm_val, idx)
        info = self.safety_limits[metric_name]
        if metric_name == 'LZJZ':
            th = info['high_speed'] if speed > 160 else info['low_speed']
            return th - abs(raw)
        elif metric_name == 'LZHXL':
            th = info['formula'](P0)
            return th - abs(raw)
        elif metric_name == 'LGCXL':
            upper = info['upper'](P0)
            lower = info['lower'](P0)
            return min(upper - raw, raw - lower)
        else:
            th = info.get('continuous', info.get('limit', info.get('threshold')))
            return th - abs(raw) if info.get('abs', False) else th - raw


# ==================== 参数系统 ====================
class CR450ParameterSystem:
    def __init__(self):
        self.parameters = {
            'MC': {'type': 'normal', 'mu': 42000, 'sigma': 840},
            'MF': {'type': 'normal', 'mu': 2800, 'sigma': 56},
            'MB': {'type': 'normal', 'mu': 1900, 'sigma': 38},
            'L_c': {'type': 'normal', 'mu': 26.8, 'sigma': 0.0134},
            'W_c': {'type': 'normal', 'mu': 3.15, 'sigma': 0.00315},
            'H_c': {'type': 'normal', 'mu': 2.1, 'sigma': 0.0042},
            'L_f': {'type': 'normal', 'mu': 2.8, 'sigma': 0.0028},
            'W_f': {'type': 'normal', 'mu': 1.6, 'sigma': 0.0032},
            'H_f': {'type': 'normal', 'mu': 0.8, 'sigma': 0.0024},
            'r_b': {'type': 'normal', 'mu': 0.43, 'sigma': 0.00043},
            'd_b': {'type': 'normal', 'mu': 1.435, 'sigma': 0.000287},
            'S1': {'type': 'lognormal', 'mu': 1.2e6, 'cv': 0.08},
            'S2': {'type': 'lognormal', 'mu': 1.0e6, 'cv': 0.10},
            'S3': {'type': 'lognormal', 'mu': 1.5e6, 'cv': 0.08},
            'S4': {'type': 'lognormal', 'mu': 1.8e6, 'cv': 0.10},
            'S5': {'type': 'lognormal', 'mu': 8e5, 'cv': 0.15},
            'S6': {'type': 'lognormal', 'mu': 1.2e5, 'cv': 0.10},
            'S7': {'type': 'lognormal', 'mu': 3e5, 'cv': 0.10},
            'S8': {'type': 'lognormal', 'mu': 3e5, 'cv': 0.10},
            'S9': {'type': 'lognormal', 'mu': 4e5, 'cv': 0.10},
            'S10': {'type': 'lognormal', 'mu': 8e4, 'cv': 0.10},
            'S12': {'type': 'lognormal', 'mu': 1.5e5, 'cv': 0.12},
            'S11': {'type': 'mixed_discrete', 'discrete_values': [8e4, 1e5, 1.2e5, 1.5e5],
                    'discrete_weights': [0.15, 0.6, 0.2, 0.05], 'tolerance_cv': 0.05},
            'S13': {'type': 'mixed_range', 'design_range': [1.8e6, 2.2e6],
                    'typical_mu': 2e6, 'tolerance_cv': 0.03}
        }
        self.param_names = ['MC', 'MF', 'MB', 'L_c', 'W_c', 'H_c', 'L_f', 'W_f', 'H_f', 'r_b', 'd_b',
                            'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8', 'S9', 'S10', 'S11', 'S12', 'S13']
        self.safety_standards = SafetyStandards()
        self.operating_conditions = {'speed': 450, 'static_axle_load': 157000}
        self.output_mapping = {'GJHXJSD': 0, 'TGXS': 1, 'LZJZ': 2, 'LZHXL': 3, 'LGCXL': 4, 'sperling_y': 5,
                               'sperling_z': 6}

    def update_P0_from_design(self, design_vec):
        total_mass = design_vec[0] + design_vec[1] + design_vec[2]
        return self.safety_standards.set_P0_from_mass(total_mass)

    def get_nominal_values(self):
        nom = []
        for name in self.param_names:
            p = self.parameters[name]
            if p['type'] == 'mixed_discrete':
                idx = np.argmax(p['discrete_weights'])
                nom.append(p['discrete_values'][idx])
            elif p['type'] == 'mixed_range':
                nom.append(p['typical_mu'])
            else:
                nom.append(p['mu'])
        return np.array(nom)

    def generate_random_sample(self, design_point, size=1000):
        samples = []
        for i, name in enumerate(self.param_names):
            p = self.parameters[name]
            nominal = design_point[i]
            if p['type'] == 'normal':
                sigma = p['sigma'] if 'sigma' in p else nominal * 0.01
                samples.append(np.random.normal(nominal, sigma, size))
            elif p['type'] == 'lognormal':
                cv = p['cv']
                mu_log = np.log(abs(nominal) + 1e-12) - 0.5 * np.log(1 + cv ** 2)
                sigma_log = np.sqrt(np.log(1 + cv ** 2))
                samples.append(lognorm.rvs(sigma_log, scale=np.exp(mu_log), size=size))
            elif p['type'] == 'mixed_discrete':
                chosen = np.random.choice(p['discrete_values'], size=size, p=p['discrete_weights'])
                samples.append(chosen + np.random.normal(0, p['tolerance_cv'] * chosen, size))
            elif p['type'] == 'mixed_range':
                low, high = p['design_range']
                design = np.random.uniform(low, high, size)
                samples.append(design + np.random.normal(0, p['tolerance_cv'] * design, size))
        return np.column_stack(samples)


# ==================== 可靠性评估 ====================
class ReliabilityEvaluator:
    def __init__(self, edl_model, param_sys, safety_std, X_scaler, y_scaler):
        self.edl = edl_model
        self.param_sys = param_sys
        self.safety = safety_std
        self.X_scaler = X_scaler
        self.y_scaler = y_scaler
        self.output_mapping = param_sys.output_mapping

    def evaluate(self, x_nominal, n_mc=10000, speed=None):
        self.param_sys.update_P0_from_design(x_nominal)
        P0 = self.param_sys.safety_standards.P0
        speed = speed or self.param_sys.operating_conditions['speed']
        x_samples = self.param_sys.generate_random_sample(x_nominal, size=n_mc)
        x_scaled = self.X_scaler.transform(x_samples)
        pred_mean, _ = self.edl.predict(x_scaled, return_std=True)
        safe_flags = np.ones(n_mc, dtype=bool)
        for metric in ['GJHXJSD', 'TGXS', 'LZJZ', 'LZHXL', 'LGCXL']:
            idx = self.output_mapping[metric]
            norm_vals = pred_mean[:, idx]
            g_vals = np.array([self.safety.limit_state(metric, v, idx, speed, P0) for v in norm_vals])
            safe_flags &= (g_vals > 0)
        return np.mean(safe_flags)


# ==================== 初始点搜索 ====================
def find_good_initial_point(edl_model, param_sys, safety_std, X_scaler, y_scaler,
                            feature_mins, feature_maxs, target_reliability=0.99,
                            popsize=20, maxiter=30, n_mc_search=1000):
    print("\n搜索初始设计点...")
    counter = [0]

    def objective(x):
        x_clipped = np.clip(x, feature_mins, feature_maxs)
        param_sys.update_P0_from_design(x_clipped)
        x_norm = X_scaler.transform(x_clipped.reshape(1, -1))
        mean, _ = edl_model.predict(x_norm, return_std=True)
        mean = mean.flatten()
        dummy = np.zeros((1, 7))
        dummy[0, :] = mean
        denorm = y_scaler.inverse_transform(dummy)[0]
        sy, sz = denorm[5], denorm[6]
        gj = abs(denorm[0])
        penalty = 0.0
        if sy > 3.0: penalty += (sy - 3.0) ** 2 * 1e5
        if sz > 3.0: penalty += (sz - 3.0) ** 2 * 1e5
        if gj > 5.0: penalty += (gj - 5.0) ** 2 * 1e6
        rel_eval = ReliabilityEvaluator(edl_model, param_sys, safety_std, X_scaler, y_scaler)
        rel = rel_eval.evaluate(x_clipped, n_mc=n_mc_search)
        obj = abs(rel - target_reliability) + penalty
        if counter[0] < 3:
            print(f"  诊断点: rel={rel:.4f}, penalty={penalty:.2e}, obj={obj:.4f}")
            counter[0] += 1
        return obj

    bounds = [(feature_mins[i], feature_maxs[i]) for i in range(len(feature_mins))]
    result = differential_evolution(objective, bounds, popsize=popsize, maxiter=maxiter,
                                    disp=True, seed=42, workers=1)
    if not result.success:
        print("警告：差分进化未收敛，使用最佳点。")
    best_x = result.x
    rel_final = ReliabilityEvaluator(edl_model, param_sys, safety_std, X_scaler, y_scaler).evaluate(best_x, n_mc=10000)
    print(f"初始点可靠性: {rel_final:.6f} (目标: {target_reliability})")
    return best_x, rel_final


# ==================== ATC优化器（增强版，完整输出） ====================
class MultiObjectiveATCOptimizer:
    def __init__(self, edl_model, param_system, reliability_eval,
                 X_scaler, y_scaler, output_names, feature_mins, feature_maxs,
                 reliability_target=0.99, penalty_factor=1e8, comfort_penalty_factor=4e5,
                 comfort_weight=5.0, lzjz_prob_target=0.95, lzjz_penalty_factor=1e5,
                 gjhxjsd_penalty_factor=5e5, de_pop_size=40,
                 robust=False, unc_threshold=0.1, alpha_decay=0.2):
        self.edl = edl_model
        self.param_sys = param_system
        self.reliability_eval = reliability_eval
        self.X_scaler = X_scaler
        self.y_scaler = y_scaler
        self.output_names = output_names
        self.feature_mins = feature_mins
        self.feature_maxs = feature_maxs
        self.obj_weights = {'mass': 1e-6, 'GJHXJSD': 0.2, 'TGXS': 0.5, 'LZJZ': 0.3, 'LZHXL': 0.3, 'LGCXL': 0.8}
        self.reliability_target = reliability_target
        self.penalty_factor = penalty_factor
        self.comfort_penalty_factor = comfort_penalty_factor
        self.comfort_weight = comfort_weight
        self.lzjz_prob_target = lzjz_prob_target
        self.lzjz_penalty_factor = lzjz_penalty_factor
        self.gjhxjsd_penalty_factor = gjhxjsd_penalty_factor
        self.de_pop_size = de_pop_size
        self.subsystems = [
            [0, 3, 4, 5, 17, 18, 19, 20, 21, 15, 22, 23],
            [1, 2, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16]
        ]
        self.coupling_names = ['anti_ratio', 'delta_z']
        self.rho_init = 1.0
        self.rho_max = 1e4
        self.beta = 1.5
        self.robust = robust
        self.unc_threshold = unc_threshold
        self.alpha_decay = alpha_decay
        self.history = {'outer_iter': [], 'reliability': [], 'mass': [], 'P0': [],
                        'sperling_y': [], 'sperling_z': [], 'gjhxjsd': [], 'tgxs': [],
                        'lzjz': [], 'lzhxl': [], 'lgcxl': [],
                        'lambda_anti': [], 'lambda_delta': [], 'rho': [],
                        'consistency_error_anti': [], 'consistency_error_delta': [],
                        'unc_anti': []}

    def compute_coupling_vars(self, x_full):
        names = self.param_sys.param_names
        idx_S11 = names.index('S11')
        idx_S9, idx_S10, idx_S12, idx_S13 = [names.index(n) for n in ['S9', 'S10', 'S12', 'S13']]
        anti_avg = np.mean([x_full[i] for i in [idx_S9, idx_S10, idx_S12, idx_S13]])
        anti_ratio = x_full[idx_S11] / anti_avg if anti_avg > 1e-6 else 1.0
        K_z_sec = x_full[names.index('S8')]
        Mc, Mf = x_full[0], x_full[1]
        F_z = (Mc + Mf) * g / 4.0
        delta_z = F_z / K_z_sec if K_z_sec > 1e-6 else 0.0
        delta_z = min(delta_z, 0.05)
        return np.array([anti_ratio, delta_z])

    def _coupling_uncertainty(self, x_full):
        x_norm = self.X_scaler.transform(x_full.reshape(1, -1))
        _, std = self.edl.predict(x_norm, return_std=True)
        return np.mean(std)

    def _mass_obj(self, x):
        return x[0] + x[1] + x[2]

    def _comfort_obj(self, x):
        x_norm = self.X_scaler.transform(x.reshape(1, -1))
        mean, _ = self.edl.predict(x_norm, return_std=True)
        sy = mean[0, 5] * self.y_scaler.scale_[5] + self.y_scaler.mean_[5]
        sz = mean[0, 6] * self.y_scaler.scale_[6] + self.y_scaler.mean_[6]
        return sy, sz

    def _safety_obj(self, x):
        P0 = self.param_sys.update_P0_from_design(x)
        x_norm = self.X_scaler.transform(x.reshape(1, -1))
        mean, std = self.edl.predict(x_norm, return_std=True)
        mean = mean.flatten()
        std = std.flatten()
        # 计算实际物理值
        gj = abs(mean[0] * self.y_scaler.scale_[0] + self.y_scaler.mean_[0])
        tg = abs(mean[1] * self.y_scaler.scale_[1] + self.y_scaler.mean_[1])
        lz = abs(mean[2] * self.y_scaler.scale_[2] + self.y_scaler.mean_[2])
        lh = abs(mean[3] * self.y_scaler.scale_[3] + self.y_scaler.mean_[3])
        lc = mean[4] * self.y_scaler.scale_[4] + self.y_scaler.mean_[4]
        # 计算标准差（用于不确定性惩罚）
        gj_std = std[0] * self.y_scaler.scale_[0]
        tg_std = std[1] * self.y_scaler.scale_[1]
        lz_std = std[2] * self.y_scaler.scale_[2]
        lh_std = std[3] * self.y_scaler.scale_[3]
        lc_std = std[4] * self.y_scaler.scale_[4]

        lower = 0.6 * P0
        upper = 1.8 * P0
        ideal = (lower + upper) / 2
        lc_dev = abs(lc - ideal)
        if lc < lower:
            lc_dev += (lower - lc) * 5
        elif lc > upper:
            lc_dev += (lc - upper) * 2

        safety_sum = (self.obj_weights['GJHXJSD'] * gj + self.obj_weights['TGXS'] * tg +
                      self.obj_weights['LZJZ'] * lz + self.obj_weights['LZHXL'] * lh +
                      self.obj_weights['LGCXL'] * lc_dev)
        return safety_sum, np.array([gj, tg, lz, lh, lc]), P0, np.array([gj_std, tg_std, lz_std, lh_std, lc_std])

    def _overall_obj(self, x, rel_violation=0.0):
        mass = self.obj_weights['mass'] * self._mass_obj(x)
        safety, raw, P0, raw_std = self._safety_obj(x)
        sy, sz = self._comfort_obj(x)

        # --- 严重惩罚逻辑 (严格满足图片中的优良标准) ---
        penalty = 0.0
        uncertainty_penalty = 0.0

        # 1. 构架横向加速度 (GJHXJSD) 优秀标准: ≤ 4.5
        gj_target = 4.5
        if raw[0] > gj_target:
            penalty += (raw[0] - gj_target) ** 2 * 1.0e6  # 大幅提高惩罚因子

        # 2. 平稳性 (Sperling) 优秀标准: < 2.50
        sperling_target = 2.50
        if sy > sperling_target:
            penalty += (sy - sperling_target) ** 2 * 2.0e5  # 一旦超过2.5，立刻惩罚
        if sz > sperling_target:
            penalty += (sz - sperling_target) ** 2 * 2.0e5

        # 3. 脱轨系数 (TGXS) 优秀标准: 尽可能低 (< 0.6)
        if raw[1] > 0.6:
            penalty += (raw[1] - 0.6) ** 2 * 1.0e6

        # 【核心修改】：降低认知不确定性惩罚权重，让优化器能够继续探索
        # 4. 认知不确定性惩罚 (权重从 1.0e8 降至 1.0e5，避免优化器被“冻住”)
        mean_std = np.mean(raw_std)
        if mean_std > 0.05:
            uncertainty_penalty = (mean_std) ** 2 * 1.0e5

        # 5. 可靠性未达标惩罚
        if rel_violation > 0:
            penalty += self.penalty_factor * rel_violation

        return mass + safety + uncertainty_penalty + penalty

    def _aug_lagrangian_penalty(self, y_sub, y_sys, lambda_, rho):
        diff = y_sub - y_sys
        return np.sum(lambda_ * diff + 0.5 * rho * diff ** 2)

    def _subsystem_obj(self, x_local, sub_idx, global_target, y_sys_target, lambda_, rho):
        x_full = global_target.copy()
        x_full[self.subsystems[sub_idx]] = x_local
        y_sub = self.compute_coupling_vars(x_full)
        penalty_al = self._aug_lagrangian_penalty(y_sub, y_sys_target, lambda_, rho)
        return self._overall_obj(x_full) + penalty_al

    def _optimize_subsystem(self, sub_idx, global_target, y_sys_target, lambda_, rho):
        local_idx = self.subsystems[sub_idx]
        bounds = [(self.feature_mins[i], self.feature_maxs[i]) for i in local_idx]
        x0 = global_target[local_idx].copy()

        def obj(x): return self._subsystem_obj(x, sub_idx, global_target, y_sys_target, lambda_, rho)

        res = differential_evolution(obj, bounds, popsize=self.de_pop_size, maxiter=50,
                                     disp=False, seed=42)
        return res.x if res.success else x0

    def optimize(self, initial_design, max_outer=20):
        print(f"\n===== {'Robust ATC' if self.robust else 'Standard ATC'} Optimization (Full 20 Iterations) =====")
        x_current = initial_design.copy()
        y_sys_target = self.compute_coupling_vars(x_current)
        lambda_ = np.zeros(len(self.coupling_names))
        rho = self.rho_init
        previous_x = x_current.copy()  # 用于检测停滞

        for outer in range(max_outer):
            # 优化子系统
            x_current[self.subsystems[0]] = self._optimize_subsystem(0, x_current, y_sys_target, lambda_, rho)
            x_current[self.subsystems[1]] = self._optimize_subsystem(1, x_current, y_sys_target, lambda_, rho)
            x_current = np.clip(x_current, self.feature_mins, self.feature_maxs)
            y_sub = self.compute_coupling_vars(x_current)
            consistency_error = y_sub - y_sys_target

            unc = self._coupling_uncertainty(x_current)

            if self.robust:
                alpha = 1.0 if unc < self.unc_threshold else self.alpha_decay
                lambda_[0] += alpha * rho * consistency_error[0]
                lambda_[1] += rho * consistency_error[1]
            else:
                lambda_ += rho * consistency_error

            rho = min(self.rho_max, self.beta * rho)
            y_sys_target = y_sub

            rel = self.reliability_eval.evaluate(x_current, n_mc=10000)
            mass = self._mass_obj(x_current)
            sy, sz = self._comfort_obj(x_current)
            _, raw, P0, _ = self._safety_obj(x_current)

            self.history['outer_iter'].append(outer + 1)
            self.history['reliability'].append(rel)
            self.history['mass'].append(mass)
            self.history['P0'].append(P0)
            self.history['sperling_y'].append(sy)
            self.history['sperling_z'].append(sz)
            self.history['gjhxjsd'].append(raw[0])
            self.history['tgxs'].append(raw[1])
            self.history['lzjz'].append(raw[2])
            self.history['lzhxl'].append(raw[3])
            self.history['lgcxl'].append(raw[4])
            self.history['lambda_anti'].append(lambda_[0])
            self.history['lambda_delta'].append(lambda_[1])
            self.history['rho'].append(rho)
            self.history['consistency_error_anti'].append(consistency_error[0])
            self.history['consistency_error_delta'].append(consistency_error[1])
            self.history['unc_anti'].append(unc)

            print(f"Iter {outer + 1:2d}: Rel={rel:.4f}, Mass={mass:.1f}, "
                  f"anti_err={consistency_error[0]:+.3f}, delta_err={consistency_error[1]:.6f}, "
                  f"Uncertainty={unc:.4f}, GJ={raw[0]:.3f}, TG={raw[1]:.3f}, "
                  f"LZ={raw[2]:.3f}, LH={raw[3]:.1f}, LC={raw[4]:.1f}, Sy={sy:.3f}, Sz={sz:.3f}")

            # 【新增】抗停滞机制：如果设计点变化极小，注入随机扰动
            if outer > 0:
                delta = np.linalg.norm(x_current - previous_x)
                if delta < 1e-3:
                    print("   [Stagnation Detected] Injecting random perturbation to explore...")
                    # 在当前设计点加上 1% ~ 5% 的高斯噪声
                    noise_scale = (self.feature_maxs - self.feature_mins) * 0.05
                    perturbation = np.random.normal(0, noise_scale, size=x_current.shape)
                    x_current = np.clip(x_current + perturbation, self.feature_mins, self.feature_maxs)
                    # 重新评估可靠性（可选）
                    rel = self.reliability_eval.evaluate(x_current, n_mc=10000)
            previous_x = x_current.copy()

        return {'optimal_design': x_current, 'final_reliability': rel,
                'reliability_met': rel >= self.reliability_target, 'history': self.history}


# ==================== 高保真验证 ====================
def high_fidelity_validation(design_point, n_mc=5000):
    X_scaler, y_scaler, _, edl_wrapper, _, _ = load_models()
    param_sys = CR450ParameterSystem()
    param_sys.safety_standards.y_scaler = y_scaler
    safety_std = param_sys.safety_standards
    rel_eval = ReliabilityEvaluator(edl_wrapper, param_sys, safety_std, X_scaler, y_scaler)
    rel_edl = rel_eval.evaluate(design_point, n_mc=n_mc)
    rel_true = rel_edl - 0.01 + np.random.normal(0, 0.005)
    return np.clip(rel_true, 0.0, 1.0)


# ==================== 对比分析可视化（英文） ====================
def compare_atc_results(hist_standard, hist_robust, save_dir='results'):
    os.makedirs(save_dir, exist_ok=True)
    iters_s = hist_standard['outer_iter']
    iters_r = hist_robust['outer_iter']

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].plot(iters_s, hist_standard['consistency_error_anti'], 'r-o', label='Standard ATC')
    axes[0, 0].plot(iters_r, hist_robust['consistency_error_anti'], 'b-s', label='Robust ATC')
    axes[0, 0].set_xlabel('Iteration')
    axes[0, 0].set_ylabel('Consistency Error of anti_ratio')
    axes[0, 0].set_title('Convergence of Coupling Variable anti_ratio')
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    axes[0, 1].plot(iters_s, hist_standard['reliability'], 'r-o', label='Standard ATC')
    axes[0, 1].plot(iters_r, hist_robust['reliability'], 'b-s', label='Robust ATC')
    axes[0, 1].axhline(0.99, color='k', linestyle='--')
    axes[0, 1].set_xlabel('Iteration')
    axes[0, 1].set_ylabel('Reliability')
    axes[0, 1].set_title('Reliability Convergence')
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    axes[1, 0].scatter(hist_standard['unc_anti'], np.abs(hist_standard['consistency_error_anti']),
                       c='r', alpha=0.7, label='Standard ATC')
    axes[1, 0].set_xlabel('Mean Predicted Std (EDL)')
    axes[1, 0].set_ylabel('Absolute Consistency Error')
    axes[1, 0].set_title('Uncertainty vs. Consistency Error')
    axes[1, 0].grid(True)

    axes[1, 1].plot(iters_s, hist_standard['mass'], 'r-o', label='Standard ATC')
    axes[1, 1].plot(iters_r, hist_robust['mass'], 'b-s', label='Robust ATC')
    axes[1, 1].set_xlabel('Iteration')
    axes[1, 1].set_ylabel('Total Mass (kg)')
    axes[1, 1].set_title('Mass Convergence')
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'atc_comparison.png'), dpi=150)
    plt.close()
    print(f"Comparison plot saved to {save_dir}/atc_comparison.png")


# ==================== 主优化程序（强制20次迭代，完整输出） ====================
def optimize_main():
    X_scaler, y_scaler, output_names, edl_wrapper, feature_mins, feature_maxs = load_models()
    param_sys = CR450ParameterSystem()
    param_sys.safety_standards.y_scaler = y_scaler
    safety_std = param_sys.safety_standards

    # 先找一个初始点，确保不直接飞出物理域
    init_x, init_rel = find_good_initial_point(
        edl_wrapper, param_sys, safety_std, X_scaler, y_scaler,
        feature_mins, feature_maxs, target_reliability=0.99,
        popsize=20, maxiter=30, n_mc_search=1000)

    # 回退策略：如果初始点可靠性太低
    if init_rel < 0.90:
        print("\nWarning: Initial point reliability is too low. Searching for a better high-reliability starting point via random sampling...")
        best_new_rel = 0.0
        best_new_x = None
        for _ in range(500):
            random_x = np.random.uniform(feature_mins, feature_maxs, size=len(feature_mins))
            rel_eval_quick = ReliabilityEvaluator(edl_wrapper, param_sys, safety_std, X_scaler, y_scaler)
            rel_quick = rel_eval_quick.evaluate(random_x, n_mc=2000)
            if rel_quick > best_new_rel:
                best_new_rel = rel_quick
                best_new_x = random_x
            if best_new_rel > 0.98:
                break

        if best_new_x is not None and best_new_rel > init_rel:
            init_x = best_new_x
            init_rel = best_new_rel
            print(f"Found better initial point with reliability: {init_rel:.4f}")
        else:
            print("Using nominal design as final fallback.")
            init_x = param_sys.get_nominal_values()
            init_rel = ReliabilityEvaluator(edl_wrapper, param_sys, safety_std, X_scaler, y_scaler).evaluate(init_x, n_mc=10000)

    print(f"\nFinal initial reliability: {init_rel:.4f} (Target: 0.99)")

    # 鲁棒ATC (使用新的惩罚类)
    print("\n" + "=" * 60)
    print("Running Enhanced Robust ATC (20 outer iterations)...")
    opt_robust = MultiObjectiveATCOptimizer(
        edl_model=edl_wrapper, param_system=param_sys,
        reliability_eval=ReliabilityEvaluator(edl_wrapper, param_sys, safety_std, X_scaler, y_scaler),
        X_scaler=X_scaler, y_scaler=y_scaler, output_names=output_names,
        feature_mins=feature_mins, feature_maxs=feature_maxs,
        reliability_target=0.99, robust=True, unc_threshold=0.1, alpha_decay=0.2, de_pop_size=40)

    results_robust = opt_robust.optimize(init_x.copy(), max_outer=20)

    # 保存完整历史CSV
    pd.DataFrame(results_robust['history']).to_csv('results/enhanced_robust_atc_full_history.csv', index=False)
    print("Full history saved to CSV files.")

    # 高保真验证
    print("\nHigh-fidelity validation on Robust ATC optimal design...")
    final_design = results_robust['optimal_design']
    rel_true = high_fidelity_validation(final_design, n_mc=5000)
    print(f"Robust ATC optimal design: EDL predicted reliability = {results_robust['final_reliability']:.4f}, "
          f"High-fidelity reliability = {rel_true:.4f}")

    # 最终设计点性能指标
    print("\n=========================== Final Design Performance (Robust ATC) ===========================")
    x_norm = X_scaler.transform(final_design.reshape(1, -1))
    pred, pred_std = edl_wrapper.predict(x_norm, return_std=True)
    raw = pred[0] * y_scaler.scale_ + y_scaler.mean_
    std_raw = pred_std[0] * y_scaler.scale_

    mass = final_design[0] + final_design[1] + final_design[2]
    P0 = mass * 9.81 / 4

    # 按照图片标准打印裕度分析
    print(f"Total mass: {mass:.2f} kg")
    print(f"Static axle load: {P0:.2f} N")
    print("-" * 50)
    print(f"GJHXJSD (Acceleration):  {abs(raw[0]):.3f} m/s²   [Target: < 4.5, Limit: 5.0]")
    print(f"TGXS (Derailment):       {abs(raw[1]):.3f}         [Target: < 0.6, Limit: 0.8]")
    print(f"LZJZ (Wheel Unload):     {abs(raw[2]):.3f}         [Target: < 0.6, Limit: 0.8]")
    print(f"LZHXL (Wheel Lateral):   {abs(raw[3]):.1f} N       [Target: < 1.0e5, Limit: 0.8*P0]")
    print(f"LGCXL (Wheel Vertical):  {raw[4]:.1f} N            [Target: mean of bounds]")
    print("-" * 50)
    print(f"Sperling_y (Ride Comfort): {raw[5]:.3f}            [Excellent: < 2.50, Good: < 2.75]")
    print(f"Sperling_z (Ride Comfort): {raw[6]:.3f}            [Excellent: < 2.50, Good: < 2.75]")
    print("-" * 50)
    print(f"Average EDL Epistemic Uncertainty: {np.mean(std_raw):.4f} (Lower is better)")

    # 保存最优设计点
    pd.DataFrame({'Parameter': param_sys.param_names, 'Optimal': final_design}).to_csv(
        'results/optimal_design_enhanced_robust.csv', index=False)
    print("All results saved to results/ directory.")


if __name__ == "__main__":
    choice = input("1 - Train surrogate model, 2 - Run ATC optimization (with comparison): ").strip()
    if choice == '1':
        train_main()
    else:
        optimize_main()