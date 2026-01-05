import os
import pickle
import pandas as pd
import numpy as np
from tqdm import tqdm
import wfdb
import ast
from scipy.signal import resample
from sklearn.preprocessing import StandardScaler, MultiLabelBinarizer
from sklearn import preprocessing
from sklearn.utils import shuffle


def apply_scaler(inputs: np.array, scaler: StandardScaler) -> np.array:
    """Apply StandardScaler to input data
    
    Args:
        inputs: Input data array
        scaler: Fitted StandardScaler object
        
    Returns:
        Scaled data array
    """
    temp = []
    for x in inputs:
        x_shape = x.shape
        temp.append(scaler.transform(x.flatten()[:, np.newaxis]).reshape(x_shape))
    temp = np.array(temp)
    return temp


def data_slice(data):
    """Preprocess ECG data to fixed length of 1000 samples and 12 leads
    
    Args:
        data: List of ECG signals with varying lengths
        
    Returns:
        Processed data array with shape (n_samples, 1000, 12)
    """
    data_process = []
    for dat in data:
        if dat.shape[0] < 1000:
            # Pad or resample signals shorter than 1000 samples
            dat = resample(dat, 1000, axis=0)
        elif dat.shape[0] > 1000:
            # Truncate signals longer than 1000 samples
            dat = dat[:1000, :]
        if dat.shape[1] != 12:
            # Keep only first 12 leads if more are available
            dat = dat[:, 0:12]

        data_process.append(dat)
    return np.array(data_process)


def load_raw_data_ptbxl(df, sampling_rate, path):
    """Load raw PTB-XL dataset signals
    
    Args:
        df: DataFrame with file information
        sampling_rate: Target sampling rate (100 or 500 Hz)
        path: Path to dataset directory
        
    Returns:
        Array of ECG signals
    """
    path = os.path.normpath(path)  # Normalize path separators
    if sampling_rate == 100:
        npy_path = os.path.join(path, 'raw100.npy')
        if os.path.exists(npy_path):
            data = np.load(npy_path, allow_pickle=True)
        else:
            data = [wfdb.rdsamp(os.path.join(path, f)) for f in tqdm(df.filename_lr)]
            data = np.array([signal for signal, meta in data], dtype=object)
            pickle.dump(data, open(npy_path, 'wb'), protocol=4)
    elif sampling_rate == 500:
        npy_path = os.path.join(path, 'raw500.npy')
        if os.path.exists(npy_path):
            data = np.load(npy_path, allow_pickle=True)
        else:
            data = [wfdb.rdsamp(os.path.join(path, f)) for f in tqdm(df.filename_hr)]
            data = np.array([signal for signal, meta in data], dtype=object)
            pickle.dump(data, open(npy_path, 'wb'), protocol=4)
    return data


def load_raw_data_cpsc(df, sampling_rate, path):
    """Load raw CPSC dataset signals
    
    Args:
        df: DataFrame with file information
        sampling_rate: Target sampling rate (100 or 500 Hz)
        path: Path to dataset directory
        
    Returns:
        Array of ECG signals
    """
    if sampling_rate == 100:
        npy_path = os.path.join(path, 'raw100.npy')
        if os.path.exists(npy_path):
            data = np.load(npy_path, allow_pickle=True)
        else:
            record_dir = os.path.join(path, 'records100')
            data = [wfdb.rdsamp(os.path.join(record_dir, str(f))) for f in tqdm(df.index)]
            data = np.array([signal for signal, meta in data], dtype=object)
            pickle.dump(data, open(npy_path, 'wb'), protocol=4)
    elif sampling_rate == 500:
        npy_path = os.path.join(path, 'raw500.npy')
        if os.path.exists(npy_path):
            data = np.load(npy_path, allow_pickle=True)
        else:
            record_dir = os.path.join(path, 'records500')
            data = [wfdb.rdsamp(os.path.join(record_dir, str(f))) for f in tqdm(df.index)]
            data = np.array([signal for signal, meta in data], dtype=object)
            pickle.dump(data, open(npy_path, 'wb'), protocol=4)
    return data


def load_raw_data_chapman(df, sampling_rate, path):
    """Load raw Chapman dataset signals
    
    Args:
        df: DataFrame with file information
        sampling_rate: Target sampling rate (100 or 500 Hz)
        path: Path to dataset directory
        
    Returns:
        Array of ECG signals
    """
    if sampling_rate == 100:
        npy_path = os.path.join(path, 'chapman_raw100.npy')
        record_dir = os.path.join(path, 'records100')
    elif sampling_rate == 500:
        npy_path = os.path.join(path, 'chapman_raw500.npy')
        record_dir = os.path.join(path, 'records500')
    else:
        raise ValueError("Invalid sampling rate for Chapman")

    if os.path.exists(npy_path):
        data = np.load(npy_path, allow_pickle=True)
    else:
        data = []
        for ecg_id in tqdm(df.ecg_id, desc=f"Loading Chapman{sampling_rate}"):
            record = wfdb.rdrecord(os.path.join(record_dir, str(ecg_id)))
            data.append(record.p_signal)
        data = np.array(data, dtype=object)
        np.save(npy_path, data, allow_pickle=True)
    return data


def load_dataset(path, sampling_rate):
    """Main function to load and preprocess ECG datasets
    
    Args:
        path: Path to dataset directory
        sampling_rate: Target sampling rate (100 or 500 Hz)
        
    Returns:
        Tuple of (X_train, y_train, X_test, y_test, X_val, y_val)
    """
    parent_dir = os.path.basename(os.path.normpath(path))
    dataset_type = parent_dir.lower()

    if dataset_type == 'ptbxl':
        # Load and convert annotation data
        Y = pd.read_csv(os.path.join(path, 'ptbxl_database.csv'), index_col='ecg_id')
        Y.scp_codes = Y.scp_codes.apply(lambda x: ast.literal_eval(x))

        # Load raw signal data
        data = load_raw_data_ptbxl(Y, sampling_rate, path)

        # Process diagnostic superclasses
        agg_df = pd.read_csv(os.path.join(path, "scp_statements.csv"), index_col=0)
        agg_df = agg_df[agg_df.diagnostic == 1]

        def agg(y_dic):
            temp = []
            for key in y_dic.keys():
                if key in agg_df.index:
                    c = agg_df.loc[key].diagnostic_class
                    if str(c) != "nan":
                        temp.append(c)
            return list(set(temp))

        Y["diagnostic_superclass"] = Y.scp_codes.apply(agg)
        Y["superdiagnostic_len"] = Y["diagnostic_superclass"].apply(lambda x: len(x))
        counts = pd.Series(np.concatenate(Y.diagnostic_superclass.values)).value_counts()
        Y["diagnostic_superclass"] = Y["diagnostic_superclass"].apply(
            lambda x: list(set(x).intersection(set(counts.index.values)))
        )

        # Filter samples with at least one valid diagnostic label
        X_data = data[Y["superdiagnostic_len"] >= 1]
        Y_data = Y[Y["superdiagnostic_len"] >= 1]

        print("Preprocessing dataset...", end="\n" * 2)

        # Multi-label binarization
        mlb = MultiLabelBinarizer()
        mlb.fit(Y_data["diagnostic_superclass"])
        y = mlb.transform(Y_data["diagnostic_superclass"].values)

        # Stratified split using fold indices
        X_train = X_data[Y_data.strat_fold < 9]
        y_train = y[Y_data.strat_fold < 9]

        X_val = X_data[Y_data.strat_fold == 9]
        y_val = y[Y_data.strat_fold == 9]

        X_test = X_data[Y_data.strat_fold == 10]
        y_test = y[Y_data.strat_fold == 10]

        del X_data, Y_data, y, data

        # Standardization
        scaler = StandardScaler()
        scaler.fit(np.vstack(X_train).flatten()[:, np.newaxis].astype(float))
        X_train_scale = apply_scaler(X_train, scaler)
        X_test_scale = apply_scaler(X_test, scaler)
        X_val_scale = apply_scaler(X_val, scaler)

        del X_train, X_test, X_val

        # Shuffle training data
        X_train_scale, y_train = shuffle(X_train_scale, y_train, random_state=42)

        return X_train_scale, y_train, X_test_scale, y_test, X_val_scale, y_val

    elif dataset_type == 'cpsc':
        # Load and convert annotation data
        Y = pd.read_csv(os.path.join(path, 'cpsc_database.csv'), index_col='ecg_id')
        Y.scp_codes = Y.scp_codes.apply(lambda x: ast.literal_eval(x))

        # Load raw signal data
        data = load_raw_data_cpsc(Y, sampling_rate, path)

        # Extract diagnostic labels
        Y["diagnostic"] = Y.scp_codes.apply(lambda x: list(x.keys()))
        Y["diagnostic_len"] = Y["diagnostic"].apply(lambda x: len(x))

        # Filter samples with at least one valid diagnostic label
        mask = Y["diagnostic_len"] >= 1
        X_data = data[mask]
        Y_data = Y[mask]

        print("Preprocessing dataset...", end="\n" * 2)

        # Multi-label binarization
        mlb = MultiLabelBinarizer()
        mlb.fit(Y_data["diagnostic"])
        y = mlb.transform(Y_data["diagnostic"])

        # Preprocess data to fixed length
        X_data = data_slice(X_data)

        # Stratified split
        X_train = X_data[Y_data.strat_fold < 9]
        y_train = y[Y_data.strat_fold < 9]

        X_val = X_data[Y_data.strat_fold == 9]
        y_val = y[Y_data.strat_fold == 9]

        X_test = X_data[Y_data.strat_fold == 10]
        y_test = y[Y_data.strat_fold == 10]

        del X_data, Y_data, y, data

        # Standardization
        scaler = StandardScaler()
        scaler.fit(np.vstack(X_train).flatten()[:, np.newaxis].astype(float))
        X_train_scale = apply_scaler(X_train, scaler)
        X_test_scale = apply_scaler(X_test, scaler)
        X_val_scale = apply_scaler(X_val, scaler)

        del X_train, X_test, X_val

        # Shuffle training data
        X_train_scale, y_train = shuffle(X_train_scale, y_train, random_state=42)

        return X_train_scale, y_train, X_test_scale, y_test, X_val_scale, y_val

    elif dataset_type == 'chapman':
        # Load and convert annotation data
        Y = pd.read_csv(os.path.join(path, 'chapman_database.csv'), index_col='ecg_id')
        Y.scp_codes = Y.scp_codes.apply(lambda x: ast.literal_eval(x))

        # Load raw signal data
        data = load_raw_data_cpsc(Y, sampling_rate, path)

        # Extract diagnostic labels
        Y["diagnostic"] = Y.scp_codes.apply(lambda x: list(x.keys()))
        Y["diagnostic_len"] = Y["diagnostic"].apply(lambda x: len(x))

        # Filter samples with at least one valid diagnostic label
        mask = Y["diagnostic_len"] >= 1
        X_data = data[mask]
        Y_data = Y[mask]

        print("Preprocessing dataset...", end="\n" * 2)

        # Multi-label binarization
        mlb = MultiLabelBinarizer()
        mlb.fit(Y_data["diagnostic"])
        y = mlb.transform(Y_data["diagnostic"])

        # Preprocess data to fixed length
        X_data = data_slice(X_data)

        # Stratified split
        X_train = X_data[Y_data.strat_fold < 9]
        y_train = y[Y_data.strat_fold < 9]

        X_val = X_data[Y_data.strat_fold == 9]
        y_val = y[Y_data.strat_fold == 9]

        X_test = X_data[Y_data.strat_fold == 10]
        y_test = y[Y_data.strat_fold == 10]

        del X_data, Y_data, y, data

        # Standardization
        scaler = StandardScaler()
        scaler.fit(np.vstack(X_train).flatten()[:, np.newaxis].astype(float))
        X_train_scale = apply_scaler(X_train, scaler)
        X_test_scale = apply_scaler(X_test, scaler)
        X_val_scale = apply_scaler(X_val, scaler)

        del X_train, X_test, X_val

        # Shuffle training data
        X_train_scale, y_train = shuffle(X_train_scale, y_train, random_state=42)

        return X_train_scale, y_train, X_test_scale, y_test, X_val_scale, y_val

    else:
        raise ValueError(f"Unsupported dataset: {dataset_type}")