#!/usr/bin/env python3

import csv
import os
import glob
import pickle

from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.utils import Bunch

import pandas as pd
import numpy as np
import scipy.sparse as sp
import re

def train_test_split(Xs, labels, test_size=0.2, random_state=42):

    num_views = len(Xs)
    num_samples = len(labels)

    # Shuffle the indices
    indices = np.arange(num_samples)
    np.random.seed(random_state)
    np.random.shuffle(indices)

    # Split data and labels
    split_index = int(num_samples * test_size)
    test_indices, train_indices = indices[:split_index], indices[split_index:]

    Xs_train = [view[train_indices] for view in Xs]
    y_train = labels[train_indices]

    Xs_test = [view[test_indices] for view in Xs]
    y_test = labels[test_indices]

    return Xs_train, y_train, Xs_test, y_test

class Nhanes():
    
    def __init__(self):
        self.split = True
        self._name = "NHANES"
        self.datasets = {'df': None, 'exam': None, 'lab': None, 'quest': None}
        self.file = '/data/NHANES/'
        self.path = os.getcwd()
        self.type = "*.csv"
        self.seqn_ids_to_keep = None
        self.rate_missing_values = 0.5

    def load(self):
        for views in self.datasets.keys():
            dataset = []
            view_path_files = self.path + self.file + views + self.type
            view_all_files = glob.glob(view_path_files)
            for i in view_all_files: 
                dataset.append(pd.read_csv(i)) 
            self.datasets[views] = pd.concat(dataset) 
            self.datasets[views] = self.datasets[views].loc[:, ~(self.datasets[views].columns.str.contains('^Unnamed')|self.datasets[views].columns.str.contains('^unnamed'))]
        ## Remove rows with NaNs in columns diabete, view quest
        self.datasets['quest'] = self.datasets['quest'][self.datasets['quest']['diabete'].notna()]
        self.datasets['df'] = self.datasets['df'][self.datasets['df']['diabete'].notna()]
        
        return self.datasets
    
    def clear_data(self):
        for views in self.datasets.keys():
            self.datasets[views] = self.datasets[views][self.datasets[views]['seqn'].notna()]
            if self.seqn_ids_to_keep is None:
                self.seqn_ids_to_keep = self.datasets[views]['seqn']
            else:
                self.seqn_ids_to_keep = set(self.seqn_ids_to_keep) & set(self.datasets[views]['seqn'])
                
            self.datasets[views] = self.datasets[views][self.datasets[views]['seqn'].isin(self.seqn_ids_to_keep)].sort_values('seqn')

    def clear_missing_values(self):
        for views in self.datasets.keys():
            numerical_cols = self.datasets[views].select_dtypes(include=['float64']).columns
            nan_cols = []
            for col in self.datasets[views].columns:
                missing_rate = self.datasets[views][col].isna().sum() / len(self.datasets[views].index)
                if missing_rate >= self.rate_missing_values or self.datasets[views][col].nunique(col) == 1:
                    self.datasets[views] = self.datasets[views].drop(col, axis=1)
                else:
                    if col in numerical_cols:
                        nan_cols.append(col)
            self.datasets[views][nan_cols] = self.datasets[views][nan_cols].apply(lambda x: x.fillna(x.median()), axis=0)
            self.datasets[views] = self.datasets[views].drop('seqn', axis=1).reset_index(drop=True)
            
    def get_data(self, return_list = False, domain_datasets=False):
        
        self.load()
        self.clear_data()
        self.clear_missing_values()
        index_diabete_label3 = self.datasets['df'].loc[self.datasets['df']['diabete']==3].index
        index_diabete_label9 = self.datasets['df'].loc[self.datasets['df']['diabete']==9].index

        for views in self.datasets.keys():
            self.datasets[views].drop(index_diabete_label3, inplace = True)
            self.datasets[views].drop(index_diabete_label9, inplace = True)
            self.datasets[views].reset_index(drop=True)
            
            
            
        self.y = self.datasets['df']['diabete'].astype('int32')
        self.y[self.y == 1] = 1
        self.y[self.y == 2] = 0
        # 
        # Drop diabete columns
        columns_data = []
        for views in self.datasets.keys():
            if 'diabete' in self.datasets[views].columns:
                self.datasets[views] = self.datasets[views].drop('diabete', axis=1)
            columns_data.append(self.datasets[views].columns)
                
        if domain_datasets : 
            
            self.X_S0 = {'df': None, 'exam': None, 'lab': None, 'quest': None}
            self.X_S1 = {'df': None, 'exam': None, 'lab': None, 'quest': None}
            idx_domain_0 = self.datasets['df'].loc[self.datasets['df']['sex'] == 0].index
            idx_domain_1 = self.datasets['df'].loc[self.datasets['df']['sex'] == 1].index

            for views in self.datasets.keys():
                self.X_S0[views] = self.datasets[views].loc[idx_domain_0]
                self.X_S1[views] = self.datasets[views].loc[idx_domain_1]
                
            self.y_S0 = self.y.loc[idx_domain_0]
            self.y_S1 = self.y.loc[idx_domain_1]
             
            if return_list : return [i.to_numpy() for i in self.X_S0.values()],[i.to_numpy() for i in self.X_S1.values()],self.y.to_numpy()
            else : return self.datasets,self.y.to_numpy()
            
        else:
            if return_list : return [i.to_numpy() for i in self.datasets.values()],self.y.to_numpy()
            else : 
                Xs_train, y_train, Xs_test, y_test = train_test_split([x.to_numpy() for x in self.datasets.values()], self.y.to_numpy())
                return Xs_train, y_train, Xs_test, y_test

class MultipleFeatures:
    def __init__(self, dataset_path = os.getcwd()+'/data/mfeat', size="large"):
        self.split = size == "small"
        self._name = "Multiple-Features"
        self.sizes = ["small", "large"]
        self.size = size
        if size not in self.sizes:
            raise ValueError(f"size must be one of {self.sizes}")
        self.dataset_path = dataset_path + f"-{size}/" if size == "large" else dataset_path + "/"
        self.feature_sets = ["mfeat-fou", "mfeat-fac", "mfeat-kar", "mfeat-pix", "mfeat-zer", "mfeat-mor"]

    def load_large(self):
        Xs_train, Xs_test = [], []
        for feature_set in self.feature_sets:
            for split in ["train", "test"]:
                csv_path = os.path.join(self.dataset_path, f"{feature_set}-{split}.csv")
                if os.path.exists(csv_path):
                    df = pd.read_csv(csv_path)
                    if split == "train":
                        Xs_train.append(df.iloc[:, :-1].to_numpy())
                        y_train = df.iloc[:, -1].to_numpy()
                    else:
                        Xs_test.append(df.iloc[:, :-1].to_numpy())
                        y_test = df.iloc[:, -1].to_numpy()
                else:
                    raise FileNotFoundError(f"{feature_set}.csv not found in {self.dataset_path}")
        return Xs_train, y_train, Xs_test, y_test
    
    def load_small(self):
        Xs = []
        for feature_set in self.feature_sets:
            csv_path = os.path.join(self.dataset_path, f"{feature_set}.csv")
            if os.path.exists(csv_path):
                df = pd.read_csv(csv_path)
                Xs.append(df.iloc[:, :-1].to_numpy())
                y = df.iloc[:, -1].to_numpy()
            else:
                raise FileNotFoundError(f"{feature_set}.csv not found in {self.dataset_path}")
        return Xs, y
        

    def get_data(self, **kwargs):
        if self.size == "small":
            Xs, y = self.load_small()
            Xs_train, y_train, Xs_test, y_test = train_test_split(Xs, y)
        else:
            Xs_train, y_train, Xs_test, y_test = self.load_large()
        return Xs_train, y_train, Xs_test, y_test
    
class SampleData:
    def __init__(self, dataset_path = os.getcwd()+'/data/sample_data/'):
        self.split = True
        self._name = "Sample-Data"
        self.dataset_path = dataset_path
        self.views = ['view1', 'view2', 'view3', 'view4']
        self.Xs_train = []
        self.y_train = []
        self.Xs_test = []
        self.y_test = []

    def load_data(self):
        for view in self.views:
            # view-specific training data
            self.Xs_train.append(pickle.load(open(self.dataset_path + view + "/" +
                                                        view + "_X_train.p", "rb"), encoding='latin1'))

            self.y_train.append(pickle.load(open(self.dataset_path + view + "/" +
                                                        view + "_y_train.p", "rb"), encoding='latin1'))

            # view-specific test data
            self.Xs_test.append(pickle.load(open(self.dataset_path + view + "/" +
                                                        view + "_X_test.p", "rb"), encoding='latin1'))
            self.y_test.append(pickle.load(open(self.dataset_path + view + "/" +
                                                        view + "_y_test.p", "rb"), encoding='latin1'))
        

    def get_data(self, **kwargs):
        self.load_data()
        return self.Xs_train, np.array(self.y_train), self.Xs_test, np.array(self.y_test)

class Nutrimouse:
    def __init__(self, dataset_path = os.getcwd()+'/data/nutrimouse/'):
        self.split = True
        self._name = "Nutrimouse"
        self.dataset_path = dataset_path
        self.dataset = Bunch()
        self.Xs_filenames = ["gene", "lipid"]
        self.y_filenames = ["genotype", "diet"]

    def load_data(self):
        
        for fname in self.Xs_filenames:
            csv_file = os.path.join( self.dataset_path, fname + '.csv')
            X = np.genfromtxt(csv_file, delimiter=',', names=True)
            self.dataset[fname] = X.view((float, len(X.dtype.names)))
            self.dataset[f'{fname}_feature_names'] = list(X.dtype.names)

        for fname in self.y_filenames:
            csv_file = os.path.join( self.dataset_path, fname + '.csv')
            with open(csv_file, newline='') as f:
                y = np.asarray(list(csv.reader(f))[1:]).squeeze()
            class_names, y = np.unique(y, return_inverse=True)
            self.dataset[fname] = y
            self.dataset[f'{fname}_names'] = class_names

    def get_data(self, selected_label=0):
        self.load_data()
        Xs = [self.dataset[X_key] for X_key in self.Xs_filenames]
        y = np.vstack([self.dataset[y_key] for y_key in self.y_filenames]).T
        if y.ndim == 2:
            y = y[:, selected_label]
        Xs_train, y_train, Xs_test, y_test = train_test_split(Xs, y)
        return Xs_train, y_train, Xs_test, y_test
        
class ALOI:
    def __init__(self, dataset_path = os.getcwd()+'/data/aloi_csv/'):
        self.split = True
        self._name = "ALOI"
        self.dataset_path = dataset_path
        self.filenames = os.listdir(dataset_path)
        self.filenames.sort()

    def load_data(self):
        dataset = []
        for file in self.filenames:
            df = pd.read_csv(self.dataset_path+file, header=None)
            numerical_df = df.select_dtypes(include=[np.number])
            dataset.append(numerical_df.to_numpy())
        return dataset

    def get_data(self, **kwargs):
        dataset = self.load_data()
        Xs = dataset[:-1]
        y = dataset[-1]
        y = np.argmax(y, axis=1)
        Xs_train, y_train, Xs_test, y_test = train_test_split(Xs, y)
        return Xs_train, y_train, Xs_test, y_test

class IS:
    def __init__(self):
        self.split = True
        self._name = "Image-Segmentation"
        self.le = LabelEncoder()

    def load_data(self):
        from ucimlrepo import fetch_ucirepo 
        image_segmentation = fetch_ucirepo(id=50) 
        self.le.fit(image_segmentation.data.targets)
        labels = self.le.transform(image_segmentation.data.targets)
        return  image_segmentation.data, labels

    def get_data(self, **kwargs):
        dataset, y = self.load_data()
        Xs = [dataset.features.iloc[:, :9].values, dataset.features.iloc[:, 9:].values]
        
        Xs_train, y_train, Xs_test, y_test = train_test_split(Xs, y)
        return Xs_train, y_train, Xs_test, y_test
    
    def get_real_classes(self, y):
        return self.le.inverse_transform(y)
    
class CorelImageFeatures:
    def __init__(self, dataset_path = os.getcwd()+'/data/corel_features/'):
        self.split = True
        self._name = "Corel-Image-Features"
        self.dataset_path = dataset_path
        self.filenames = os.listdir(dataset_path)
        self.le = LabelEncoder()

    def load_data(self):
        dataset = []
        for file in self.filenames:
            if file.endswith('.csv'):
                data = np.loadtxt(self.dataset_path+file, delimiter=',')
                dataset.append(data[:, 1:])
            elif file.endswith('.txt'):
                labels = np.loadtxt(self.dataset_path+file, delimiter=' ', dtype=str)[:, 1]
                self.le.fit(labels)
                labels = self.le.transform(labels)
        return dataset, labels

    def get_data(self, **kwargs):
        Xs, y = self.load_data()
        Xs_train, y_train, Xs_test, y_test = train_test_split(Xs, y)
        return Xs_train, y_train, Xs_test, y_test
    
    def get_real_classes(self, y):
        return self.le.inverse_transform(y)
    
class ReutersEN:
    def __init__(self, sample=1, select_chi2=1000, dataset_path = os.getcwd()+'/data//ReutersEN/reutersEN/'):
        self.split = True
        self._name = "ReutersEN"
        self.dataset_path = dataset_path
        self.sample = sample
        self.views = ['EN', 'FR', 'GR', 'IT', 'SP']
        self.select_chi2 = select_chi2

    def load_data(self):
        data = []
        for view in self.views:
            mtx_file = f"{self.dataset_path}reutersEN_{self.sample}_{view}.mtx"
            maprow_file = f"{self.dataset_path}reutersEN_{self.sample}_{view}.maprow.txt"
            mapcol_file = f"{self.dataset_path}reutersEN_{self.sample}_{view}.mapcol.txt"
            
            with open(mtx_file, 'r') as f:
                # Skip header lines
                for _ in range(2):
                    next(f)

                num_rows, num_cols, num_entries = map(int, next(f).split())

                row_indices = []
                col_indices = []
                data_values = []

                # Read each line in the file and extract row index, column index, and data value
                for line in f:
                    row, col, val = map(float, line.split())
                    row_indices.append(int(row) - 1)
                    col_indices.append(int(col) - 1)
                    data_values.append(val)

                # Construct the sparse matrix
                sparse_mtx = sp.coo_matrix((data_values, (row_indices, col_indices)), shape=(num_rows, num_cols))
                dense_array = sparse_mtx.toarray()
                data.append(dense_array)
        return data

    def load_labels(self):
        labels_file = f"{self.dataset_path}labels.txt"
        with open(labels_file, 'r') as f:
            labels = [line.strip() for line in f]
        return labels

    def load_affectations(self):
        act_file = f"{self.dataset_path}reutersEN_act.txt"
        with open(act_file, 'r') as f:
            affectations = [line.strip() for line in f]
        return np.array(affectations, dtype=int)

    def get_data(self, **kwargs):
        # The raw features are returned. The chi-squared selection used to be fitted here on the whole
        # dataset (test labels included) before any split, which leaked labels. `select_chi2` is now the
        # number of features each voter selects on its own in-bag sample (learner argument `select_k`).
        Xs = self.load_data()
        y = self.load_affectations()
        Xs_train, y_train, Xs_test, y_test = train_test_split(Xs, y)
        return Xs_train, y_train, Xs_test, y_test
    
class MNIST_MV_Datasets:
    def __init__(self, dataset_path = os.getcwd()+'/data/', sample=1):
        self.split = True
        self._name = "MNIST-MV"
        self.dataset_path = dataset_path + f"MNIST_{sample}/"
        self.filenames = os.listdir(self.dataset_path)
        self.filenames.sort()
        self.label_mapping = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
                 "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9}
        self.inverted_label_mapping = {v: k for k, v in self.label_mapping.items()}

    def load_data(self):
        dataset = []
        labels = []
        for file in self.filenames:
            view = []
            class_names = []
            with open(self.dataset_path+file, 'r') as f:
                for line in f.readlines():
                    arr = line.split()
                    class_names.append(arr[0])
                    view.append([l.split(':')[1] for l in arr[1:]])
            dataset.append(np.array(view, dtype='int'))
            labels = np.array(class_names, dtype='str')
            
            elabels = np.array([self.label_mapping[label] for label in labels])
        return dataset, elabels

    def get_data(self, **kwargs):
        Xs, y = self.load_data()
        Xs_train, y_train, Xs_test, y_test = train_test_split(Xs, y)
        return Xs_train, y_train, Xs_test, y_test
    
    def get_real_classes(self, y):
        return np.array([self.inverted_label_mapping[label] for label in y])

class Fash_MNIST_MV_Datasets:
    def __init__(self, dataset_path = os.getcwd()+'/data/', sample=1):
        self.split = True
        self._name = "Fashion-MNIST-MV"
        self.dataset_path = dataset_path + f"Fash_MNIST_{sample}/"
        self.filenames = os.listdir(self.dataset_path)
        self.filenames.sort()
        self.label_mapping = {"T-shirt/top": 0, "Trouser": 1, "Pullover": 2, "Pullover": 3, "Coat": 4,
                 "Sandal": 5, "Shirt": 6, "Sneakerv": 7, "Bag": 8, "Ankle boot": 9}
        self.inverted_label_mapping = {v: k for k, v in self.label_mapping.items()}

    def load_data(self):
        dataset = []
        labels = []
        for file in self.filenames:
            view = []
            labels = []
            with open(self.dataset_path+file, 'r') as f:
                for line in f.readlines():
                    arr = line.split()
                    labels.append(arr[0])
                    view.append([val for val in arr[1:]])
            dataset.append(np.array(view, dtype='int'))
            labels = np.array(labels, dtype='int')

        return dataset, labels

    def get_data(self, **kwargs):
        Xs, y = self.load_data()
        Xs_train, y_train, Xs_test, y_test = train_test_split(Xs, y)
        return Xs_train, y_train, Xs_test, y_test
    
    def get_real_classes(self, y):
        return np.array([self.inverted_label_mapping[label] for label in y])
    
class EMNIST_Letters_MV_Datasets:
    def __init__(self, dataset_path = os.getcwd()+'/data/', sample=1):
        self.split = True
        self._name = "EMNIST-Letters-MV"
        self.dataset_path = dataset_path + f"EMNIST_Letters_{sample}/"
        self.filenames = os.listdir(self.dataset_path)
        self.filenames.sort()
        self.label_mapping = {chr(i + 65): i for i in range(26)}
        self.inverted_label_mapping = {v: k for k, v in self.label_mapping.items()}

    def load_data(self):
        dataset = []
        labels = []
        for file in self.filenames:
            view = []
            labels = []
            with open(self.dataset_path+file, 'r') as f:
                for line in f.readlines():
                    arr = line.split()
                    labels.append(arr[0])
                    view.append([val for val in arr[1:]])
            dataset.append(np.array(view, dtype='int'))
            labels = np.array(labels, dtype='int')

        return dataset, labels

    def get_data(self, **kwargs):
        Xs, y = self.load_data()
        Xs_train, y_train, Xs_test, y_test = train_test_split(Xs, y)
        return Xs_train, y_train, Xs_test, y_test
    
    def get_real_classes(self, y):
        return np.array([self.inverted_label_mapping[label] for label in y])
    
class NUS_WIDE_OBJECT:
    def __init__(self, dataset_path = os.getcwd()+'/data/NUS-WIDE-OBJECT/', min_pos_samples=1000):
        self.split = True
        self._name = "NUS-WIDE-OBJECT"
        self.dataset_path = dataset_path
        self.nus_features_files_path = os.listdir(dataset_path+"low level features")
        self.nus_features_files_path.sort()
        self.nus_labels_files_path = os.listdir(dataset_path+"ground truth")
        self.nus_labels_files_path.sort()
        self.min_pos_samples = min_pos_samples
        
        self.views = []

    def load_data(self, concept=None):
        dataset = []
        y_train, y_test = [], []
        train_set, test_set = [], []

        self.views = []
        for file in self.nus_features_files_path:
            matrix = np.loadtxt(os.path.join(self.dataset_path, "low level features", file), ndmin=2)
            split = train_set if 'Train' in file else test_set
            split.append(matrix)
            self.views.append(file.split('_')[1].split('.')[0])
        
        for file in self.nus_labels_files_path:
            if concept is not None and file not in (concept+"Train.txt", concept+"Test.txt"):
                continue
            with open(f"{self.dataset_path}ground truth/{file}", 'r') as f:
                data = []
                for line in f.readlines():
                    data.append(int(line))
                if 'Train' in file:
                    y_train.append(data)
                else:  
                    y_test.append(data)
        
        for xtr, xts in zip(train_set, test_set):
            dataset.append(np.concatenate([xtr[:,:-1], xts[:,:-1]], axis=0))
        if concept is not None and (len(y_train) != 1 or len(y_test) != 1):
            raise ValueError(f"missing NUS label {concept!r}")
        labels = np.concatenate([y_train, y_test], axis=1).transpose()
        if concept is not None:
            return dataset, labels[:, 0]
        
        # Remove labels with less than min_pos_samples positive samples
        selected_labels = np.where(labels.sum(axis=0) > self.min_pos_samples)[0]
        labels = labels[:, selected_labels]
        
        return dataset, labels

    def get_data(self, selected_label=0, concept=None):
        Xs, y = self.load_data(concept)
        if y.ndim == 2:
            y = y[:, selected_label]
        # Xs_balanced, y_balanced = balance_dataset(Xs, y)
        Xs_train, y_train, Xs_test, y_test = train_test_split(Xs, y)
        return Xs_train, y_train, Xs_test, y_test
    
class Mushrooms:
    def __init__(self, dataset_path = os.getcwd()+'/data/Mushroom/'):
        self.split = True
        self._name = "Mushrooms"
        self.dataset_path = dataset_path
        self.filenames = os.listdir(dataset_path)
        self.filenames.sort()

    def load_data(self):
        dataset = []
        for file in self.filenames:
            if file.endswith('.csv'):
                data = pd.read_csv(self.dataset_path+file)
                dataset.append(data.to_numpy())
            else:
                labels = pd.read_csv(self.dataset_path+file).to_numpy().ravel()
        return dataset, labels

    def get_data(self, **kwargs):
        Xs, y = self.load_data()
        Xs_train, y_train, Xs_test, y_test = train_test_split(Xs, y)
        return Xs_train, y_train, Xs_test, y_test
    
    
class PTB_XL_plus:
    def __init__(self, dataset_path = os.getcwd()+'/data/PTB-XL-plus/'):
        self.split = True
        self._name = "PTB-XL+"
        self.dataset_path = dataset_path
        self.filenames = os.listdir(dataset_path)
        self.rate_missing_values = 0.5
        self.le = LabelEncoder()

    def load_data(self):
        dataset = []
        for file in self.filenames:
            if file.endswith('.csv'):
                data = pd.read_csv(self.dataset_path+file, index_col='ecg_id')
                data.sort_values(by='ecg_id', inplace=True)
                dataset.append(data)
            else:
                labels = pd.read_csv(self.dataset_path+file, index_col='ecg_id')
                labels.sort_values(by='ecg_id', inplace=True)

        # Align ECGs by identifier. Joining thousands of feature columns solely
        # to discard them and keep the row index needlessly duplicates the data.
        if any(not frame.index.is_unique for frame in [*dataset, labels]):
            raise ValueError("PTB expects one row per ecg_id in each view and label table")
        ecg_ids = dataset[0].index
        for view in dataset[1:]:
            ecg_ids = ecg_ids.intersection(view.index, sort=False)
        dataset = [view.loc[ecg_ids] for view in dataset]
        self.ecg_ids_ = np.asarray(ecg_ids)
        labels = labels.loc[ecg_ids].to_numpy().ravel()
        self.le.fit(labels)
        labels = self.le.transform(labels)
        return dataset, labels

    def clear_missing_values(self, dataset):
        for i, view in enumerate(dataset):
            numerical_cols = view.select_dtypes(include=[np.number, 'float']).columns
            nan_cols = []
            # print(f"View {i}:")
            for col in view.columns:
                missing_rate = view[col].isna().sum() / len(view.index)
                if missing_rate >= self.rate_missing_values or view[col].nunique(col) == 1:
                    # print(f"\t\t {col} with missing rate {missing_rate}")
                    dataset[i] = dataset[i].drop(col, axis=1)
                else:
                    if col in numerical_cols:
                        # print(f"\t\t\t\t {col} with missing rate {missing_rate}")
                        nan_cols.append(col)
                        column = dataset[i][col]
                        dataset[i][col] = column.fillna(column.median())
            dataset[i] = dataset[i].to_numpy()

    def get_data(self, raw=False, with_ids=False, **kwargs):
        """with_ids=True appends the ecg_id of each row as a last (n, 1) view, split like the features."""
        Xs, y = self.load_data()
        if raw:
            Xs = [view.select_dtypes(include=[np.number]).to_numpy() for view in Xs]
        else:
            self.clear_missing_values(Xs)
        if with_ids:
            Xs = Xs + [self.ecg_ids_.reshape(-1, 1)]
        Xs_train, y_train, Xs_test, y_test = train_test_split(Xs, y)
        return Xs_train, y_train, Xs_test, y_test

    def patient_ids(self, ecg_ids):
        """
        patient_id of each ECG, from the PTB-XL 1.0.3 metadata (ptbxl_database.csv, PhysioNet), stored in
        data/PTB-XL-meta/ (outside the feature directory, whose files are all read as views or labels).
        Several ECGs of one patient must stay in the same part of every split (patient-level i.i.d. units).
        """
        path = os.path.join(os.path.dirname(os.path.normpath(self.dataset_path)), "PTB-XL-meta", "ptbxl_database.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} is missing: download https://physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv")
        meta = pd.read_csv(path, usecols=["ecg_id", "patient_id"]).set_index("ecg_id")["patient_id"]
        ecg_ids = np.asarray(ecg_ids).ravel()
        missing = np.setdiff1d(ecg_ids, meta.index.to_numpy())
        if len(missing):
            raise ValueError(f"{len(missing)} ECG ids have no patient_id in {path}")
        return meta.loc[ecg_ids].to_numpy()
    
    def get_real_classes(self, y):
        return self.le.inverse_transform(y)