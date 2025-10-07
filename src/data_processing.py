import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import os
from src.logger import get_logger
from src.custom_exception import CustomException
from src.feature_store import FeatureStore
import sys
from config.paths_config import *

logger = get_logger(__name__)

class DataProcessing:
    def __init__(self, train_path, test_path, feature_store : FeatureStore):
        self.train_path = train_path
        self.test_path = test_path
        self.data = None
        self.test_data = None
        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
        self.X_resampled = None
        self.y_resampled = None
        self.feature_store = feature_store
        logger.info("DataProcessing instance created")

    def load_data(self):
        try:
            self.data = pd.read_csv(self.train_path)
            self.test_data = pd.read_csv(self.test_path)
            logger.info(f"Data loaded from {self.train_path} and {self.test_path}")
        except Exception as e:
            raise CustomException(f"Error loading data: {e}", sys)
        
    def preprocess_data(self):
        try:
            self.data['Age'] = self.data['Age'].fillna(self.data['Age'].median())
            self.data['Embarked'] = self.data['Embarked'].fillna(self.data['Embarked'].mode()[0])
            self.data['Fare'] = self.data['Fare'].fillna(self.data['Fare'].median())

            self.data['Sex'] = self.data['Sex'].map({'male': 0, 'female': 1})

            self.data['Embarked'] = self.data['Embarked'].astype('category').cat.codes

            self.data['Familysize'] = self.data['SibSp'] + self.data['Parch'] + 1

            self.data['Isalone'] = (self.data['Familysize'] == 1).astype(int)

            self.data['HasCabin'] = self.data['Cabin'].notnull().astype(int)

            self.data['Title'] = self.data['Name'].str.extract(' ([A-Za-z]+)\.', expand=False).map(
                {'Mr': 0, 'Miss': 1, 'Mrs': 2, 'Master': 3, 'Rare': 4}
            ).fillna(4)

            self.data['Pclass_Fare'] = self.data['Pclass'] * self.data['Fare']

            self.data['Age_Fare'] = self.data['Age'] * self.data['Fare']

            logger.info("Data preprocessing completed")
        except Exception as e:
            raise CustomException(f"Error in data preprocessing: {e}", sys)
    
    def handle_imbalance_data(self):
        try:
            X = self.data[['Pclass', 'Sex', 'Age', 'Fare', 'Embarked', 'Familysize', 'Isalone', 'HasCabin', 'Title', 'Pclass_Fare', 'Age_Fare']]
            y = self.data['Survived']

            smote = SMOTE(random_state=42)
            self.X_resampled, self.y_resampled = smote.fit_resample(X, y)
            logger.info("Class imbalance handled using SMOTE")
        except Exception as e:
            raise CustomException(f"Error in handling class imbalance: {e}", sys)
    
    def store_feature_in_redis(self):
        try:
            batch_data = {}
            for idx,row in self.data.iterrows():
                entity_id = row['PassengerId']
                features = {
                    'Age': row['Age'],
                    'Fare': row['Fare'],
                    'Pclass': row['Pclass'],
                    'Sex': row['Sex'],
                    'Embarked': row['Embarked'],
                    'Familysize': row['Familysize'],
                    'Isalone': row['Isalone'],
                    'HasCabin': row['HasCabin'],
                    'Title': row['Title'],
                    'Pclass_Fare': row['Pclass_Fare'],
                    'Age_Fare': row['Age_Fare'],
                    'Survived': row['Survived']
                }
                batch_data[entity_id] = features
            self.feature_store.store_batch_features(batch_data)
            logger.info("Features stored in Redis feature store")
        except Exception as e:
            raise CustomException(f"Error storing features in Redis: {e}", sys)
    
    def retrive_features_redis_store(self, entity_id):
        features = self.feature_store.get_features(entity_id)
        if features:
            return features
        return None
    def run(self):
        try:
            logger.info("Starting data processing")
            self.load_data()
            self.preprocess_data()
            self.handle_imbalance_data()
            self.store_feature_in_redis()
            logger.info("Data processing completed successfully")
        except Exception as e:
            raise CustomException(f"Error in data processing: {e}", sys)

if __name__ == "__main__":
    feature_store = FeatureStore()
    data_processor = DataProcessing(TRAIN_PATH,TEST_PATH,feature_store)
    data_processor.run()

    print(data_processor.retrive_features_redis_store(entity_id=332))
        