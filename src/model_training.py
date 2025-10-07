from src.logger import get_logger
from src.custom_exception import CustomException
import pandas as pd
from src.feature_store import FeatureStore
from sklearn.model_selection import train_test_split
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
import sys
from sklearn.metrics import accuracy_score
import pickle



logger = get_logger(__name__)

class ModelTraining:
    def __init__(self, feature_store:FeatureStore, model_save_path ="artifacts/models/"):
        self.feature_store = feature_store
        self.model_save_path = model_save_path
        self.model = None
        os.makedirs(self.model_save_path, exist_ok=True)
        logger.info("ModelTraining instance created")


    def load_data_from_redis(self, entity_ids):
        try:
            logger.info("Loading data from Redis feature store")

            data = []
            for entity_id in entity_ids:
                features = self.feature_store.get_features(entity_id)
                if features:
                    data.append(features)
                else:
                    logger.warning(f"No features found for entity_id: {entity_id}")
            return data
        except Exception as e:
            raise CustomException(f"Error loading data from Redis: {e}", sys)
    def prepare_data(self):
        try:
            entity_ids = self.feature_store.get_all_entity_ids()

            train_entity_ids, test_entity_ids = train_test_split(entity_ids, test_size=0.2, random_state=42)
            train_data = self.load_data_from_redis(train_entity_ids)
            test_data = self.load_data_from_redis(test_entity_ids)

            train_df = pd.DataFrame(train_data)
            test_df = pd.DataFrame(test_data)

            X_train = train_df.drop('Survived', axis=1)
            y_train = train_df['Survived']
            X_test = test_df.drop('Survived', axis=1)
            y_test = test_df['Survived']
            logger.info("Data prepared for model training and testing")
            return X_train, y_train, X_test, y_test
        except Exception as e:
            raise CustomException(f"Error preparing data: {e}", sys)
    
    def hyperparameter_training(self, X_train, y_train):
        try:
            
            param_distributions = {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 20, 30],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2]
            }
            rf = RandomForestClassifier(random_state=42)
            random_search = RandomizedSearchCV(rf, param_distributions, n_iter=10, cv=3, scoring='accuracy', random_state=42)
            random_search.fit(X_train, y_train)

            logger.info(f"Best hyperparameters: {random_search.best_params_}")

            return random_search.best_estimator_

        except Exception as e:
            raise CustomException(f"Error during hyperparameter training: {e}", sys)

    def train_model(self, X_train, y_train, X_test, y_test):
        try:
            best_rf = self.hyperparameter_training(X_train, y_train)
            

            y_pred = best_rf.predict(X_test)

            accuracy = accuracy_score(y_test, y_pred)

            logger.info(f"Model accuracy: {accuracy}")

            self.save_model(best_rf)
            return accuracy
        except Exception as e:
            raise CustomException(f"Error during model training: {e}", sys)
    def save_model(self, model):
        try:
            model_filename = f"{self.model_save_path}random_forest_model.pkl"
            with open(model_filename, 'wb') as model_file:
                pickle.dump(model, model_file)
            logger.info(f"Model saved at {model_filename}")
        except Exception as e:
            raise CustomException(f"Error saving model: {e}", sys)

    def run(self):
        try:
            logger.info("Starting model training process")
            X_train, y_train, X_test, y_test = self.prepare_data()
            accuracy = self.train_model(X_train, y_train, X_test, y_test)
            logger.info("Model training process completed successfully")
        except Exception as e:
            raise CustomException(f"Error in model training process: {e}", sys)

if __name__ == "__main__":
    feature_store = FeatureStore()
    model_trainer = ModelTraining(feature_store)
    model_trainer.run()