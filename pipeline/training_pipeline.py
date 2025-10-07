from src.data_ingestion import DataIngestion
from src.data_processing import DataProcessing
from src.feature_store import FeatureStore
from src.model_training import ModelTraining
from config.database_config import DB_CONFIG
from config.paths_config import *




if __name__ == "__main__":
    data_ingestion = DataIngestion(DB_CONFIG, RAW_DIR)
    data_ingestion.run()
    
    feature_store = FeatureStore()

    data_processor = DataProcessing(TRAIN_PATH,TEST_PATH,feature_store)
    data_processor.run()

    feature_store = FeatureStore()
    model_trainer = ModelTraining(feature_store)
    model_trainer.run()

        